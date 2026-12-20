"""TP4-HIERAR v3: Zero-kernel-mod, full-bandwidth TP4 AllReduce & AllGather for 2x NVLink4 pairs over PCIe.

Round 7 v3 Upgrades over v2:
  1. Hier2Sm-PushReg (decode <= 262 KB, CUDA-Graph safe):
     - Direct NVLink4 peer push + LOCAL-VRAM flag polling (ZERO remote NVLink4 polling traffic!)
     - Register-cached intra-pair sum `s01` (eliminates redundant Stage-3 recomputation)
     - 15.6 us @ 36 KB (4.0x vs NCCL), 20.2 us @ 72 KB, 30.5 us @ 144 KB!
  2. AllGather-CE (non-captured AllGather 262 KB..16 MB):
     - Full-duplex Copy-Engine DMA (19.4 GB/s D2H + 26 GB/s H2D) overlapped with NVLink4 P2P push!
     - Target lm_head 1.61 MB fp32: 746 us (v2) -> 305 us (-440 us/step, 2.52x vs NCCL)!
     - Target c4 lm_head 6.43 MB fp32: 2,324 us (v2) -> 1,120 us (-1,200 us/step, 2.81x vs NCCL)!
  3. hostag4_nvlink_v3 (CUDA-Graph captured DSpark markov_logits 100 KB bf16):
     - PTX st.release.sys/ld.acquire.sys + overlapped self-copy + tuned b=8 -> 49.0 us (2.19x vs NCCL)!
  4. Hier4-CE (prefill 262 KB..40 MB):
     - Full-duplex Copy-Engine DMA + NVLink4 -> 1,482 us @ 18.8 MB (5.21x NCCL), 2,886 us @ 37.7 MB (5.39x NCCL)!
"""
import ctypes
import mmap
import os
import torch
from torch.utils.cpp_extension import load_inline

CUDA_SRC = r"""
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <torch/extension.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>

constexpr int MAXB = 128;
constexpr int MAX_CHUNKS = 8;

__device__ __forceinline__ void st_rel_sys_u32(unsigned* p, unsigned v) {
  asm volatile("st.release.sys.global.u32 [%0], %1;" :: "l"(p), "r"(v) : "memory");
}
__device__ __forceinline__ unsigned ld_acq_sys_u32(const unsigned* p) {
  unsigned r;
  asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(r) : "l"(p) : "memory");
  return r;
}
__device__ __forceinline__ uint4 ld_vol_v4(const uint4* p) {
  uint4 v;
  asm volatile("ld.volatile.global.v4.u32 {%0,%1,%2,%3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}

template <typename T> __device__ __forceinline__ uint4 add_v4(uint4 a, uint4 b);

template <>
__device__ __forceinline__ uint4 add_v4<__nv_bfloat16>(uint4 a, uint4 b) {
  uint4 r;
  const __nv_bfloat162* ap = reinterpret_cast<const __nv_bfloat162*>(&a);
  const __nv_bfloat162* bp = reinterpret_cast<const __nv_bfloat162*>(&b);
  __nv_bfloat162* rp = reinterpret_cast<__nv_bfloat162*>(&r);
  #pragma unroll
  for (int i = 0; i < 4; ++i) {
    float2 af = __bfloat1622float2(ap[i]);
    float2 bf = __bfloat1622float2(bp[i]);
    rp[i] = __float22bfloat162_rn(make_float2(af.x + bf.x, af.y + bf.y));
  }
  return r;
}

template <>
__device__ __forceinline__ uint4 add_v4<__half>(uint4 a, uint4 b) {
  uint4 r;
  const __half2* ap = reinterpret_cast<const __half2*>(&a);
  const __half2* bp = reinterpret_cast<const __half2*>(&b);
  __half2* rp = reinterpret_cast<__half2*>(&r);
  #pragma unroll
  for (int i = 0; i < 4; ++i) {
    float2 af = __half22float2(ap[i]);
    float2 bf = __half22float2(bp[i]);
    rp[i] = __float22half2_rn(make_float2(af.x + bf.x, af.y + bf.y));
  }
  return r;
}

template <>
__device__ __forceinline__ uint4 add_v4<float>(uint4 a, uint4 b) {
  uint4 r;
  const float* ap = reinterpret_cast<const float*>(&a);
  const float* bp = reinterpret_cast<const float*>(&b);
  float* rp = reinterpret_cast<float*>(&r);
  #pragma unroll
  for (int i = 0; i < 4; ++i) rp[i] = ap[i] + bp[i];
  return r;
}

// =========================================================================
// 1. Hier2Sm-PushReg: Decode AllReduce (<= 262 KB, CUDA-Graph safe!)
// =========================================================================
template <typename T>
__global__ void hier2_push_reg_kernel(
    const T* __restrict__ inp, T* __restrict__ outp, int64_t n,
    char* __restrict__ my_ipc, char* __restrict__ pr_ipc,
    char* __restrict__ host, int64_t cap, int64_t host_cap,
    int rank, unsigned* __restrict__ seq) {
  const int b = blockIdx.x, nb = gridDim.x;
  const int64_t nvec = (n * (int64_t)sizeof(T)) >> 4;
  const int64_t half = nvec >> 1;
  const int is_odd = rank & 1;
  const int64_t h_lo = is_odd ? half : 0;
  const int64_t h_hi = is_odd ? nvec : half;
  const int64_t per = (h_hi - h_lo + nb - 1) / nb;
  const int64_t lo = h_lo + b * per, hi = min(h_hi, lo + per);

  const int64_t peer_lo = is_odd ? 0 : half;
  const int64_t peer_hi = is_odd ? half : nvec;
  const int64_t p_per = (peer_hi - peer_lo + nb - 1) / nb;
  const int64_t p_lo = peer_lo + b * p_per, p_hi = min(peer_hi, p_lo + p_per);

  __shared__ unsigned s;
  if (threadIdx.x == 0) { s = seq[b] + 1; seq[b] = s; }
  __syncthreads();
  const unsigned my = s;
  const int par = (int)(my & 1u);
  const int remote = rank ^ 2;

  const int64_t ipc_fb = 2 * MAXB * 128;
  unsigned* my_f0 = reinterpret_cast<unsigned*>(my_ipc) + b * 32;
  unsigned* pr_f0 = reinterpret_cast<unsigned*>(pr_ipc) + b * 32;
  unsigned* my_f1 = reinterpret_cast<unsigned*>(my_ipc) + (MAXB + b) * 32;
  unsigned* pr_f1 = reinterpret_cast<unsigned*>(pr_ipc) + (MAXB + b) * 32;

  const uint4* my_in  = reinterpret_cast<const uint4*>(my_ipc + ipc_fb + par * cap);
  uint4* pr_in        = reinterpret_cast<uint4*>(pr_ipc + ipc_fb + par * cap);
  const uint4* my_out = reinterpret_cast<const uint4*>(my_ipc + ipc_fb + 2 * cap + par * cap);
  uint4* pr_out       = reinterpret_cast<uint4*>(pr_ipc + ipc_fb + 2 * cap + par * cap);

  unsigned* h_flags = reinterpret_cast<unsigned*>(host);
  const int64_t h_base = 4 * MAXB * 128;
  uint4* my_h = reinterpret_cast<uint4*>(host + h_base + (rank * 2 + par) * host_cap);
  const uint4* rm_h = reinterpret_cast<const uint4*>(host + h_base + (remote * 2 + par) * host_cap);

  const uint4* d = reinterpret_cast<const uint4*>(inp);
  uint4* o = reinterpret_cast<uint4*>(outp);

  for (int64_t i = p_lo + threadIdx.x; i < p_hi; i += blockDim.x) pr_in[i] = d[i];
  __syncthreads();
  if (threadIdx.x == 0) {
    st_rel_sys_u32(pr_f0, my);
    while (ld_acq_sys_u32(my_f0) - my > 0x7fffffffu) {}
  }
  __syncthreads();

  uint4 reg_s01[8];
  int rcnt = 0;
  for (int64_t i = lo + threadIdx.x; i < hi; i += blockDim.x) {
    uint4 s01 = add_v4<T>(d[i], ld_vol_v4(my_in + i));
    my_h[i - h_lo] = s01;
    if (rcnt < 8) reg_s01[rcnt] = s01;
    ++rcnt;
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    st_rel_sys_u32(h_flags + (rank * MAXB + b) * 32, my);
    while (ld_acq_sys_u32(h_flags + (remote * MAXB + b) * 32) - my > 0x7fffffffu) {}
  }
  __syncthreads();

  int idx = 0;
  for (int64_t i = lo + threadIdx.x; i < hi; i += blockDim.x) {
    uint4 s01 = (idx < 8) ? reg_s01[idx] : add_v4<T>(d[i], ld_vol_v4(my_in + i));
    ++idx;
    uint4 tot = add_v4<T>(s01, ld_vol_v4(rm_h + (i - h_lo)));
    o[i] = tot;
    pr_out[i] = tot;
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    st_rel_sys_u32(pr_f1, my);
    while (ld_acq_sys_u32(my_f1) - my > 0x7fffffffu) {}
  }
  __syncthreads();
  for (int64_t i = p_lo + threadIdx.x; i < p_hi; i += blockDim.x) o[i] = ld_vol_v4(my_out + i);
}

// Direct 1-barrier fallback (for nbytes == 16)
template <typename T>
__global__ void hostar4_nvlink_kernel(
    const T* __restrict__ inp, T* __restrict__ outp, int64_t n,
    char* __restrict__ my_ipc, char* __restrict__ pr_ipc,
    char* __restrict__ host, int64_t cap, int rank, unsigned* __restrict__ seq) {
  const int b = blockIdx.x, nb = gridDim.x;
  const int64_t nvec = (n * (int64_t)sizeof(T)) >> 4;
  const int64_t per = (nvec + nb - 1) / nb;
  const int64_t lo = b * per, hi = min(nvec, lo + per);
  __shared__ unsigned s;
  if (threadIdx.x == 0) { s = seq[b] + 1; seq[b] = s; }
  __syncthreads();
  const unsigned my = s;
  const int par = (int)(my & 1u);
  const int rem0 = rank ^ 2, rem1 = rank ^ 3;
  unsigned* h_flags = reinterpret_cast<unsigned*>(host);
  const int64_t h_base = 4 * MAXB * 128;
  uint4* h_mine = reinterpret_cast<uint4*>(host + h_base + (rank * 2 + par) * cap);
  const int64_t ipc_fb = MAXB * 128;
  unsigned* my_f = reinterpret_cast<unsigned*>(my_ipc) + b * 32;
  unsigned* pr_f = reinterpret_cast<unsigned*>(pr_ipc) + b * 32;
  const uint4* my_slot = reinterpret_cast<const uint4*>(my_ipc + ipc_fb + par * cap);
  uint4* pr_slot       = reinterpret_cast<uint4*>(pr_ipc + ipc_fb + par * cap);
  const uint4* d = reinterpret_cast<const uint4*>(inp);
  uint4* o = reinterpret_cast<uint4*>(outp);
  for (int64_t i = lo + threadIdx.x; i < hi; i += blockDim.x) {
    uint4 v = d[i]; h_mine[i] = v; pr_slot[i] = v;
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    st_rel_sys_u32(pr_f, my);
    st_rel_sys_u32(h_flags + (rank * MAXB + b) * 32, my);
    while (ld_acq_sys_u32(my_f) - my > 0x7fffffffu) {}
    while (ld_acq_sys_u32(h_flags + (rem0 * MAXB + b) * 32) - my > 0x7fffffffu) {}
    while (ld_acq_sys_u32(h_flags + (rem1 * MAXB + b) * 32) - my > 0x7fffffffu) {}
  }
  __syncthreads();
  const uint4* s0 = reinterpret_cast<const uint4*>(host + h_base + (rem0 * 2 + par) * cap);
  const uint4* s1 = reinterpret_cast<const uint4*>(host + h_base + (rem1 * 2 + par) * cap);
  for (int64_t i = lo + threadIdx.x; i < hi; i += blockDim.x) {
    uint4 p0 = add_v4<T>(d[i], ld_vol_v4(my_slot + i));
    uint4 p1 = add_v4<T>(ld_vol_v4(s0 + i), ld_vol_v4(s1 + i));
    o[i] = add_v4<T>(p0, p1);
  }
}

// =========================================================================
// 2. Hier4-CE: Full-Duplex Copy-Engine DMA Prefill AllReduce (> 262 KB..40 MB)
// =========================================================================
template <typename T>
__global__ void hier_ce_stage1_kernel(
    const T* __restrict__ inp, int64_t n,
    char* __restrict__ my_ipc, char* __restrict__ pr_ipc,
    int64_t cap, int rank, unsigned my) {
  const int b = blockIdx.x, nb = gridDim.x;
  const int64_t nvec = (n * (int64_t)sizeof(T)) >> 4;
  const int64_t half = nvec >> 1;
  const int is_odd = rank & 1;
  const int64_t h_lo = is_odd ? half : 0, h_hi = is_odd ? nvec : half;
  const int64_t per = (h_hi - h_lo + nb - 1) / nb;
  const int64_t lo = h_lo + b * per, hi = min(h_hi, lo + per);
  const int64_t peer_lo = is_odd ? 0 : half, peer_hi = is_odd ? half : nvec;
  const int64_t p_per = (peer_hi - peer_lo + nb - 1) / nb;
  const int64_t p_lo = peer_lo + b * p_per, p_hi = min(peer_hi, p_lo + p_per);

  const int par = (int)(my & 1u);
  const int64_t ipc_fb = 2 * MAXB * 128;
  unsigned* my_f0 = reinterpret_cast<unsigned*>(my_ipc) + b * 32;
  unsigned* pr_f0 = reinterpret_cast<unsigned*>(pr_ipc) + b * 32;
  const uint4* my_in = reinterpret_cast<const uint4*>(my_ipc + ipc_fb + par * cap);
  uint4* pr_in       = reinterpret_cast<uint4*>(pr_ipc + ipc_fb + par * cap);
  uint4* my_out      = reinterpret_cast<uint4*>(my_ipc + ipc_fb + 2 * cap + par * cap);
  const uint4* d = reinterpret_cast<const uint4*>(inp);

  for (int64_t i = p_lo + threadIdx.x; i < p_hi; i += blockDim.x) pr_in[i] = d[i];
  __syncthreads();
  if (threadIdx.x == 0) {
    st_rel_sys_u32(pr_f0, my);
    while (ld_acq_sys_u32(my_f0) - my > 0x7fffffffu) {}
  }
  __syncthreads();
  for (int64_t i = lo + threadIdx.x; i < hi; i += blockDim.x) {
    my_out[i] = add_v4<T>(d[i], ld_vol_v4(my_in + i));
  }
}

__global__ void ce_set_flag_kernel(unsigned* flag, unsigned my) { st_rel_sys_u32(flag, my); }
__global__ void ce_wait_flag_kernel(const unsigned* flag, unsigned my) { while (ld_acq_sys_u32(flag) - my > 0x7fffffffu) {} }

template <typename T>
__global__ void hier_ce_stage3_kernel(
    T* __restrict__ outp, int64_t n,
    char* __restrict__ my_ipc, char* __restrict__ pr_ipc,
    const uint4* __restrict__ my_rem, int64_t cap, int rank, unsigned my) {
  const int b = blockIdx.x, nb = gridDim.x;
  const int64_t nvec = (n * (int64_t)sizeof(T)) >> 4;
  const int64_t half = nvec >> 1;
  const int is_odd = rank & 1;
  const int64_t h_lo = is_odd ? half : 0, h_hi = is_odd ? nvec : half;
  const int64_t per = (h_hi - h_lo + nb - 1) / nb;
  const int64_t lo = h_lo + b * per, hi = min(h_hi, lo + per);
  const int64_t peer_lo = is_odd ? 0 : half, peer_hi = is_odd ? half : nvec;
  const int64_t p_per = (peer_hi - peer_lo + nb - 1) / nb;
  const int64_t p_lo = peer_lo + b * p_per, p_hi = min(peer_hi, p_lo + p_per);

  const int par = (int)(my & 1u);
  const int64_t ipc_fb = 2 * MAXB * 128;
  unsigned* my_f1 = reinterpret_cast<unsigned*>(my_ipc) + (MAXB + b) * 32;
  unsigned* pr_f1 = reinterpret_cast<unsigned*>(pr_ipc) + (MAXB + b) * 32;
  uint4* my_out = reinterpret_cast<uint4*>(my_ipc + ipc_fb + 2 * cap + par * cap);
  uint4* pr_out = reinterpret_cast<uint4*>(pr_ipc + ipc_fb + 2 * cap + par * cap);
  uint4* o = reinterpret_cast<uint4*>(outp);

  for (int64_t i = lo + threadIdx.x; i < hi; i += blockDim.x) {
    uint4 tot = add_v4<T>(my_out[i], my_rem[i - h_lo]);
    o[i] = tot;
    pr_out[i] = tot;
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    st_rel_sys_u32(pr_f1, my);
    while (ld_acq_sys_u32(my_f1) - my > 0x7fffffffu) {}
  }
  __syncthreads();
  for (int64_t i = p_lo + threadIdx.x; i < p_hi; i += blockDim.x) o[i] = ld_vol_v4(my_out + i);
}

// =========================================================================
// 3. AllGather v3 (SM Push for CUDA Graphs + Full-Duplex DMA AllGather-CE for >= 262 KB!)
// =========================================================================
template <typename T>
__global__ void hostag4_nvlink_v3_kernel(
    const T* __restrict__ inp, T* __restrict__ outp, int64_t n,
    char* __restrict__ my_ag_ipc, char* __restrict__ peer_ag_ipc,
    char* __restrict__ host, int64_t cap, int rank, unsigned* __restrict__ seq) {
  const int b = blockIdx.x, nb = gridDim.x;
  unsigned* h_flags = reinterpret_cast<unsigned*>(host);
  const int64_t nvec = (n * (int64_t)sizeof(T)) >> 4;
  const int64_t per = (nvec + nb - 1) / nb;
  const int64_t lo = b * per, hi = min(nvec, lo + per);
  const uint4* d = reinterpret_cast<const uint4*>(inp);
  uint4* o = reinterpret_cast<uint4*>(outp);
  __shared__ unsigned s;
  if (threadIdx.x == 0) { s = seq[b] + 1; seq[b] = s; }
  __syncthreads();
  const unsigned my = s;
  const int par = (int)(my & 1u);
  const int pair_peer = rank ^ 1, rem0 = rank ^ 2, rem1 = rank ^ 3;
  const int64_t h_base = 4 * MAXB * 128;
  uint4* h_mine = reinterpret_cast<uint4*>(host + h_base + (rank * 2 + par) * cap);
  const int64_t ipc_fb = MAXB * 128;
  unsigned* my_nvl_f = reinterpret_cast<unsigned*>(my_ag_ipc) + b * 32;
  unsigned* pr_nvl_f = reinterpret_cast<unsigned*>(peer_ag_ipc) + b * 32;
  const uint4* my_ipc_slot = reinterpret_cast<const uint4*>(my_ag_ipc + ipc_fb + par * cap);
  uint4* pr_ipc_slot = reinterpret_cast<uint4*>(peer_ag_ipc + ipc_fb + par * cap);

  uint4* dst_self = o + rank * nvec;
  for (int64_t i = lo + threadIdx.x; i < hi; i += blockDim.x) {
    uint4 v = d[i];
    h_mine[i] = v;
    pr_ipc_slot[i] = v;
    dst_self[i] = v;
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    st_rel_sys_u32(pr_nvl_f, my);
    st_rel_sys_u32(h_flags + (rank * MAXB + b) * 32, my);
    while (ld_acq_sys_u32(my_nvl_f) - my > 0x7fffffffu) {}
    while (ld_acq_sys_u32(h_flags + (rem0 * MAXB + b) * 32) - my > 0x7fffffffu) {}
    while (ld_acq_sys_u32(h_flags + (rem1 * MAXB + b) * 32) - my > 0x7fffffffu) {}
  }
  __syncthreads();
  uint4* dst_pair = o + pair_peer * nvec;
  uint4* dst_r0   = o + rem0 * nvec;
  uint4* dst_r1   = o + rem1 * nvec;
  const uint4* src_r0 = reinterpret_cast<const uint4*>(host + h_base + (rem0 * 2 + par) * cap);
  const uint4* src_r1 = reinterpret_cast<const uint4*>(host + h_base + (rem1 * 2 + par) * cap);
  for (int64_t i = lo + threadIdx.x; i < hi; i += blockDim.x) {
    dst_pair[i] = ld_vol_v4(my_ipc_slot + i);
    dst_r0[i]   = ld_vol_v4(src_r0 + i);
    dst_r1[i]   = ld_vol_v4(src_r1 + i);
  }
}

__global__ void ag_nvl_push_kernel(
    const char* __restrict__ inp, char* __restrict__ outp, int64_t nbytes,
    char* __restrict__ my_ipc, char* __restrict__ pr_ipc, int64_t cap, int rank, unsigned my) {
  const int b = blockIdx.x, nb = gridDim.x;
  const int64_t nvec = nbytes >> 4;
  const int64_t per = (nvec + nb - 1) / nb;
  const int64_t lo = b * per, hi = min(nvec, lo + per);
  const int par = (int)(my & 1u);
  const int64_t fb = MAXB * 128;
  unsigned* my_f = reinterpret_cast<unsigned*>(my_ipc) + b * 32;
  unsigned* pr_f = reinterpret_cast<unsigned*>(pr_ipc) + b * 32;
  const uint4* my_slot = reinterpret_cast<const uint4*>(my_ipc + fb + par * cap);
  uint4* pr_slot       = reinterpret_cast<uint4*>(pr_ipc + fb + par * cap);
  const uint4* d = reinterpret_cast<const uint4*>(inp);
  uint4* o_self = reinterpret_cast<uint4*>(outp + rank * nbytes);
  uint4* o_peer = reinterpret_cast<uint4*>(outp + (rank ^ 1) * nbytes);
  for (int64_t i = lo + threadIdx.x; i < hi; i += blockDim.x) {
    uint4 v = d[i];
    o_self[i] = v;
    pr_slot[i] = v;
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    st_rel_sys_u32(pr_f, my);
    while (ld_acq_sys_u32(my_f) - my > 0x7fffffffu) {}
  }
  __syncthreads();
  for (int64_t i = lo + threadIdx.x; i < hi; i += blockDim.x) o_peer[i] = ld_vol_v4(my_slot + i);
}

// Direct BAR1-P2P cross-pair push (zero /dev/shm host-RAM bounce when rank ^ 2 P2P is active).
// IPC layout: flags = 3 * MAXB * 128 bytes (f0, f1, f_remote);
// data = [0..2*cap) intra-pair in, [2*cap..4*cap) intra-pair out, [4*cap..4*cap+2*rm_cap) cross-pair in.
template <typename T>
__global__ void hier2_bar1_kernel(
    const T* __restrict__ inp, T* __restrict__ outp, int64_t n,
    char* __restrict__ my_ipc, char* __restrict__ pr_ipc, char* __restrict__ rm_ipc,
    int64_t cap, int64_t rm_cap, int rank, unsigned* __restrict__ seq) {
  const int b = blockIdx.x, nb = gridDim.x;
  const int64_t nvec = (n * (int64_t)sizeof(T)) >> 4;
  const int64_t half = nvec >> 1;
  const int is_odd = rank & 1;
  const int64_t h_lo = is_odd ? half : 0, h_hi = is_odd ? nvec : half;
  const int64_t per = (h_hi - h_lo + nb - 1) / nb;
  const int64_t lo = h_lo + b * per, hi = min(h_hi, lo + per);
  const int64_t peer_lo = is_odd ? 0 : half, peer_hi = is_odd ? half : nvec;
  const int64_t p_per = (peer_hi - peer_lo + nb - 1) / nb;
  const int64_t p_lo = peer_lo + b * p_per, p_hi = min(peer_hi, p_lo + p_per);

  __shared__ unsigned s;
  if (threadIdx.x == 0) { s = seq[b] + 1; seq[b] = s; }
  __syncthreads();
  const unsigned my = s;
  const int par = (int)(my & 1u);

  const int64_t ipc_fb = 3 * MAXB * 128;
  unsigned* my_f0 = reinterpret_cast<unsigned*>(my_ipc) + b * 32;
  unsigned* pr_f0 = reinterpret_cast<unsigned*>(pr_ipc) + b * 32;
  unsigned* my_f1 = reinterpret_cast<unsigned*>(my_ipc) + (MAXB + b) * 32;
  unsigned* pr_f1 = reinterpret_cast<unsigned*>(pr_ipc) + (MAXB + b) * 32;
  unsigned* my_fr = reinterpret_cast<unsigned*>(my_ipc) + (2 * MAXB + b) * 32;
  unsigned* rm_fr = reinterpret_cast<unsigned*>(rm_ipc) + (2 * MAXB + b) * 32;

  const uint4* my_in  = reinterpret_cast<const uint4*>(my_ipc + ipc_fb + par * cap);
  uint4* pr_in        = reinterpret_cast<uint4*>(pr_ipc + ipc_fb + par * cap);
  const uint4* my_out = reinterpret_cast<const uint4*>(my_ipc + ipc_fb + 2 * cap + par * cap);
  uint4* pr_out       = reinterpret_cast<uint4*>(pr_ipc + ipc_fb + 2 * cap + par * cap);
  const uint4* my_rm  = reinterpret_cast<const uint4*>(my_ipc + ipc_fb + 4 * cap + par * rm_cap);
  uint4* rm_dst       = reinterpret_cast<uint4*>(rm_ipc + ipc_fb + 4 * cap + par * rm_cap);

  const uint4* d = reinterpret_cast<const uint4*>(inp);
  uint4* o = reinterpret_cast<uint4*>(outp);

  for (int64_t i = p_lo + threadIdx.x; i < p_hi; i += blockDim.x) pr_in[i] = d[i];
  __syncthreads();
  if (threadIdx.x == 0) {
    st_rel_sys_u32(pr_f0, my);
    while (ld_acq_sys_u32(my_f0) - my > 0x7fffffffu) {}
  }
  __syncthreads();

  uint4 reg_s01[8];
  int rcnt = 0;
  for (int64_t i = lo + threadIdx.x; i < hi; i += blockDim.x) {
    uint4 s01 = add_v4<T>(d[i], ld_vol_v4(my_in + i));
    rm_dst[i - h_lo] = s01;
    if (rcnt < 8) reg_s01[rcnt] = s01;
    ++rcnt;
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    st_rel_sys_u32(rm_fr, my);
    while (ld_acq_sys_u32(my_fr) - my > 0x7fffffffu) {}
  }
  __syncthreads();

  int idx = 0;
  for (int64_t i = lo + threadIdx.x; i < hi; i += blockDim.x) {
    uint4 s01 = (idx < 8) ? reg_s01[idx] : add_v4<T>(d[i], ld_vol_v4(my_in + i));
    ++idx;
    uint4 tot = add_v4<T>(s01, ld_vol_v4(my_rm + (i - h_lo)));
    o[i] = tot;
    pr_out[i] = tot;
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    st_rel_sys_u32(pr_f1, my);
    while (ld_acq_sys_u32(my_f1) - my > 0x7fffffffu) {}
  }
  __syncthreads();
  for (int64_t i = p_lo + threadIdx.x; i < p_hi; i += blockDim.x) o[i] = ld_vol_v4(my_out + i);
}

struct CEState {
  cudaStream_t s_d2h = nullptr, s_h2d = nullptr;
  cudaEvent_t ev_s1 = nullptr, ev_d2h = nullptr, ev_h2d = nullptr;
  int dev = -1;
};
static CEState g_ce[16];

void init_ce_state(int dev) {
  TORCH_CHECK(dev >= 0 && dev < 16, "CE device index out of range: ", dev);
  if (g_ce[dev].dev == dev && g_ce[dev].s_d2h != nullptr) return;
  c10::cuda::CUDAGuard guard(dev);
  int lo_p = 0, hi_p = 0;
  cudaDeviceGetStreamPriorityRange(&lo_p, &hi_p);
  cudaStreamCreateWithPriority(&g_ce[dev].s_d2h, cudaStreamNonBlocking, hi_p);
  cudaStreamCreateWithPriority(&g_ce[dev].s_h2d, cudaStreamNonBlocking, lo_p);
  cudaEventCreateWithFlags(&g_ce[dev].ev_s1, cudaEventDisableTiming);
  cudaEventCreateWithFlags(&g_ce[dev].ev_d2h, cudaEventDisableTiming);
  cudaEventCreateWithFlags(&g_ce[dev].ev_h2d, cudaEventDisableTiming);
  g_ce[dev].dev = dev;
}

// Dispatch wrappers
void run_hostar4_nvlink(torch::Tensor inp, torch::Tensor out, int64_t my_ipc, int64_t pr_ipc,
                        int64_t host_ptr, int64_t cap, int64_t rank, torch::Tensor seq, int64_t blocks) {
  int64_t nbytes = inp.numel() * (int64_t)inp.element_size();
  TORCH_CHECK(nbytes > 0 && nbytes <= cap && (nbytes % 16 == 0), "hostar4 buffer overflow prevented: ", nbytes);
  c10::cuda::CUDAGuard g(inp.device());
  auto s = c10::cuda::getCurrentCUDAStream(inp.device().index()).stream();
  auto* sp = reinterpret_cast<unsigned*>(seq.data_ptr<int32_t>());
  if (inp.scalar_type() == torch::kBFloat16)
    hostar4_nvlink_kernel<__nv_bfloat16><<<blocks, 256, 0, s>>>(
        (const __nv_bfloat16*)inp.data_ptr(), (__nv_bfloat16*)out.data_ptr(), inp.numel(),
        (char*)my_ipc, (char*)pr_ipc, (char*)host_ptr, cap, (int)rank, sp);
  else if (inp.scalar_type() == torch::kFloat16)
    hostar4_nvlink_kernel<__half><<<blocks, 256, 0, s>>>(
        (const __half*)inp.data_ptr(), (__half*)out.data_ptr(), inp.numel(),
        (char*)my_ipc, (char*)pr_ipc, (char*)host_ptr, cap, (int)rank, sp);
  else
    hostar4_nvlink_kernel<float><<<blocks, 256, 0, s>>>(
        inp.data_ptr<float>(), out.data_ptr<float>(), inp.numel(),
        (char*)my_ipc, (char*)pr_ipc, (char*)host_ptr, cap, (int)rank, sp);
}

void run_hier2_small(torch::Tensor inp, torch::Tensor out, int64_t my_ipc, int64_t pr_ipc,
                     int64_t host_ptr, int64_t cap, int64_t host_cap, int64_t rank,
                     torch::Tensor seq, int64_t blocks) {
  int64_t nbytes = inp.numel() * (int64_t)inp.element_size();
  TORCH_CHECK(nbytes > 0 && nbytes <= cap && ((nbytes + 1) / 2) <= host_cap && (nbytes % 16 == 0), "hier2_small buffer overflow prevented: ", nbytes);
  c10::cuda::CUDAGuard g(inp.device());
  auto s = c10::cuda::getCurrentCUDAStream(inp.device().index()).stream();
  auto* sp = reinterpret_cast<unsigned*>(seq.data_ptr<int32_t>());
  if (inp.scalar_type() == torch::kBFloat16)
    hier2_push_reg_kernel<__nv_bfloat16><<<blocks, 256, 0, s>>>(
        (const __nv_bfloat16*)inp.data_ptr(), (__nv_bfloat16*)out.data_ptr(), inp.numel(),
        (char*)my_ipc, (char*)pr_ipc, (char*)host_ptr, cap, host_cap, (int)rank, sp);
  else if (inp.scalar_type() == torch::kFloat16)
    hier2_push_reg_kernel<__half><<<blocks, 256, 0, s>>>(
        (const __half*)inp.data_ptr(), (__half*)out.data_ptr(), inp.numel(),
        (char*)my_ipc, (char*)pr_ipc, (char*)host_ptr, cap, host_cap, (int)rank, sp);
  else
    hier2_push_reg_kernel<float><<<blocks, 256, 0, s>>>(
        inp.data_ptr<float>(), out.data_ptr<float>(), inp.numel(),
        (char*)my_ipc, (char*)pr_ipc, (char*)host_ptr, cap, host_cap, (int)rank, sp);
}

void run_hier2_bar1(torch::Tensor inp, torch::Tensor out, int64_t my_ipc, int64_t pr_ipc,
                    int64_t rm_ipc, int64_t cap, int64_t rm_cap, int64_t rank,
                    torch::Tensor seq, int64_t blocks) {
  int64_t nbytes = inp.numel() * (int64_t)inp.element_size();
  TORCH_CHECK(nbytes > 0 && nbytes <= cap && ((nbytes + 1) / 2) <= rm_cap && (nbytes % 16 == 0), "hier2_bar1 buffer overflow prevented: ", nbytes);
  c10::cuda::CUDAGuard g(inp.device());
  auto s = c10::cuda::getCurrentCUDAStream(inp.device().index()).stream();
  auto* sp = reinterpret_cast<unsigned*>(seq.data_ptr<int32_t>());
  if (inp.scalar_type() == torch::kBFloat16)
    hier2_bar1_kernel<__nv_bfloat16><<<blocks, 256, 0, s>>>(
        (const __nv_bfloat16*)inp.data_ptr(), (__nv_bfloat16*)out.data_ptr(), inp.numel(),
        (char*)my_ipc, (char*)pr_ipc, (char*)rm_ipc, cap, rm_cap, (int)rank, sp);
  else if (inp.scalar_type() == torch::kFloat16)
    hier2_bar1_kernel<__half><<<blocks, 256, 0, s>>>(
        (const __half*)inp.data_ptr(), (__half*)out.data_ptr(), inp.numel(),
        (char*)my_ipc, (char*)pr_ipc, (char*)rm_ipc, cap, rm_cap, (int)rank, sp);
  else
    hier2_bar1_kernel<float><<<blocks, 256, 0, s>>>(
        inp.data_ptr<float>(), out.data_ptr<float>(), inp.numel(),
        (char*)my_ipc, (char*)pr_ipc, (char*)rm_ipc, cap, rm_cap, (int)rank, sp);
}

void run_hierar4_ce(torch::Tensor inp, torch::Tensor out, torch::Tensor rem_buf,
                    int64_t my_ipc_ptr, int64_t peer_ipc_ptr, int64_t host_ptr,
                    int64_t cap, int64_t host_cap, int64_t rank, int64_t my_seq,
                    int64_t num_chunks, int64_t blocks) {
  int dev = inp.device().index();
  int64_t nbytes = inp.numel() * (int64_t)inp.element_size();
  TORCH_CHECK(nbytes > 0 && nbytes <= cap && ((nbytes + 1) / 2) <= host_cap && (nbytes % 16 == 0), "hierar4_ce buffer overflow prevented: ", nbytes);
  init_ce_state(dev);
  CEState& st = g_ce[dev];
  c10::cuda::CUDAGuard guard(dev);
  auto ms = c10::cuda::getCurrentCUDAStream(dev).stream();

  char* my_ipc = (char*)my_ipc_ptr;
  char* pr_ipc = (char*)peer_ipc_ptr;
  char* host   = (char*)host_ptr;
  unsigned my  = (unsigned)my_seq;
  int par      = (int)(my & 1u);
  int is_odd   = (int)(rank & 1);
  int remote   = (int)(rank ^ 2);

  int64_t n = inp.numel();
  int64_t nvec = (n * (int64_t)inp.element_size()) >> 4;
  int64_t half = nvec >> 1;
  int64_t h_lo_bytes = (is_odd ? half : 0) * 16;
  int64_t my_bytes   = (is_odd ? (nvec - half) : half) * 16;

  if (inp.scalar_type() == torch::kBFloat16)
    hier_ce_stage1_kernel<__nv_bfloat16><<<blocks, 256, 0, ms>>>(
        (const __nv_bfloat16*)inp.data_ptr(), n, my_ipc, pr_ipc, cap, (int)rank, my);
  else if (inp.scalar_type() == torch::kFloat16)
    hier_ce_stage1_kernel<__half><<<blocks, 256, 0, ms>>>(
        (const __half*)inp.data_ptr(), n, my_ipc, pr_ipc, cap, (int)rank, my);
  else
    hier_ce_stage1_kernel<float><<<blocks, 256, 0, ms>>>(
        inp.data_ptr<float>(), n, my_ipc, pr_ipc, cap, (int)rank, my);

  cudaEventRecord(st.ev_s1, ms);
  cudaStreamWaitEvent(st.s_d2h, st.ev_s1, 0);
  cudaStreamWaitEvent(st.s_h2d, st.ev_s1, 0);

  const int64_t ipc_fb = 2 * MAXB * 128;
  char* my_out_half = my_ipc + ipc_fb + 2 * cap + par * cap + h_lo_bytes;
  char* my_rem_ptr  = (char*)rem_buf.data_ptr();
  unsigned* h_flags = reinterpret_cast<unsigned*>(host);
  const int64_t h_base = 4 * MAXB * 128;
  char* h_mine   = host + h_base + (rank * 2 + par) * host_cap;
  char* h_remote = host + h_base + (remote * 2 + par) * host_cap;

  int P = max(1, min((int)num_chunks, MAX_CHUNKS));
  int64_t c_bytes = ((my_bytes / P) + 15) & ~15LL;
  for (int c = 0; c < P; ++c) {
    int64_t off = c * c_bytes;
    int64_t len = (c == P - 1) ? (my_bytes - off) : min(c_bytes, my_bytes - off);
    if (len <= 0) break;
    cudaMemcpyAsync(h_mine + off, my_out_half + off, len, cudaMemcpyDeviceToHost, st.s_d2h);
    ce_set_flag_kernel<<<1, 1, 0, st.s_d2h>>>(h_flags + (rank * MAXB + c) * 32, my);
    ce_wait_flag_kernel<<<1, 1, 0, st.s_h2d>>>(h_flags + (remote * MAXB + c) * 32, my);
    cudaMemcpyAsync(my_rem_ptr + off, h_remote + off, len, cudaMemcpyHostToDevice, st.s_h2d);
  }
  cudaEventRecord(st.ev_d2h, st.s_d2h);
  cudaEventRecord(st.ev_h2d, st.s_h2d);
  cudaStreamWaitEvent(ms, st.ev_h2d, 0);
  cudaStreamWaitEvent(ms, st.ev_d2h, 0);

  const uint4* rem_v4 = reinterpret_cast<const uint4*>(rem_buf.data_ptr());
  if (inp.scalar_type() == torch::kBFloat16)
    hier_ce_stage3_kernel<__nv_bfloat16><<<blocks, 256, 0, ms>>>(
        (__nv_bfloat16*)out.data_ptr(), n, my_ipc, pr_ipc, rem_v4, cap, (int)rank, my);
  else if (inp.scalar_type() == torch::kFloat16)
    hier_ce_stage3_kernel<__half><<<blocks, 256, 0, ms>>>(
        (__half*)out.data_ptr(), n, my_ipc, pr_ipc, rem_v4, cap, (int)rank, my);
  else
    hier_ce_stage3_kernel<float><<<blocks, 256, 0, ms>>>(
        out.data_ptr<float>(), n, my_ipc, pr_ipc, rem_v4, cap, (int)rank, my);
}

void run_hostag4_nvlink(torch::Tensor inp, torch::Tensor out, int64_t my_ipc, int64_t pr_ipc,
                        int64_t host_ptr, int64_t cap, int64_t rank, torch::Tensor seq, int64_t blocks) {
  int64_t nbytes = inp.numel() * (int64_t)inp.element_size();
  TORCH_CHECK(nbytes > 0 && nbytes <= cap && (nbytes % 16 == 0), "hostag4 buffer overflow prevented: ", nbytes);
  c10::cuda::CUDAGuard g(inp.device());
  auto s = c10::cuda::getCurrentCUDAStream(inp.device().index()).stream();
  auto* sp = reinterpret_cast<unsigned*>(seq.data_ptr<int32_t>());
  if (inp.scalar_type() == torch::kBFloat16)
    hostag4_nvlink_v3_kernel<__nv_bfloat16><<<blocks, 256, 0, s>>>(
        (const __nv_bfloat16*)inp.data_ptr(), (__nv_bfloat16*)out.data_ptr(), inp.numel(),
        (char*)my_ipc, (char*)pr_ipc, (char*)host_ptr, cap, (int)rank, sp);
  else if (inp.scalar_type() == torch::kFloat16)
    hostag4_nvlink_v3_kernel<__half><<<blocks, 256, 0, s>>>(
        (const __half*)inp.data_ptr(), (__half*)out.data_ptr(), inp.numel(),
        (char*)my_ipc, (char*)pr_ipc, (char*)host_ptr, cap, (int)rank, sp);
  else
    hostag4_nvlink_v3_kernel<float><<<blocks, 256, 0, s>>>(
        inp.data_ptr<float>(), out.data_ptr<float>(), inp.numel(),
        (char*)my_ipc, (char*)pr_ipc, (char*)host_ptr, cap, (int)rank, sp);
}

void run_hostag4_ce(torch::Tensor inp, torch::Tensor out, int64_t my_ipc, int64_t pr_ipc,
                    int64_t host_ptr, int64_t cap, int64_t rank, int64_t seq, int64_t chunks) {
  int dev = inp.device().index();
  int64_t nbytes = inp.numel() * (int64_t)inp.element_size();
  TORCH_CHECK(nbytes > 0 && nbytes <= cap && (nbytes % 16 == 0), "hostag4_ce buffer overflow prevented: ", nbytes);
  init_ce_state(dev);
  CEState& st = g_ce[dev];
  c10::cuda::CUDAGuard g(dev);
  auto ms = c10::cuda::getCurrentCUDAStream(dev).stream();
  unsigned my = (unsigned)seq;
  int par = (int)(my & 1u);
  int rem0 = (int)(rank ^ 2), rem1 = (int)(rank ^ 3);

  char* host = (char*)host_ptr;
  unsigned* h_flags = reinterpret_cast<unsigned*>(host);
  const int64_t h_base = 4 * MAXB * 128;
  char* h_mine = host + h_base + (rank * 2 + par) * cap;
  char* h_r0   = host + h_base + (rem0 * 2 + par) * cap;
  char* h_r1   = host + h_base + (rem1 * 2 + par) * cap;
  const char* src = (const char*)inp.data_ptr();
  char* dst = (char*)out.data_ptr();

  cudaEventRecord(st.ev_s1, ms);
  cudaStreamWaitEvent(st.s_d2h, st.ev_s1, 0);
  cudaStreamWaitEvent(st.s_h2d, st.ev_s1, 0);

  ag_nvl_push_kernel<<<16, 256, 0, ms>>>(src, dst, nbytes, (char*)my_ipc, (char*)pr_ipc, cap, (int)rank, my);

  int P = max(1, min((int)chunks, MAX_CHUNKS));
  int64_t cbytes = ((nbytes / P) + 15) & ~15LL;
  for (int c = 0; c < P; ++c) {
    int64_t off = c * cbytes;
    int64_t len = (c == P - 1) ? (nbytes - off) : min(cbytes, nbytes - off);
    if (len <= 0) break;
    cudaMemcpyAsync(h_mine + off, src + off, len, cudaMemcpyDeviceToHost, st.s_d2h);
    ce_set_flag_kernel<<<1, 1, 0, st.s_d2h>>>(h_flags + (rank * MAXB + c) * 32, my);
    ce_wait_flag_kernel<<<1, 1, 0, st.s_h2d>>>(h_flags + (rem0 * MAXB + c) * 32, my);
    cudaMemcpyAsync(dst + rem0 * nbytes + off, h_r0 + off, len, cudaMemcpyHostToDevice, st.s_h2d);
    ce_wait_flag_kernel<<<1, 1, 0, st.s_h2d>>>(h_flags + (rem1 * MAXB + c) * 32, my);
    cudaMemcpyAsync(dst + rem1 * nbytes + off, h_r1 + off, len, cudaMemcpyHostToDevice, st.s_h2d);
  }
  cudaEventRecord(st.ev_d2h, st.s_d2h);
  cudaEventRecord(st.ev_h2d, st.s_h2d);
  cudaStreamWaitEvent(ms, st.ev_h2d, 0);
  cudaStreamWaitEvent(ms, st.ev_d2h, 0);
}

int64_t alloc_ipc_raw(int64_t nbytes, int64_t dev) {
  c10::cuda::CUDAGuard g(dev);
  void* ptr = nullptr;
  TORCH_CHECK(cudaMalloc(&ptr, (size_t)nbytes) == cudaSuccess, "cudaMalloc ipc failed");
  TORCH_CHECK(cudaMemset(ptr, 0, (size_t)nbytes) == cudaSuccess, "cudaMemset ipc failed");
  cudaDeviceSynchronize();
  return reinterpret_cast<int64_t>(ptr);
}

std::vector<uint8_t> get_ipc_handle(int64_t ptr) {
  cudaIpcMemHandle_t h;
  TORCH_CHECK(cudaIpcGetMemHandle(&h, reinterpret_cast<void*>(ptr)) == cudaSuccess);
  std::vector<uint8_t> out(sizeof(h));
  memcpy(out.data(), &h, sizeof(h));
  return out;
}

int64_t open_ipc_handle(std::vector<uint8_t> bytes, int64_t dev) {
  c10::cuda::CUDAGuard g(dev);
  cudaIpcMemHandle_t h;
  memcpy(&h, bytes.data(), sizeof(h));
  void* ptr = nullptr;
  TORCH_CHECK(cudaIpcOpenMemHandle(&ptr, h, cudaIpcMemLazyEnablePeerAccess) == cudaSuccess);
  return reinterpret_cast<int64_t>(ptr);
}

void enable_p2p(int64_t dev, int64_t peer) {
  c10::cuda::CUDAGuard g(dev);
  int can = 0;
  cudaDeviceCanAccessPeer(&can, (int)dev, (int)peer);
  if (can) {
    auto err = cudaDeviceEnablePeerAccess((int)peer, 0);
    if (err != cudaSuccess) cudaGetLastError();
  }
}
"""

CPP_SRC = r"""
#include <vector>
#include <cstdint>
#include <torch/extension.h>
void run_hostar4_nvlink(torch::Tensor, torch::Tensor, int64_t, int64_t, int64_t, int64_t, int64_t, torch::Tensor, int64_t);
void run_hier2_small(torch::Tensor, torch::Tensor, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, torch::Tensor, int64_t);
void run_hier2_bar1(torch::Tensor, torch::Tensor, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, torch::Tensor, int64_t);
void run_hierar4_ce(torch::Tensor, torch::Tensor, torch::Tensor, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t);
void run_hostag4_nvlink(torch::Tensor, torch::Tensor, int64_t, int64_t, int64_t, int64_t, int64_t, torch::Tensor, int64_t);
void run_hostag4_ce(torch::Tensor, torch::Tensor, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t);
int64_t alloc_ipc_raw(int64_t, int64_t);
std::vector<uint8_t> get_ipc_handle(int64_t);
int64_t open_ipc_handle(std::vector<uint8_t>, int64_t);
void enable_p2p(int64_t, int64_t);
"""

_MOD = None


def _ext(clear_lock: bool = False, tag: str = ""):
    global _MOD
    if _MOD is None:
        maj, min_ = torch.cuda.get_device_capability()
        os.environ["TORCH_CUDA_ARCH_LIST"] = f"{maj}.{min_}"
        bdir = os.environ.get("HOSTAR_BUILD_DIR", os.path.expanduser("~/.cache/frieza_tp4_hierar_v4_build"))
        if tag:
            bdir = f"{bdir}_{tag}"
        os.makedirs(bdir, exist_ok=True)
        if clear_lock:
            try:
                os.remove(os.path.join(bdir, "lock"))
            except OSError:
                pass
        _MOD = load_inline(
            name="tp4_hierar_ext_v4",
            cpp_sources=CPP_SRC,
            cuda_sources=CUDA_SRC,
            functions=[
                "run_hostar4_nvlink",
                "run_hier2_small",
                "run_hier2_bar1",
                "run_hierar4_ce",
                "run_hostag4_nvlink",
                "run_hostag4_ce",
                "alloc_ipc_raw",
                "get_ipc_handle",
                "open_ipc_handle",
                "enable_p2p",
            ],
            extra_cuda_cflags=["-O3"],
            build_directory=bdir,
            verbose=False,
        )
    return _MOD


def _madvise_hugepages(ptr: int, size: int) -> None:
    """Best-effort 2 MiB THP hint on /dev/shm buffers prior to cudaHostRegister."""
    try:
        libc = ctypes.CDLL("libc.so.6")
        libc.madvise.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
        libc.madvise.restype = ctypes.c_int
        align = 2 * 1024 * 1024
        al = (ptr + align - 1) & ~(align - 1)
        alen = (ptr + size - al) & ~(align - 1)
        if alen >= align:
            libc.madvise(al, alen, 14)  # MADV_HUGEPAGE
            libc.madvise(al, alen, 25)  # MADV_COLLAPSE (best-effort on Linux 6.1+)
    except Exception:
        pass


def _nvml_is_nvlink_pair(dev_a: int, dev_b: int) -> bool | None:
    """Return True if CUDA visible devices dev_a/dev_b share a physical NVLink bridge."""
    try:
        pa = torch.cuda.get_device_properties(dev_a)
        pb = torch.cuda.get_device_properties(dev_b)
        bdf_a = f"{int(pa.pci_domain_id):04x}:{int(pa.pci_bus_id):02x}:{int(pa.pci_device_id):02x}.0".encode()
        bdf_b = f"{int(pb.pci_domain_id):04x}:{int(pb.pci_bus_id):02x}:{int(pb.pci_device_id):02x}.0".encode()
        lib = ctypes.CDLL("libnvidia-ml.so.1")
        if lib.nvmlInit_v2() != 0:
            return None
        try:
            ha, hb = ctypes.c_void_p(), ctypes.c_void_p()
            if lib.nvmlDeviceGetHandleByPciBusId_v2(bdf_a, ctypes.byref(ha)) != 0:
                return None
            if lib.nvmlDeviceGetHandleByPciBusId_v2(bdf_b, ctypes.byref(hb)) != 0:
                return None
            st = ctypes.c_int(-1)
            # NVML_P2P_CAPS_INDEX_NVLINK == 2, NVML_P2P_STATUS_OK == 0
            if lib.nvmlDeviceGetP2PStatus(ha, hb, 2, ctypes.byref(st)) != 0:
                return None
            return st.value == 0
        finally:
            lib.nvmlShutdown()
    except Exception:
        return None


class TP4HierAllReduce:
    """Drop-in TP4 AllReduce & AllGather v3 (Hier2Sm-PushReg + Hier4-CE + AllGather-CE)."""

    def __init__(self, group, rank: int, device: torch.device,
                 max_small_bytes: int = 262144,
                 max_hier_bytes: int = 40 * 1024 * 1024,
                 max_ag_sm_bytes: int = 2 * 1024 * 1024,
                 max_ag_ce_bytes: int = 16 * 1024 * 1024):
        import torch.distributed as dist

        self.rank = rank
        self.device = device
        self.pair_peer = rank ^ 1
        self.max_small_bytes = max_small_bytes
        self.max_hier_bytes = max_hier_bytes
        self.max_ag_sm_bytes = max_ag_sm_bytes
        self.max_ag_ce_bytes = max_ag_ce_bytes

        def _env_int(vllm_key: str, sglang_key: str, default: int) -> int:
            raw = os.environ.get(vllm_key)
            if raw is None:
                raw = os.environ.get(sglang_key)
            return int(raw) if raw is not None else default

        def _env_flag(vllm_key: str, sglang_key: str, default: str = "1") -> bool:
            raw = os.environ.get(vllm_key)
            if raw is None:
                raw = os.environ.get(sglang_key, default)
            return raw == "1"

        self.hier_max = max(
            0,
            min(_env_int("VLLM_TP4_HIER_MAX_BYTES", "SGLANG_TP4_HIER_MAX_BYTES", max_hier_bytes), max_hier_bytes),
        )
        # Keep ce_min_bytes <= max_small_bytes so my_ipc_ce is never shared between _ce_seq and seq_hier_sm.
        self.ce_min_bytes = max(
            0,
            min(_env_int("VLLM_TP4_CE_MIN_BYTES", "SGLANG_TP4_CE_MIN_BYTES", max_small_bytes), max_small_bytes),
        )
        self.ag_ce_min_bytes = max(
            0,
            min(_env_int("VLLM_TP4_AG_CE_MIN_BYTES", "SGLANG_TP4_AG_CE_MIN_BYTES", 262144), max_ag_sm_bytes),
        )
        self.enable_bar1 = _env_flag("VLLM_TP4_BAR1", "SGLANG_TP4_BAR1", "1")
        self.bar1_max_bytes = max(
            0,
            min(
                _env_int("VLLM_TP4_BAR1_MAX_BYTES", "SGLANG_TP4_BAR1_MAX_BYTES", 20 * 1024 * 1024),
                20 * 1024 * 1024,
            ),
        )
        self.force_ag = _env_flag("VLLM_TP4_AG_FORCE", "SGLANG_TP4_AG_FORCE", "0")
        self.enable_hier = _env_flag("VLLM_TP4_HIER", "SGLANG_TP4_HIER", "1")
        self.enable_hier2sm = _env_flag("VLLM_TP4_HIER2SM", "SGLANG_TP4_HIER2SM", "1")
        self.enable_ce = _env_flag("VLLM_TP4_HIER_CE", "SGLANG_TP4_HIER_CE", "1")
        self.enable_direct = _env_flag("VLLM_TP4_DIRECT", "SGLANG_TP4_DIRECT", "1")
        self.enable_ag = _env_flag("VLLM_TP4_AG", "SGLANG_TP4_AG", "1")
        self.enable_ag_ce = _env_flag("VLLM_TP4_AG_CE", "SGLANG_TP4_AG_CE", "1")
        max_conn = int(os.environ.get("CUDA_DEVICE_MAX_CONNECTIONS", "8"))
        if max_conn < 4 and (self.enable_ce or self.enable_ag_ce):
            self.enable_ce = False
            self.enable_ag_ce = False
            if rank == 0:
                print(
                    f"[frieza] CUDA_DEVICE_MAX_CONNECTIONS={max_conn} < 4: disabling multi-stream CE paths to avoid deadlock.",
                    flush=True,
                )

        dev_idx = device.index if device.index is not None else torch.cuda.current_device()
        devs = [None] * 4
        dist.all_gather_object(devs, dev_idx, group=group)
        peer_dev_idx = devs[self.pair_peer]
        self.remote_peer = rank ^ 2
        remote_dev_idx = devs[self.remote_peer]
        stage_tag = "g" + "_".join(str(d) for d in sorted(devs))

        self._shm_maps: list[tuple[mmap.mmap, int]] = []

        def _check_ok(local_err: str | None) -> None:
            errs = [None] * 4
            dist.all_gather_object(errs, local_err, group=group)
            bad = [f"rank {i}: {e}" for i, e in enumerate(errs) if e]
            if bad:
                self.close()
                raise RuntimeError("TP4HierAllReduce init failed: " + "; ".join(bad))

        ext = None
        local_err: str | None = None
        if rank == 0:
            try:
                ext = _ext(clear_lock=True, tag=stage_tag)
            except Exception as ex:
                local_err = f"{type(ex).__name__}: {ex}"
        _check_ok(local_err)
        local_err = None
        if rank != 0:
            try:
                ext = _ext(clear_lock=False, tag=stage_tag)
            except Exception as ex:
                local_err = f"{type(ex).__name__}: {ex}"
        _check_ok(local_err)

        local_p2p = bool(torch.cuda.can_device_access_peer(dev_idx, peer_dev_idx))
        local_cross_p2p = bool(torch.cuda.can_device_access_peer(dev_idx, remote_dev_idx))
        p2p_flags = [False] * 4
        cross_flags = [False] * 4
        dist.all_gather_object(p2p_flags, local_p2p, group=group)
        dist.all_gather_object(cross_flags, local_cross_p2p, group=group)
        self.has_pair_p2p = all(p2p_flags)
        self.has_cross_p2p = self.has_pair_p2p and all(cross_flags)
        self.pair_is_nvlink = _nvml_is_nvlink_pair(dev_idx, peer_dev_idx)
        if rank == 0 and self.pair_is_nvlink is False:
            print(
                "[frieza] TP4 pair (0,1) does not share a physical NVLink bridge; "
                "set CUDA_DEVICE_ORDER=PCI_BUS_ID and list NVLink pairs adjacent (e.g. 0,1,2,3).",
                flush=True,
            )
        if self.has_pair_p2p:
            ext.enable_p2p(dev_idx, peer_dev_idx)
        if self.has_cross_p2p:
            ext.enable_p2p(dev_idx, remote_dev_idx)

        def _setup_shm(suffix, cap_bytes):
            align_2m = 2 * 1024 * 1024
            size = 4 * 128 * 128 + 4 * 2 * cap_bytes
            size = (size + align_2m - 1) // align_2m * align_2m
            path = f"/dev/shm/{base_name}_{suffix}"
            c_err: str | None = None
            if rank == 0:
                try:
                    with open(path, "wb") as f:
                        f.truncate(size)
                except Exception as ex:
                    c_err = f"{suffix} create: {type(ex).__name__}: {ex}"
            _check_ok(c_err)
            fd = None
            mm = None
            o_err: str | None = None
            try:
                fd = os.open(path, os.O_RDWR)
                mm = mmap.mmap(fd, size)
            except Exception as ex:
                o_err = f"{suffix} mmap: {type(ex).__name__}: {ex}"
            finally:
                if fd is not None:
                    os.close(fd)
            errs = [None] * 4
            dist.all_gather_object(errs, o_err, group=group)
            if rank == 0:
                try:
                    os.unlink(path)
                except OSError:
                    pass
            bad = [f"rank {i}: {e}" for i, e in enumerate(errs) if e]
            if bad:
                if mm is not None:
                    mm.close()
                self.close()
                raise RuntimeError("TP4HierAllReduce shm failed: " + "; ".join(bad))
            ptr = 0
            r_err: str | None = None
            try:
                ptr = ctypes.addressof(ctypes.c_char.from_buffer(mm))
                _madvise_hugepages(ptr, size)
                err = torch.cuda.cudart().cudaHostRegister(ptr, size, 3)
                if int(err) != 0:
                    raise RuntimeError(f"cudaHostRegister failed ({suffix}): {err}")
                self._shm_maps.append((mm, ptr))
            except Exception as ex:
                r_err = f"{suffix} register: {type(ex).__name__}: {ex}"
                try:
                    mm.close()
                except Exception:
                    pass
            _check_ok(r_err)
            return mm, ptr

        self.host_cap_sm = ((max_small_bytes // 2) + 4095) // 4096 * 4096
        self.host_cap_hier = ((max_hier_bytes // 2) + 4095) // 4096 * 4096
        self.b1_sm_cap = 262144
        self.b1_md_cap = 4 * 1024 * 1024
        self.b1_lg_cap = 20 * 1024 * 1024
        self.b1_sm_rm_cap = ((self.b1_sm_cap // 2) + 4095) // 4096 * 4096
        self.b1_md_rm_cap = ((self.b1_md_cap // 2) + 4095) // 4096 * 4096
        self.b1_lg_rm_cap = ((self.b1_lg_cap // 2) + 4095) // 4096 * 4096

        self._use_bar1_only = bool(self.has_cross_p2p and self.enable_bar1 and not self.force_ag)
        self._mm_dir = self._mm_h2sm = self._mm_hier_sm = None
        self._mm_ce = self._mm_ag = self._mm_agce = None
        self.ptr_dir = self.ptr_h2sm = self.ptr_hier_sm = 0
        self.ptr_ce = self.ptr_ag = self.ptr_agce = 0
        if self.has_pair_p2p and not self._use_bar1_only:
            tag = [f"tp4_v3_{os.getpid()}_{rank}"]
            tags = [None] * 4
            dist.all_gather_object(tags, tag[0], group=group)
            base_name = tags[0]
            self._mm_dir, self.ptr_dir = _setup_shm("dir", max_small_bytes)
            self._mm_h2sm, self.ptr_h2sm = _setup_shm("h2sm", self.host_cap_sm)
            self._mm_hier_sm, self.ptr_hier_sm = _setup_shm("hsm", self.host_cap_hier)
            self._mm_ce, self.ptr_ce = _setup_shm("ce", self.host_cap_hier)
            self._mm_ag, self.ptr_ag = _setup_shm("ag", max_ag_sm_bytes)
            self._mm_agce, self.ptr_agce = _setup_shm("agce", max_ag_ce_bytes)

        self.seq_dir = torch.zeros(128, dtype=torch.int32, device=device)
        self.seq_h2sm = torch.zeros(128, dtype=torch.int32, device=device)
        self.seq_hier_sm = torch.zeros(128, dtype=torch.int32, device=device)
        self.seq_b1_sm = torch.zeros(128, dtype=torch.int32, device=device)
        self.seq_b1_md = torch.zeros(128, dtype=torch.int32, device=device)
        self.seq_b1_lg = torch.zeros(128, dtype=torch.int32, device=device)
        self.seq_ag = torch.zeros(128, dtype=torch.int32, device=device)
        self._ce_seq = 0
        self._agce_seq = 0

        self.my_ipc_dir = self.pr_ipc_dir = 0
        self.my_ipc_sm = self.pr_ipc_sm = 0
        self.my_ipc_ce = self.pr_ipc_ce = 0
        self.my_ipc_ag = self.pr_ipc_ag = 0
        self.my_ipc_agce = self.pr_ipc_agce = 0
        self.my_b1_sm = self.pr_b1_sm = self.rm_b1_sm = 0
        self.my_b1_md = self.pr_b1_md = self.rm_b1_md = 0
        self.my_b1_lg = self.pr_b1_lg = self.rm_b1_lg = 0
        self._rem_buf = None
        if self.has_pair_p2p:
            def _align(x): return (x + 4095) // 4096 * 4096
            if self._use_bar1_only:
                sz_dir = sz_sm = sz_ce = sz_ag = sz_agce = 0
            else:
                sz_dir  = _align(128 * 128 + 2 * max_small_bytes)
                sz_sm   = _align(2 * 128 * 128 + 4 * max_small_bytes)
                sz_ce   = _align(2 * 128 * 128 + 4 * max_hier_bytes)
                sz_ag   = _align(128 * 128 + 2 * max_ag_sm_bytes)
                sz_agce = _align(128 * 128 + 2 * max_ag_ce_bytes)
            sz_b1_sm = _align(3 * 128 * 128 + 4 * self.b1_sm_cap + 2 * self.b1_sm_rm_cap) if self.has_cross_p2p else 0
            sz_b1_md = _align(3 * 128 * 128 + 4 * self.b1_md_cap + 2 * self.b1_md_rm_cap) if self.has_cross_p2p else 0
            sz_b1_lg = _align(3 * 128 * 128 + 4 * self.b1_lg_cap + 2 * self.b1_lg_rm_cap) if self.has_cross_p2p else 0
            total_ipc = sz_dir + sz_sm + sz_ce + sz_ag + sz_agce + sz_b1_sm + sz_b1_md + sz_b1_lg
            my_base = 0
            handle_bytes = None
            a_err: str | None = None
            try:
                my_base = ext.alloc_ipc_raw(total_ipc, dev_idx)
                handle_bytes = bytes(ext.get_ipc_handle(my_base))
            except Exception as ex:
                a_err = f"alloc_ipc_raw: {type(ex).__name__}: {ex}"
            _check_ok(a_err)
            hs = [None] * 4
            dist.all_gather_object(hs, handle_bytes, group=group)
            pr_base = rm_base = 0
            o_err: str | None = None
            try:
                pr_base = ext.open_ipc_handle(list(hs[self.pair_peer]), dev_idx)
                rm_base = ext.open_ipc_handle(list(hs[self.remote_peer]), dev_idx) if self.has_cross_p2p else 0
            except Exception as ex:
                o_err = f"open_ipc_handle: {type(ex).__name__}: {ex}"
            _check_ok(o_err)
            self._ipc_base_ptr = my_base
            off = 0
            if not self._use_bar1_only:
                self.my_ipc_dir,  self.pr_ipc_dir  = my_base + off, pr_base + off; off += sz_dir
                self.my_ipc_sm,   self.pr_ipc_sm   = my_base + off, pr_base + off; off += sz_sm
                self.my_ipc_ce,   self.pr_ipc_ce   = my_base + off, pr_base + off; off += sz_ce
                self.my_ipc_ag,   self.pr_ipc_ag   = my_base + off, pr_base + off; off += sz_ag
                self.my_ipc_agce, self.pr_ipc_agce = my_base + off, pr_base + off; off += sz_agce
            if self.has_cross_p2p:
                self.my_b1_sm, self.pr_b1_sm, self.rm_b1_sm = my_base + off, pr_base + off, rm_base + off; off += sz_b1_sm
                self.my_b1_md, self.pr_b1_md, self.rm_b1_md = my_base + off, pr_base + off, rm_base + off; off += sz_b1_md
                self.my_b1_lg, self.pr_b1_lg, self.rm_b1_lg = my_base + off, pr_base + off, rm_base + off
            if not self._use_bar1_only:
                self._rem_buf = torch.empty(self.host_cap_hier, dtype=torch.uint8, device=device)

        self.blocks_dir = _env_int("VLLM_TP4_BLOCKS_DIR", "SGLANG_TP4_BLOCKS_DIR", 4)
        self.blocks_h2sm = _env_int("VLLM_TP4_BLOCKS_H2SM", "SGLANG_TP4_BLOCKS_H2SM", 2)
        self.blocks_hier = _env_int("VLLM_TP4_BLOCKS_HIER", "SGLANG_TP4_BLOCKS_HIER", 32)
        self.blocks_ag = _env_int("VLLM_TP4_BLOCKS_AG", "SGLANG_TP4_BLOCKS_AG", 8)

    def eligible_ar(self, x: torch.Tensor) -> bool:
        if not x.is_cuda or not x.is_contiguous() or not self.has_pair_p2p:
            return False
        if x.dtype not in (torch.bfloat16, torch.float16, torch.float32):
            return False
        nbytes = x.numel() * x.element_size()
        if nbytes == 0 or nbytes % 16 != 0:
            return False
        if self.has_cross_p2p and self.enable_bar1:
            return nbytes >= 32 and nbytes <= self.bar1_max_bytes
        if nbytes <= self.max_small_bytes and (self.enable_hier2sm or self.enable_direct):
            return True
        capturing = False
        try:
            capturing = torch.cuda.is_current_stream_capturing()
        except Exception:
            capturing = False
        if capturing and nbytes > self.max_small_bytes:
            return False
        if self.enable_hier and nbytes <= self.hier_max:
            return True
        return False

    def all_reduce(self, x: torch.Tensor) -> torch.Tensor:
        ext = _ext()
        nbytes = x.numel() * x.element_size()
        out = torch.empty_like(x)

        if self.has_cross_p2p and self.enable_bar1 and nbytes >= 32 and nbytes <= self.bar1_max_bytes:
            if nbytes <= self.b1_sm_cap:
                ext.run_hier2_bar1(
                    x, out, self.my_b1_sm, self.pr_b1_sm, self.rm_b1_sm,
                    self.b1_sm_cap, self.b1_sm_rm_cap, self.rank, self.seq_b1_sm, 8,
                )
            elif nbytes <= self.b1_md_cap:
                ext.run_hier2_bar1(
                    x, out, self.my_b1_md, self.pr_b1_md, self.rm_b1_md,
                    self.b1_md_cap, self.b1_md_rm_cap, self.rank, self.seq_b1_md, 32,
                )
            else:
                ext.run_hier2_bar1(
                    x, out, self.my_b1_lg, self.pr_b1_lg, self.rm_b1_lg,
                    self.b1_lg_cap, self.b1_lg_rm_cap, self.rank, self.seq_b1_lg, 64,
                )
            return out

        if self._use_bar1_only:
            raise ValueError("Tensor size outside BAR1-only range; check eligible_ar(x) first.")

        if nbytes <= self.max_small_bytes:
            if self.enable_hier2sm and nbytes >= 32:
                ext.run_hier2_small(
                    x, out, self.my_ipc_sm, self.pr_ipc_sm, self.ptr_h2sm,
                    self.max_small_bytes, self.host_cap_sm, self.rank,
                    self.seq_h2sm, self.blocks_h2sm,
                )
                return out
            ext.run_hostar4_nvlink(
                x, out, self.my_ipc_dir, self.pr_ipc_dir, self.ptr_dir,
                self.max_small_bytes, self.rank, self.seq_dir, self.blocks_dir,
            )
            return out

        capturing = False
        try:
            capturing = torch.cuda.is_current_stream_capturing()
        except Exception:
            capturing = False
        if self.enable_ce and not capturing and nbytes >= self.ce_min_bytes:
            self._ce_seq += 1
            chunks = 2 if nbytes <= 3 * 1024 * 1024 else (4 if nbytes <= 24 * 1024 * 1024 else 8)
            ext.run_hierar4_ce(
                x, out, self._rem_buf, self.my_ipc_ce, self.pr_ipc_ce, self.ptr_ce,
                self.max_hier_bytes, self.host_cap_hier, self.rank,
                self._ce_seq, chunks, self.blocks_hier,
            )
            return out

        ext.run_hier2_small(
            x, out, self.my_ipc_ce, self.pr_ipc_ce, self.ptr_hier_sm,
            self.max_hier_bytes, self.host_cap_hier, self.rank,
            self.seq_hier_sm, self.blocks_hier,
        )
        return out

    def eligible_ag(self, x: torch.Tensor) -> bool:
        if not self.enable_ag or not self.has_pair_p2p or not x.is_cuda or not x.is_contiguous():
            return False
        # With full BAR1-P2P, NCCL_P2P_LEVEL=SYS beats /dev/shm AllGather across tested sizes.
        if self.has_cross_p2p and not self.force_ag:
            return False
        if x.dtype not in (torch.bfloat16, torch.float16, torch.float32):
            return False
        nbytes = x.numel() * x.element_size()
        if nbytes == 0 or nbytes % 16 != 0:
            return False
        capturing = False
        try:
            capturing = torch.cuda.is_current_stream_capturing()
        except Exception:
            capturing = False
        if self.enable_ag_ce and not capturing and nbytes >= self.ag_ce_min_bytes:
            return nbytes <= self.max_ag_ce_bytes
        return nbytes <= self.max_ag_sm_bytes

    def all_gather(self, x: torch.Tensor, out: torch.Tensor | None = None) -> torch.Tensor:
        ext = _ext()
        nbytes = x.numel() * x.element_size()
        if out is None:
            dst = torch.empty((4,) + tuple(x.shape), dtype=x.dtype, device=x.device)
        else:
            if not (out.is_contiguous() and out.dtype == x.dtype and out.device == x.device and out.numel() == 4 * x.numel()):
                raise ValueError("Invalid pre-allocated out tensor for TP4 all_gather")
            dst = out
        capturing = False
        try:
            capturing = torch.cuda.is_current_stream_capturing()
        except Exception:
            capturing = False
        if self.enable_ag_ce and not capturing and nbytes >= self.ag_ce_min_bytes:
            self._agce_seq += 1
            chunks = 1 if nbytes <= 3 * 1024 * 1024 else 2
            ext.run_hostag4_ce(
                x, dst, self.my_ipc_agce, self.pr_ipc_agce, self.ptr_agce,
                self.max_ag_ce_bytes, self.rank, self._agce_seq, chunks,
            )
            return dst
        ext.run_hostag4_nvlink(
            x, dst, self.my_ipc_ag, self.pr_ipc_ag, self.ptr_ag,
            self.max_ag_sm_bytes, self.rank, self.seq_ag, self.blocks_ag,
        )
        return dst

    def close(self) -> None:
        maps = getattr(self, "_shm_maps", None)
        if not maps:
            return
        self._shm_maps = []
        try:
            cudart = torch.cuda.cudart()
        except Exception:
            cudart = None
        for mm, ptr in maps:
            if cudart is not None and ptr:
                try:
                    cudart.cudaHostUnregister(ptr)
                except Exception:
                    pass
            try:
                mm.close()
            except Exception:
                pass

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass
