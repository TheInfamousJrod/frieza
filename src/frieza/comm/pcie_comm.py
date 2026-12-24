"""PCIe-CE v1: Pure user-space CUDA AllReduce & AllGather for NON-NVLink PCIe workstations (TP2 / TP4 / TP8).

Requires ZERO NVLink bridges, ZERO PCIe P2P, and ZERO out-of-tree kernel driver patches.
Works on any multi-GPU PCIe Linux rig (RTX 3090, 4090, 5090, A5000, A6000, L40S, etc.):
  1. Small AllReduce (<= ce_min_bytes, CUDA-Graph safe):
     - Direct SM writes to double-buffered pinned /dev/shm host RAM + per-block PTX
       st.release.sys / ld.acquire.sys sync + full-speed PCIe H2D read & strict rank-ordered
       FP32 accumulation (bit-exact across all ranks, 0 CPU proxy threads).
  2. Large AllReduce (> ce_min_bytes .. 40 MB, eager Copy-Engine DMA):
     - TP2: 1-stage chunk-pipelined full-duplex cudaMemcpyAsync (D2H + H2D overlapped on
       dedicated high/low priority non-blocking streams) + rank-ordered FP32 add.
     - TP4 / TP8: 2-stage chunk-pipelined full-duplex CE-DMA Reduce-Scatter + AllGather
       (40% less PCIe & host-RAM traffic than all-to-all; rotated peer schedule eliminates
       receiver contention; bit-exact across all ranks).
  3. Small AllGather (<= ag_ce_min_bytes, CUDA-Graph safe):
     - Direct SM write to /dev/shm overlapped with local VRAM copy + H2D peer read.
  4. Large AllGather (> ag_ce_min_bytes .. 16 MB, eager Copy-Engine DMA):
     - Chunk-pipelined full-duplex CE-DMA D2H + rotated H2D overlapped with local VRAM D2D copy.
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

constexpr int MAXW = 8;
constexpr int MAXB = 64;
constexpr int MAX_CHUNKS = 8;
constexpr int MAXF = 64;  // max per-rank flag slots in CE paths (up to 7 steps * 8 chunks = 56)

#define FRIEZA_CUDA_CHECK(expr)                                                 \
  do {                                                                          \
    cudaError_t _frz_err = (expr);                                              \
    TORCH_CHECK(_frz_err == cudaSuccess, #expr " failed: ",                     \
                cudaGetErrorString(_frz_err));                                  \
  } while (0)

#define FRIEZA_CUDA_CHECK_LAST(label)                                           \
  do {                                                                          \
    cudaError_t _frz_err = cudaGetLastError();                                  \
    TORCH_CHECK(_frz_err == cudaSuccess, label " launch failed: ",              \
                cudaGetErrorString(_frz_err));                                  \
  } while (0)

#ifdef FRIEZA_TEST_JITTER
__device__ __forceinline__ unsigned frieza_jitter_hash(
    int rank, int blk, unsigned seq, int site) {
  unsigned h = (unsigned)rank * 0x9e3779b9u
             ^ (unsigned)blk * 0x85ebca6bu
             ^ (unsigned)(threadIdx.x >> 5) * 0xc2b2ae35u
             ^ seq * 0x27d4eb2fu
             ^ (unsigned)site * 0x165667b1u;
  h ^= h >> 16;
  h *= 0x7feb352du;
  h ^= h >> 15;
  h *= 0x846ca68bu;
  h ^= h >> 16;
  return h;
}

__device__ __forceinline__ void frieza_jitter_spin(
    int rank, int blk, unsigned seq, int site) {
  unsigned h = frieza_jitter_hash(rank, blk, seq, site);
  unsigned ns = (h & 31u) == 0u ? (1024u + (h & 4095u)) : (h & 1023u);
  if (ns == 0u) return;
#if __CUDA_ARCH__ >= 700
  __nanosleep(ns);
#else
  long long target = clock64() + (long long)ns;
  while (clock64() < target) {}
#endif
}
#define FRIEZA_JITTER_SPIN(rank, blk, seq, site) frieza_jitter_spin((rank), (blk), (seq), (site))
#else
#define FRIEZA_JITTER_SPIN(rank, blk, seq, site) ((void)0)
#endif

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

template <typename T>
struct VecAcc;

template <>
struct VecAcc<__nv_bfloat16> {
  float f[8];
  __device__ __forceinline__ void load(uint4 v) {
    const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&v);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
      float2 t = __bfloat1622float2(p[i]);
      f[2 * i] = t.x;
      f[2 * i + 1] = t.y;
    }
  }
  __device__ __forceinline__ void add(uint4 v) {
    const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&v);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
      float2 t = __bfloat1622float2(p[i]);
      f[2 * i] += t.x;
      f[2 * i + 1] += t.y;
    }
  }
  __device__ __forceinline__ uint4 pack() const {
    uint4 r;
    __nv_bfloat162* p = reinterpret_cast<__nv_bfloat162*>(&r);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
      p[i] = __float22bfloat162_rn(make_float2(f[2 * i], f[2 * i + 1]));
    }
    return r;
  }
};

template <>
struct VecAcc<__half> {
  float f[8];
  __device__ __forceinline__ void load(uint4 v) {
    const __half2* p = reinterpret_cast<const __half2*>(&v);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
      float2 t = __half22float2(p[i]);
      f[2 * i] = t.x;
      f[2 * i + 1] = t.y;
    }
  }
  __device__ __forceinline__ void add(uint4 v) {
    const __half2* p = reinterpret_cast<const __half2*>(&v);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
      float2 t = __half22float2(p[i]);
      f[2 * i] += t.x;
      f[2 * i + 1] += t.y;
    }
  }
  __device__ __forceinline__ uint4 pack() const {
    uint4 r;
    __half2* p = reinterpret_cast<__half2*>(&r);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
      p[i] = __float22half2_rn(make_float2(f[2 * i], f[2 * i + 1]));
    }
    return r;
  }
};

template <>
struct VecAcc<float> {
  float f[4];
  __device__ __forceinline__ void load(uint4 v) {
    const float* p = reinterpret_cast<const float*>(&v);
    #pragma unroll
    for (int i = 0; i < 4; ++i) f[i] = p[i];
  }
  __device__ __forceinline__ void add(uint4 v) {
    const float* p = reinterpret_cast<const float*>(&v);
    #pragma unroll
    for (int i = 0; i < 4; ++i) f[i] += p[i];
  }
  __device__ __forceinline__ uint4 pack() const {
    uint4 r;
    float* p = reinterpret_cast<float*>(&r);
    #pragma unroll
    for (int i = 0; i < 4; ++i) p[i] = f[i];
    return r;
  }
};

// =========================================================================
// 1. Small Decode AllReduce (<= 262 KB, 100% CUDA-Graph Safe, Zero NVLink!)
// =========================================================================
template <typename T>
__global__ void pcie_ar_sm_kernel(
    const T* __restrict__ inp, T* __restrict__ outp, int64_t n,
    char* __restrict__ host, int64_t cap, int rank, int world_size,
    unsigned* __restrict__ seq) {
  const int b = blockIdx.x, nb = gridDim.x;
  const int64_t nvec = (n * (int64_t)sizeof(T)) >> 4;
  const int64_t per = (nvec + nb - 1) / nb;
  const int64_t lo = b * per, hi = min(nvec, lo + per);

  __shared__ unsigned s;
  if (threadIdx.x == 0) { s = seq[b] + 1; seq[b] = s; }
  __syncthreads();
  const unsigned my = s;
  const int par = (int)(my & 1u);

  unsigned* h_flags = reinterpret_cast<unsigned*>(host);
  const int64_t h_base = (int64_t)world_size * MAXB * 128;
  uint4* my_slot = reinterpret_cast<uint4*>(host + h_base + ((int64_t)rank * 2 + par) * cap);
  const uint4* d = reinterpret_cast<const uint4*>(inp);
  uint4* o = reinterpret_cast<uint4*>(outp);

  FRIEZA_JITTER_SPIN(rank, b, my, 1);
  for (int64_t i = lo + threadIdx.x; i < hi; i += blockDim.x) {
    my_slot[i] = d[i];
  }
  FRIEZA_JITTER_SPIN(rank, b, my, 2);
  __syncthreads();
  if (threadIdx.x == 0) {
    FRIEZA_JITTER_SPIN(rank, b, my, 2);
    st_rel_sys_u32(h_flags + (rank * MAXB + b) * 32, my);
    for (int p = 0; p < world_size; ++p) {
      if (p != rank) {
        while (ld_acq_sys_u32(h_flags + (p * MAXB + b) * 32) - my > 0x7fffffffu) {}
      }
    }
  }
  __syncthreads();
  FRIEZA_JITTER_SPIN(rank, b, my, 3);

  const uint4* slots[MAXW];
  #pragma unroll
  for (int p = 0; p < MAXW; ++p) {
    if (p < world_size) {
      slots[p] = reinterpret_cast<const uint4*>(host + h_base + ((int64_t)p * 2 + par) * cap);
    }
  }

  for (int64_t i = lo + threadIdx.x; i < hi; i += blockDim.x) {
    VecAcc<T> acc;
    uint4 v0 = (rank == 0) ? d[i] : ld_vol_v4(slots[0] + i);
    acc.load(v0);
    for (int p = 1; p < world_size; ++p) {
      uint4 vp = (p == rank) ? d[i] : ld_vol_v4(slots[p] + i);
      acc.add(vp);
    }
    o[i] = acc.pack();
  }
  FRIEZA_JITTER_SPIN(rank, b, my, 4);
}

// =========================================================================
// 2. Small AllGather (CUDA-Graph Safe, Zero NVLink!)
// =========================================================================
template <typename T>
__global__ void pcie_ag_sm_kernel(
    const T* __restrict__ inp, T* __restrict__ outp, int64_t n,
    char* __restrict__ host, int64_t cap, int rank, int world_size,
    unsigned* __restrict__ seq) {
  const int b = blockIdx.x, nb = gridDim.x;
  const int64_t nvec = (n * (int64_t)sizeof(T)) >> 4;
  const int64_t per = (nvec + nb - 1) / nb;
  const int64_t lo = b * per, hi = min(nvec, lo + per);

  __shared__ unsigned s;
  if (threadIdx.x == 0) { s = seq[b] + 1; seq[b] = s; }
  __syncthreads();
  const unsigned my = s;
  const int par = (int)(my & 1u);

  unsigned* h_flags = reinterpret_cast<unsigned*>(host);
  const int64_t h_base = (int64_t)world_size * MAXB * 128;
  uint4* my_slot = reinterpret_cast<uint4*>(host + h_base + ((int64_t)rank * 2 + par) * cap);
  const uint4* d = reinterpret_cast<const uint4*>(inp);
  uint4* o = reinterpret_cast<uint4*>(outp);
  uint4* o_self = o + (int64_t)rank * nvec;

  FRIEZA_JITTER_SPIN(rank, b, my, 1);
  for (int64_t i = lo + threadIdx.x; i < hi; i += blockDim.x) {
    uint4 v = d[i];
    my_slot[i] = v;
    o_self[i] = v;
  }
  FRIEZA_JITTER_SPIN(rank, b, my, 2);
  __syncthreads();
  if (threadIdx.x == 0) {
    FRIEZA_JITTER_SPIN(rank, b, my, 2);
    st_rel_sys_u32(h_flags + (rank * MAXB + b) * 32, my);
    for (int p = 0; p < world_size; ++p) {
      if (p != rank) {
        while (ld_acq_sys_u32(h_flags + (p * MAXB + b) * 32) - my > 0x7fffffffu) {}
      }
    }
  }
  __syncthreads();
  FRIEZA_JITTER_SPIN(rank, b, my, 3);

  for (int step = 1; step < world_size; ++step) {
    int p = (rank + step) % world_size;
    const uint4* src_p = reinterpret_cast<const uint4*>(host + h_base + ((int64_t)p * 2 + par) * cap);
    uint4* dst_p = o + (int64_t)p * nvec;
    for (int64_t i = lo + threadIdx.x; i < hi; i += blockDim.x) {
      dst_p[i] = ld_vol_v4(src_p + i);
    }
  }
  FRIEZA_JITTER_SPIN(rank, b, my, 4);
}

// =========================================================================
// 3. Copy-Engine Sync & Reduction Helper Kernels
// =========================================================================
__global__ void pcie_ce_set_flag_kernel(unsigned* flag, unsigned val) {
  FRIEZA_JITTER_SPIN((int)(((uintptr_t)flag >> 7) & 0x3fu), 0, val, 2);
  st_rel_sys_u32(flag, val);
}

__global__ void pcie_ce_wait_flag_kernel(const unsigned* flag, unsigned val) {
  while (ld_acq_sys_u32(flag) - val > 0x7fffffffu) {}
  FRIEZA_JITTER_SPIN((int)(((uintptr_t)flag >> 7) & 0x3fu), 0, val, 3);
}

// Strict rank-ordered 2-way FP32 sum in VRAM (used by TP2 CE AllReduce)
template <typename T>
__global__ void pcie_add2_kernel(
    const T* __restrict__ inp, const uint4* __restrict__ rem,
    T* __restrict__ outp, int64_t nvec, int rank) {
  const uint4* d = reinterpret_cast<const uint4*>(inp);
  uint4* o = reinterpret_cast<uint4*>(outp);
  const int64_t stride = (int64_t)gridDim.x * blockDim.x;
  for (int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; i < nvec; i += stride) {
    VecAcc<T> acc;
    if (rank == 0) {
      acc.load(d[i]);
      acc.add(rem[i]);
    } else {
      acc.load(rem[i]);
      acc.add(d[i]);
    }
    o[i] = acc.pack();
  }
}

// Strict rank-ordered W-way FP32 shard reduction in VRAM (used by TP4/TP8 RS+AG CE AllReduce)
// rem_base holds (W - 1) contiguous peer shards of stride `peer_stride_vec` (uint4 count):
// slot idx for peer p != rank is (p < rank ? p : p - 1).
template <typename T>
__global__ void pcie_reduce_shard_kernel(
    const uint4* __restrict__ my_shard, const uint4* __restrict__ rem_base,
    uint4* __restrict__ out_shard, int64_t shard_nvec, int64_t peer_stride_vec,
    int rank, int world_size) {
  const int64_t stride = (int64_t)gridDim.x * blockDim.x;
  for (int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; i < shard_nvec; i += stride) {
    VecAcc<T> acc;
    uint4 v0 = (rank == 0) ? my_shard[i] : rem_base[0 * peer_stride_vec + i];
    acc.load(v0);
    for (int p = 1; p < world_size; ++p) {
      uint4 vp;
      if (p == rank) {
        vp = my_shard[i];
      } else {
        int slot = (p < rank) ? p : (p - 1);
        vp = rem_base[(int64_t)slot * peer_stride_vec + i];
      }
      acc.add(vp);
    }
    out_shard[i] = acc.pack();
  }
}

struct PCIeCEState {
  cudaStream_t s_d2h = nullptr, s_h2d = nullptr;
  cudaEvent_t ev_s1 = nullptr, ev_d2h = nullptr, ev_h2d = nullptr;
  int dev = -1;
};
static PCIeCEState g_pce[16];

void init_pce_state(int dev) {
  TORCH_CHECK(dev >= 0 && dev < 16, "PCIeCE device index out of range: ", dev);
  if (g_pce[dev].dev == dev && g_pce[dev].s_d2h != nullptr) return;
  c10::cuda::CUDAGuard guard(dev);
  PCIeCEState& st = g_pce[dev];
  int lo_p = 0, hi_p = 0;
  FRIEZA_CUDA_CHECK(cudaDeviceGetStreamPriorityRange(&lo_p, &hi_p));
  auto cleanup = [&]() {
    if (st.ev_h2d) { cudaEventDestroy(st.ev_h2d); st.ev_h2d = nullptr; }
    if (st.ev_d2h) { cudaEventDestroy(st.ev_d2h); st.ev_d2h = nullptr; }
    if (st.ev_s1)  { cudaEventDestroy(st.ev_s1);  st.ev_s1 = nullptr; }
    if (st.s_h2d)  { cudaStreamDestroy(st.s_h2d); st.s_h2d = nullptr; }
    if (st.s_d2h)  { cudaStreamDestroy(st.s_d2h); st.s_d2h = nullptr; }
    st.dev = -1;
  };
  cudaError_t e;
  if ((e = cudaStreamCreateWithPriority(&st.s_d2h, cudaStreamNonBlocking, hi_p)) != cudaSuccess ||
      (e = cudaStreamCreateWithPriority(&st.s_h2d, cudaStreamNonBlocking, lo_p)) != cudaSuccess ||
      (e = cudaEventCreateWithFlags(&st.ev_s1, cudaEventDisableTiming)) != cudaSuccess ||
      (e = cudaEventCreateWithFlags(&st.ev_d2h, cudaEventDisableTiming)) != cudaSuccess ||
      (e = cudaEventCreateWithFlags(&st.ev_h2d, cudaEventDisableTiming)) != cudaSuccess) {
    cleanup();
    TORCH_CHECK(false, "init_pce_state failed: ", cudaGetErrorString(e));
  }
  st.dev = dev;
}

static inline void check_pcie_dtype(const torch::Tensor& inp, const torch::Tensor& out) {
  auto dt = inp.scalar_type();
  TORCH_CHECK(dt == torch::kBFloat16 || dt == torch::kFloat16 || dt == torch::kFloat32,
              "pcie_comm unsupported dtype");
  TORCH_CHECK(out.scalar_type() == dt && inp.is_cuda() && out.is_cuda() &&
              inp.is_contiguous() && out.is_contiguous(),
              "pcie_comm expects contiguous CUDA tensors with matching dtypes");
}

// =========================================================================
// 4. C++ Dispatch Wrappers
// =========================================================================
void run_pcie_ar_sm(torch::Tensor inp, torch::Tensor out, int64_t host_ptr,
                    int64_t cap, int64_t rank, int64_t world_size,
                    torch::Tensor seq, int64_t blocks) {
  int64_t nbytes = inp.numel() * (int64_t)inp.element_size();
  check_pcie_dtype(inp, out);
  TORCH_CHECK(world_size >= 2 && world_size <= MAXW, "pcie_ar_sm world_size out of range: ", world_size);
  TORCH_CHECK(rank >= 0 && rank < world_size, "pcie_ar_sm rank out of range: ", rank);
  TORCH_CHECK(blocks >= 1 && blocks <= MAXB, "pcie_ar_sm blocks out of range [1, ", MAXB, "]: ", blocks);
  TORCH_CHECK(seq.is_cuda() && seq.scalar_type() == torch::kInt32 && seq.numel() >= blocks,
              "pcie_ar_sm seq tensor too small for blocks=", blocks);
  TORCH_CHECK(nbytes > 0 && nbytes <= cap && (nbytes % 16 == 0), "pcie_ar_sm overflow prevented: ", nbytes);
  TORCH_CHECK(out.numel() * (int64_t)out.element_size() >= nbytes, "pcie_ar_sm out buffer too small");
  TORCH_CHECK(host_ptr != 0, "pcie_ar_sm host pointer is null (communicator closed?)");
  c10::cuda::CUDAGuard g(inp.device());
  auto s = c10::cuda::getCurrentCUDAStream(inp.device().index()).stream();
  auto* sp = reinterpret_cast<unsigned*>(seq.data_ptr<int32_t>());
  if (inp.scalar_type() == torch::kBFloat16)
    pcie_ar_sm_kernel<__nv_bfloat16><<<blocks, 256, 0, s>>>(
        (const __nv_bfloat16*)inp.data_ptr(), (__nv_bfloat16*)out.data_ptr(),
        inp.numel(), (char*)host_ptr, cap, (int)rank, (int)world_size, sp);
  else if (inp.scalar_type() == torch::kFloat16)
    pcie_ar_sm_kernel<__half><<<blocks, 256, 0, s>>>(
        (const __half*)inp.data_ptr(), (__half*)out.data_ptr(),
        inp.numel(), (char*)host_ptr, cap, (int)rank, (int)world_size, sp);
  else
    pcie_ar_sm_kernel<float><<<blocks, 256, 0, s>>>(
        inp.data_ptr<float>(), out.data_ptr<float>(),
        inp.numel(), (char*)host_ptr, cap, (int)rank, (int)world_size, sp);
  FRIEZA_CUDA_CHECK_LAST("pcie_ar_sm_kernel");
}

void run_pcie_ag_sm(torch::Tensor inp, torch::Tensor out, int64_t host_ptr,
                    int64_t cap, int64_t rank, int64_t world_size,
                    torch::Tensor seq, int64_t blocks) {
  int64_t nbytes = inp.numel() * (int64_t)inp.element_size();
  check_pcie_dtype(inp, out);
  TORCH_CHECK(world_size >= 2 && world_size <= MAXW, "pcie_ag_sm world_size out of range: ", world_size);
  TORCH_CHECK(rank >= 0 && rank < world_size, "pcie_ag_sm rank out of range: ", rank);
  TORCH_CHECK(blocks >= 1 && blocks <= MAXB, "pcie_ag_sm blocks out of range [1, ", MAXB, "]: ", blocks);
  TORCH_CHECK(seq.is_cuda() && seq.scalar_type() == torch::kInt32 && seq.numel() >= blocks,
              "pcie_ag_sm seq tensor too small for blocks=", blocks);
  TORCH_CHECK(nbytes > 0 && nbytes <= cap && (nbytes % 16 == 0), "pcie_ag_sm overflow prevented: ", nbytes);
  TORCH_CHECK(out.numel() * (int64_t)out.element_size() >= world_size * nbytes, "pcie_ag_sm out buffer too small");
  TORCH_CHECK(host_ptr != 0, "pcie_ag_sm host pointer is null (communicator closed?)");
  c10::cuda::CUDAGuard g(inp.device());
  auto s = c10::cuda::getCurrentCUDAStream(inp.device().index()).stream();
  auto* sp = reinterpret_cast<unsigned*>(seq.data_ptr<int32_t>());
  if (inp.scalar_type() == torch::kBFloat16)
    pcie_ag_sm_kernel<__nv_bfloat16><<<blocks, 256, 0, s>>>(
        (const __nv_bfloat16*)inp.data_ptr(), (__nv_bfloat16*)out.data_ptr(),
        inp.numel(), (char*)host_ptr, cap, (int)rank, (int)world_size, sp);
  else if (inp.scalar_type() == torch::kFloat16)
    pcie_ag_sm_kernel<__half><<<blocks, 256, 0, s>>>(
        (const __half*)inp.data_ptr(), (__half*)out.data_ptr(),
        inp.numel(), (char*)host_ptr, cap, (int)rank, (int)world_size, sp);
  else
    pcie_ag_sm_kernel<float><<<blocks, 256, 0, s>>>(
        inp.data_ptr<float>(), out.data_ptr<float>(),
        inp.numel(), (char*)host_ptr, cap, (int)rank, (int)world_size, sp);
  FRIEZA_CUDA_CHECK_LAST("pcie_ag_sm_kernel");
}

void run_pcie_ar_ce(torch::Tensor inp, torch::Tensor out, torch::Tensor rem_buf,
                    int64_t host_rs_ptr, int64_t host_ag_ptr,
                    int64_t cap_rs, int64_t cap_ag,
                    int64_t rank_i, int64_t world_size_i,
                    int64_t my_seq, int64_t num_chunks) {
  int dev = inp.device().index();
  int64_t nbytes = inp.numel() * (int64_t)inp.element_size();
  const int rank = (int)rank_i;
  const int W = (int)world_size_i;
  check_pcie_dtype(inp, out);
  TORCH_CHECK(W >= 2 && W <= MAXW, "pcie_ar_ce world_size out of range: ", W);
  TORCH_CHECK(rank >= 0 && rank < W, "pcie_ar_ce rank out of range: ", rank);
  TORCH_CHECK(nbytes > 0 && nbytes <= cap_rs && (nbytes % 16 == 0), "pcie_ar_ce overflow prevented: ", nbytes);
  TORCH_CHECK(out.numel() * (int64_t)out.element_size() >= nbytes, "pcie_ar_ce out buffer too small");
  TORCH_CHECK(rem_buf.is_cuda() && rem_buf.is_contiguous(), "pcie_ar_ce rem_buf must be contiguous CUDA tensor");
  TORCH_CHECK(host_rs_ptr != 0, "pcie_ar_ce host_rs pointer is null (communicator closed?)");

  const int64_t rem_bytes = rem_buf.numel() * (int64_t)rem_buf.element_size();
  if (W == 2) {
    TORCH_CHECK(rem_bytes >= nbytes, "pcie_ar_ce rem_buf too small for TP2: ", rem_bytes, " < ", nbytes);
  } else {
    TORCH_CHECK(host_ag_ptr != 0, "pcie_ar_ce host_ag pointer is null (communicator closed?)");
  }

  // Compute shard layout upfront so cap_ag and rem_buf are verified before any CUDA work.
  int64_t s_vec_off[MAXW], s_vec_len[MAXW];
  int64_t s_off[MAXW], s_len[MAXW];
  const int64_t nvec = nbytes >> 4;
  if (W >= 3) {
    int64_t base_v = nvec / W, rem_v = nvec % W;
    int64_t cur_v = 0;
    for (int k = 0; k < W; ++k) {
      int64_t lv = base_v + (k < rem_v ? 1 : 0);
      s_vec_off[k] = cur_v;
      s_vec_len[k] = lv;
      s_off[k] = cur_v * 16;
      s_len[k] = lv * 16;
      TORCH_CHECK(s_len[k] <= cap_ag,
                  "pcie_ar_ce shard exceeds cap_ag: shard=", k, " len=", s_len[k], " > cap_ag=", cap_ag);
      cur_v += lv;
    }
    int64_t need_rem = (int64_t)(W - 1) * s_len[rank];
    TORCH_CHECK(rem_bytes >= need_rem,
                "pcie_ar_ce rem_buf too small: ", rem_bytes, " < ", need_rem);
  }

  init_pce_state(dev);
  PCIeCEState& st = g_pce[dev];
  c10::cuda::CUDAGuard guard(dev);
  auto ms = c10::cuda::getCurrentCUDAStream(dev).stream();

  const unsigned my = (unsigned)my_seq;
  const int par = (int)(my & 1u);
  const char* src = (const char*)inp.data_ptr();
  char* dst = (char*)out.data_ptr();
  char* rem = (char*)rem_buf.data_ptr();

  char* h_rs = (char*)host_rs_ptr;
  unsigned* rs_flags = reinterpret_cast<unsigned*>(h_rs);
  const int64_t rs_base = (int64_t)W * MAXF * 128;

  // --- Fast 1-Stage Direct Full-Duplex CE-DMA for TP2 (W == 2) ---
  if (W == 2) {
    const int peer = rank ^ 1;
    char* h_mine = h_rs + rs_base + ((int64_t)rank * 2 + par) * cap_rs;
    char* h_peer = h_rs + rs_base + ((int64_t)peer * 2 + par) * cap_rs;

    FRIEZA_CUDA_CHECK(cudaEventRecord(st.ev_s1, ms));
    FRIEZA_CUDA_CHECK(cudaStreamWaitEvent(st.s_d2h, st.ev_s1, 0));
    FRIEZA_CUDA_CHECK(cudaStreamWaitEvent(st.s_h2d, st.ev_s1, 0));

    int P = max(1, min((int)num_chunks, MAX_CHUNKS));
    int64_t cbytes = ((nbytes / P) + 15) & ~15LL;
    for (int c = 0; c < P; ++c) {
      int64_t off = c * cbytes;
      int64_t len = (c == P - 1) ? (nbytes - off) : min(cbytes, nbytes - off);
      if (len <= 0) break;
      FRIEZA_CUDA_CHECK(cudaMemcpyAsync(h_mine + off, src + off, len, cudaMemcpyDeviceToHost, st.s_d2h));
      pcie_ce_set_flag_kernel<<<1, 1, 0, st.s_d2h>>>(rs_flags + (rank * MAXF + c) * 32, my);
      FRIEZA_CUDA_CHECK_LAST("pcie_ce_set_flag_kernel");
      pcie_ce_wait_flag_kernel<<<1, 1, 0, st.s_h2d>>>(rs_flags + (peer * MAXF + c) * 32, my);
      FRIEZA_CUDA_CHECK_LAST("pcie_ce_wait_flag_kernel");
      FRIEZA_CUDA_CHECK(cudaMemcpyAsync(rem + off, h_peer + off, len, cudaMemcpyHostToDevice, st.s_h2d));
    }

    FRIEZA_CUDA_CHECK(cudaEventRecord(st.ev_d2h, st.s_d2h));
    FRIEZA_CUDA_CHECK(cudaEventRecord(st.ev_h2d, st.s_h2d));
    FRIEZA_CUDA_CHECK(cudaStreamWaitEvent(ms, st.ev_h2d, 0));
    FRIEZA_CUDA_CHECK(cudaStreamWaitEvent(ms, st.ev_d2h, 0));

    const uint4* rem_v4 = reinterpret_cast<const uint4*>(rem);
    if (inp.scalar_type() == torch::kBFloat16)
      pcie_add2_kernel<__nv_bfloat16><<<64, 256, 0, ms>>>(
          (const __nv_bfloat16*)src, rem_v4, (__nv_bfloat16*)dst, nvec, rank);
    else if (inp.scalar_type() == torch::kFloat16)
      pcie_add2_kernel<__half><<<64, 256, 0, ms>>>(
          (const __half*)src, rem_v4, (__half*)dst, nvec, rank);
    else
      pcie_add2_kernel<float><<<64, 256, 0, ms>>>(
          (const float*)src, rem_v4, (float*)dst, nvec, rank);
    FRIEZA_CUDA_CHECK_LAST("pcie_add2_kernel");
    return;
  }

  // --- General W >= 3 (TP4 / TP8): 2-Stage Chunk-Pipelined RS + AG Full-Duplex CE-DMA ---
  // Per-peer stride inside rem_buf (16-byte aligned)
  int64_t my_shard_vec = s_vec_len[rank];
  int64_t peer_stride_bytes = s_len[rank];

  // Stage 1: Reduce-Scatter (each rank sends its (W-1) non-owned shards in rotated order,
  // and simultaneously receives the (W-1) peer copies of its own shard `rank`).
  int C = max(1, min((int)num_chunks, MAXF / max(1, W - 1)));
  FRIEZA_CUDA_CHECK(cudaEventRecord(st.ev_s1, ms));
  FRIEZA_CUDA_CHECK(cudaStreamWaitEvent(st.s_d2h, st.ev_s1, 0));
  FRIEZA_CUDA_CHECK(cudaStreamWaitEvent(st.s_h2d, st.ev_s1, 0));

  char* h_rs_mine = h_rs + rs_base + ((int64_t)rank * 2 + par) * cap_rs;
  for (int step = 1; step < W; ++step) {
    int dst_peer = (rank + step) % W;       // shard owned by dst_peer that we push D2H
    int src_peer = (rank + W - step) % W;   // peer pushing our shard `rank` that we pull H2D
    int slot_idx = (src_peer < rank) ? src_peer : (src_peer - 1);

    int64_t d_base = s_off[dst_peer];
    int64_t d_tot  = s_len[dst_peer];
    int64_t d_cb   = ((d_tot / C) + 15) & ~15LL;

    int64_t r_base = s_off[rank];
    int64_t r_tot  = s_len[rank];
    int64_t r_cb   = ((r_tot / C) + 15) & ~15LL;
    char* h_rs_src = h_rs + rs_base + ((int64_t)src_peer * 2 + par) * cap_rs;
    char* rem_slot = rem + (int64_t)slot_idx * peer_stride_bytes;

    for (int c = 0; c < C; ++c) {
      int fidx = (step - 1) * C + c;
      int64_t doff = c * d_cb;
      int64_t dlen = (c == C - 1) ? (d_tot - doff) : min(d_cb, d_tot - doff);
      if (dlen > 0) {
        FRIEZA_CUDA_CHECK(cudaMemcpyAsync(h_rs_mine + d_base + doff, src + d_base + doff, dlen,
                                          cudaMemcpyDeviceToHost, st.s_d2h));
      }
      pcie_ce_set_flag_kernel<<<1, 1, 0, st.s_d2h>>>(rs_flags + (rank * MAXF + fidx) * 32, my);
      FRIEZA_CUDA_CHECK_LAST("pcie_ce_set_flag_kernel");

      pcie_ce_wait_flag_kernel<<<1, 1, 0, st.s_h2d>>>(rs_flags + (src_peer * MAXF + fidx) * 32, my);
      FRIEZA_CUDA_CHECK_LAST("pcie_ce_wait_flag_kernel");
      int64_t roff = c * r_cb;
      int64_t rlen = (c == C - 1) ? (r_tot - roff) : min(r_cb, r_tot - roff);
      if (rlen > 0) {
        FRIEZA_CUDA_CHECK(cudaMemcpyAsync(rem_slot + roff, h_rs_src + r_base + roff, rlen,
                                          cudaMemcpyHostToDevice, st.s_h2d));
      }
    }
  }

  FRIEZA_CUDA_CHECK(cudaEventRecord(st.ev_d2h, st.s_d2h));
  FRIEZA_CUDA_CHECK(cudaEventRecord(st.ev_h2d, st.s_h2d));
  FRIEZA_CUDA_CHECK(cudaStreamWaitEvent(ms, st.ev_h2d, 0));
  FRIEZA_CUDA_CHECK(cudaStreamWaitEvent(ms, st.ev_d2h, 0));

  // Reduce owned shard in strict FP32 rank order 0..W-1 -> write directly to out[s_off[rank]]
  const uint4* my_shard_v4  = reinterpret_cast<const uint4*>(src + s_off[rank]);
  const uint4* rem_v4       = reinterpret_cast<const uint4*>(rem);
  uint4* out_shard_v4       = reinterpret_cast<uint4*>(dst + s_off[rank]);
  if (my_shard_vec > 0) {
    if (inp.scalar_type() == torch::kBFloat16)
      pcie_reduce_shard_kernel<__nv_bfloat16><<<64, 256, 0, ms>>>(
          my_shard_v4, rem_v4, out_shard_v4, my_shard_vec, my_shard_vec, rank, W);
    else if (inp.scalar_type() == torch::kFloat16)
      pcie_reduce_shard_kernel<__half><<<64, 256, 0, ms>>>(
          my_shard_v4, rem_v4, out_shard_v4, my_shard_vec, my_shard_vec, rank, W);
    else
      pcie_reduce_shard_kernel<float><<<64, 256, 0, ms>>>(
          my_shard_v4, rem_v4, out_shard_v4, my_shard_vec, my_shard_vec, rank, W);
    FRIEZA_CUDA_CHECK_LAST("pcie_reduce_shard_kernel");
  }

  // Stage 2: AllGather reduced shards (D2H our reduced shard + H2D peers' reduced shards into out)
  char* h_ag = (char*)host_ag_ptr;
  unsigned* ag_flags = reinterpret_cast<unsigned*>(h_ag);
  const int64_t ag_base = (int64_t)W * MAXF * 128;
  char* h_ag_mine = h_ag + ag_base + ((int64_t)rank * 2 + par) * cap_ag;

  int C2 = max(1, min((int)num_chunks, MAX_CHUNKS));
  FRIEZA_CUDA_CHECK(cudaEventRecord(st.ev_s1, ms));
  FRIEZA_CUDA_CHECK(cudaStreamWaitEvent(st.s_d2h, st.ev_s1, 0));
  FRIEZA_CUDA_CHECK(cudaStreamWaitEvent(st.s_h2d, st.ev_s1, 0));

  int64_t my_len = s_len[rank];
  int64_t my_cb  = ((my_len / C2) + 15) & ~15LL;
  for (int c = 0; c < C2; ++c) {
    int64_t off = c * my_cb;
    int64_t len = (c == C2 - 1) ? (my_len - off) : min(my_cb, my_len - off);
    if (len > 0) {
      FRIEZA_CUDA_CHECK(cudaMemcpyAsync(h_ag_mine + off, dst + s_off[rank] + off, len,
                                        cudaMemcpyDeviceToHost, st.s_d2h));
    }
    pcie_ce_set_flag_kernel<<<1, 1, 0, st.s_d2h>>>(ag_flags + (rank * MAXF + c) * 32, my);
    FRIEZA_CUDA_CHECK_LAST("pcie_ce_set_flag_kernel");

    for (int step = 1; step < W; ++step) {
      int p = (rank + step) % W;
      pcie_ce_wait_flag_kernel<<<1, 1, 0, st.s_h2d>>>(ag_flags + (p * MAXF + c) * 32, my);
      FRIEZA_CUDA_CHECK_LAST("pcie_ce_wait_flag_kernel");
      int64_t plen = s_len[p];
      int64_t pcb  = ((plen / C2) + 15) & ~15LL;
      int64_t poff = c * pcb;
      int64_t clen = (c == C2 - 1) ? (plen - poff) : min(pcb, plen - poff);
      if (clen > 0) {
        char* h_ag_p = h_ag + ag_base + ((int64_t)p * 2 + par) * cap_ag;
        FRIEZA_CUDA_CHECK(cudaMemcpyAsync(dst + s_off[p] + poff, h_ag_p + poff, clen,
                                          cudaMemcpyHostToDevice, st.s_h2d));
      }
    }
  }

  FRIEZA_CUDA_CHECK(cudaEventRecord(st.ev_d2h, st.s_d2h));
  FRIEZA_CUDA_CHECK(cudaEventRecord(st.ev_h2d, st.s_h2d));
  FRIEZA_CUDA_CHECK(cudaStreamWaitEvent(ms, st.ev_h2d, 0));
  FRIEZA_CUDA_CHECK(cudaStreamWaitEvent(ms, st.ev_d2h, 0));
}

void run_pcie_ag_ce(torch::Tensor inp, torch::Tensor out, int64_t host_ptr,
                    int64_t cap, int64_t rank_i, int64_t world_size_i,
                    int64_t my_seq, int64_t num_chunks) {
  int dev = inp.device().index();
  int64_t nbytes = inp.numel() * (int64_t)inp.element_size();
  const int rank = (int)rank_i;
  const int W = (int)world_size_i;
  check_pcie_dtype(inp, out);
  TORCH_CHECK(W >= 2 && W <= MAXW, "pcie_ag_ce world_size out of range: ", W);
  TORCH_CHECK(rank >= 0 && rank < W, "pcie_ag_ce rank out of range: ", rank);
  TORCH_CHECK(nbytes > 0 && nbytes <= cap && (nbytes % 16 == 0), "pcie_ag_ce overflow prevented: ", nbytes);
  TORCH_CHECK(out.numel() * (int64_t)out.element_size() >= (int64_t)W * nbytes, "pcie_ag_ce out buffer too small");
  TORCH_CHECK(host_ptr != 0, "pcie_ag_ce host pointer is null (communicator closed?)");
  const char* src = (const char*)inp.data_ptr();
  char* dst = (char*)out.data_ptr();
  const uintptr_t src_lo = reinterpret_cast<uintptr_t>(src);
  const uintptr_t src_hi = src_lo + (size_t)nbytes;
  const uintptr_t dst_lo = reinterpret_cast<uintptr_t>(dst);
  const uintptr_t dst_hi = dst_lo + (size_t)W * (size_t)nbytes;
  TORCH_CHECK(src_hi <= dst_lo || dst_hi <= src_lo,
              "pcie_ag_ce input and output tensors must not overlap");
  init_pce_state(dev);
  PCIeCEState& st = g_pce[dev];
  c10::cuda::CUDAGuard guard(dev);
  auto ms = c10::cuda::getCurrentCUDAStream(dev).stream();

  const unsigned my = (unsigned)my_seq;
  const int par = (int)(my & 1u);

  char* host = (char*)host_ptr;
  unsigned* flags = reinterpret_cast<unsigned*>(host);
  const int64_t h_base = (int64_t)W * MAXF * 128;
  char* h_mine = host + h_base + ((int64_t)rank * 2 + par) * cap;

  FRIEZA_CUDA_CHECK(cudaEventRecord(st.ev_s1, ms));
  FRIEZA_CUDA_CHECK(cudaStreamWaitEvent(st.s_d2h, st.ev_s1, 0));
  FRIEZA_CUDA_CHECK(cudaStreamWaitEvent(st.s_h2d, st.ev_s1, 0));

  // Local VRAM copy runs concurrently on ms
  FRIEZA_CUDA_CHECK(cudaMemcpyAsync(dst + (int64_t)rank * nbytes, src, nbytes, cudaMemcpyDeviceToDevice, ms));

  int P = max(1, min((int)num_chunks, MAX_CHUNKS));
  int64_t cbytes = ((nbytes / P) + 15) & ~15LL;
  for (int c = 0; c < P; ++c) {
    int64_t off = c * cbytes;
    int64_t len = (c == P - 1) ? (nbytes - off) : min(cbytes, nbytes - off);
    if (len <= 0) break;
    FRIEZA_CUDA_CHECK(cudaMemcpyAsync(h_mine + off, src + off, len, cudaMemcpyDeviceToHost, st.s_d2h));
    pcie_ce_set_flag_kernel<<<1, 1, 0, st.s_d2h>>>(flags + (rank * MAXF + c) * 32, my);
    FRIEZA_CUDA_CHECK_LAST("pcie_ce_set_flag_kernel");

    for (int step = 1; step < W; ++step) {
      int p = (rank + step) % W;
      pcie_ce_wait_flag_kernel<<<1, 1, 0, st.s_h2d>>>(flags + (p * MAXF + c) * 32, my);
      FRIEZA_CUDA_CHECK_LAST("pcie_ce_wait_flag_kernel");
      char* h_p = host + h_base + ((int64_t)p * 2 + par) * cap;
      FRIEZA_CUDA_CHECK(cudaMemcpyAsync(dst + (int64_t)p * nbytes + off, h_p + off, len,
                                        cudaMemcpyHostToDevice, st.s_h2d));
    }
  }

  FRIEZA_CUDA_CHECK(cudaEventRecord(st.ev_d2h, st.s_d2h));
  FRIEZA_CUDA_CHECK(cudaEventRecord(st.ev_h2d, st.s_h2d));
  FRIEZA_CUDA_CHECK(cudaStreamWaitEvent(ms, st.ev_h2d, 0));
  FRIEZA_CUDA_CHECK(cudaStreamWaitEvent(ms, st.ev_d2h, 0));
}
"""

CPP_SRC = r"""
#include <cstdint>
#include <torch/extension.h>
void run_pcie_ar_sm(torch::Tensor, torch::Tensor, int64_t, int64_t, int64_t, int64_t, torch::Tensor, int64_t);
void run_pcie_ag_sm(torch::Tensor, torch::Tensor, int64_t, int64_t, int64_t, int64_t, torch::Tensor, int64_t);
void run_pcie_ar_ce(torch::Tensor, torch::Tensor, torch::Tensor, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t);
void run_pcie_ag_ce(torch::Tensor, torch::Tensor, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t);
"""

_MOD = None
_MOD_JITTER = None
MAX_BLOCKS = 64


def _clamp_blocks(raw: int, name: str, max_blocks: int = MAX_BLOCKS, rank: int = 0) -> int:
    val = int(raw)
    clamped = max(1, min(val, max_blocks))
    if clamped != val and rank == 0:
        print(f"[frieza] Clamping {name}={val} to [1, {max_blocks}] -> {clamped}", flush=True)
    return clamped


def _ext(clear_lock: bool = False, tag: str = ""):
    global _MOD, _MOD_JITTER
    jitter = os.environ.get("FRIEZA_TEST_JITTER", "0") == "1"
    cached = _MOD_JITTER if jitter else _MOD
    if cached is None:
        maj, min_ = torch.cuda.get_device_capability()
        os.environ["TORCH_CUDA_ARCH_LIST"] = f"{maj}.{min_}"
        bdir = os.environ.get("PCIECE_BUILD_DIR", os.path.expanduser("~/.cache/frieza_pcie_ce_v2_build"))
        if jitter:
            bdir = f"{bdir}_jitter"
        if tag:
            bdir = f"{bdir}_{tag}"
        os.makedirs(bdir, exist_ok=True)
        if clear_lock:
            try:
                os.remove(os.path.join(bdir, "lock"))
            except OSError:
                pass
        ext_name = "pcie_ce_ext_v2_jitter" if jitter else "pcie_ce_ext_v2"
        cflags = ["-O3", "-DFRIEZA_TEST_JITTER"] if jitter else ["-O3"]
        cached = load_inline(
            name=ext_name,
            cpp_sources=CPP_SRC,
            cuda_sources=CUDA_SRC,
            functions=[
                "run_pcie_ar_sm",
                "run_pcie_ag_sm",
                "run_pcie_ar_ce",
                "run_pcie_ag_ce",
            ],
            extra_cuda_cflags=cflags,
            build_directory=bdir,
            verbose=False,
        )
        if jitter:
            _MOD_JITTER = cached
        else:
            _MOD = cached
    return cached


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
            libc.madvise(al, alen, 25)  # MADV_COLLAPSE
    except Exception:
        pass


class PCIeCEComm:
    """Drop-in pure-PCIe (zero-NVLink, zero-P2P) AllReduce & AllGather for TP2 / TP4 / TP8."""

    def __init__(self, group, rank: int, world_size: int, device: torch.device,
                 max_small_bytes: int = 262144,
                 max_ar_bytes: int = 40 * 1024 * 1024,
                 max_ag_sm_bytes: int = 1024 * 1024,
                 max_ag_ce_bytes: int = 16 * 1024 * 1024):
        import torch.distributed as dist

        assert 2 <= world_size <= 8, f"PCIeCEComm supports world_size 2..8, got {world_size}"
        self.rank = rank
        self.world_size = world_size
        self.device = device
        self.max_small_bytes = max_small_bytes
        self.max_ar_bytes = max_ar_bytes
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

        default_ce_min = 262144 if world_size >= 4 else 196608
        default_blocks_ar = 8 if world_size >= 4 else 4
        self.ce_min_bytes = max(
            0,
            min(_env_int("VLLM_PCIE_CE_MIN_BYTES", "SGLANG_PCIE_CE_MIN_BYTES", default_ce_min), max_small_bytes),
        )
        self.ag_ce_min_bytes = max(
            0,
            min(_env_int("VLLM_PCIE_AG_CE_MIN_BYTES", "SGLANG_PCIE_AG_CE_MIN_BYTES", 131072), max_ag_sm_bytes),
        )
        self.enable_ar = _env_flag("VLLM_PCIE_AR", "SGLANG_PCIE_AR", "1")
        self.enable_ar_ce = _env_flag("VLLM_PCIE_AR_CE", "SGLANG_PCIE_AR_CE", "1")
        self.enable_ag = _env_flag("VLLM_PCIE_AG", "SGLANG_PCIE_AG", "1")
        self.enable_ag_ce = _env_flag("VLLM_PCIE_AG_CE", "SGLANG_PCIE_AG_CE", "1")
        def _cfg_blocks(vk: str, sk: str, default: int) -> int:
            raw_v = os.environ.get(vk)
            if raw_v is not None:
                raw, key = int(raw_v), vk
            else:
                raw_s = os.environ.get(sk)
                if raw_s is not None:
                    raw, key = int(raw_s), sk
                else:
                    raw, key = default, vk
            return _clamp_blocks(raw, key, MAX_BLOCKS, rank=rank)

        self.blocks_ar_sm = _cfg_blocks("VLLM_PCIE_BLOCKS_AR_SM", "SGLANG_PCIE_BLOCKS_AR_SM", default_blocks_ar)
        self.blocks_ag_sm = _cfg_blocks("VLLM_PCIE_BLOCKS_AG_SM", "SGLANG_PCIE_BLOCKS_AG_SM", 8)
        max_conn = int(os.environ.get("CUDA_DEVICE_MAX_CONNECTIONS", "8"))
        if max_conn < 4 and (self.enable_ar_ce or self.enable_ag_ce):
            self.enable_ar_ce = False
            self.enable_ag_ce = False
            if rank == 0:
                print(
                    f"[frieza] CUDA_DEVICE_MAX_CONNECTIONS={max_conn} < 4: disabling multi-stream CE paths to avoid deadlock.",
                    flush=True,
                )

        dev_idx = device.index if device.index is not None else torch.cuda.current_device()
        devs = [None] * world_size
        dist.all_gather_object(devs, dev_idx, group=group)
        stage_tag = "g" + "_".join(str(d) for d in sorted(devs))

        self._shm_maps: list[tuple[mmap.mmap, int]] = []

        def _check_ok(local_err: str | None) -> None:
            errs = [None] * world_size
            dist.all_gather_object(errs, local_err, group=group)
            bad = [f"rank {i}: {e}" for i, e in enumerate(errs) if e]
            if bad:
                self.close()
                raise RuntimeError("PCIeCEComm init failed: " + "; ".join(bad))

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

        tag = [f"pcie_ce_v1_{os.getpid()}_{rank}"]
        tags = [None] * world_size
        dist.all_gather_object(tags, tag[0], group=group)
        base_name = tags[0]

        def _setup_shm(suffix: str, flag_slots: int, cap_bytes: int):
            align_2m = 2 * 1024 * 1024
            cap_aligned = (cap_bytes + 4095) // 4096 * 4096
            size = world_size * flag_slots * 128 + world_size * 2 * cap_aligned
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
            errs = [None] * world_size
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
                raise RuntimeError("PCIeCEComm shm failed: " + "; ".join(bad))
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
            return mm, ptr, cap_aligned

        self._mm_ar_sm, self.ptr_ar_sm, self.cap_ar_sm = _setup_shm("ar_sm", 64, max_small_bytes)
        self._mm_ag_sm, self.ptr_ag_sm, self.cap_ag_sm = _setup_shm("ag_sm", 64, max_ag_sm_bytes)
        self._mm_ar_rs, self.ptr_ar_rs, self.cap_ar_rs = _setup_shm("ar_rs", 64, max_ar_bytes)
        max_shard = ((max_ar_bytes // world_size) + 4095) // 4096 * 4096
        if world_size > 2:
            self._mm_ar_ag, self.ptr_ar_ag, self.cap_ar_ag = _setup_shm("ar_ag", 64, max_shard)
            rem_bytes = (world_size - 1) * max_shard
        else:
            self._mm_ar_ag, self.ptr_ar_ag, self.cap_ar_ag = None, 0, 0
            rem_bytes = max_ar_bytes
        self._mm_ag_ce, self.ptr_ag_ce, self.cap_ag_ce = _setup_shm("ag_ce", 64, max_ag_ce_bytes)

        buf_err: str | None = None
        try:
            self.seq_ar_sm = torch.zeros(64, dtype=torch.int32, device=device)
            self.seq_ag_sm = torch.zeros(64, dtype=torch.int32, device=device)
            self._rem_buf = torch.empty(rem_bytes, dtype=torch.uint8, device=device)
        except Exception as ex:
            buf_err = f"seq/rem_buf alloc: {type(ex).__name__}: {ex}"
        _check_ok(buf_err)
        self._ce_ar_seq = 0
        self._ce_ag_seq = 0

    def eligible_ar(self, x: torch.Tensor) -> bool:
        if not self.enable_ar or not x.is_cuda or not x.is_contiguous():
            return False
        if x.dtype not in (torch.bfloat16, torch.float16, torch.float32):
            return False
        nbytes = x.numel() * x.element_size()
        if nbytes == 0 or nbytes % 16 != 0:
            return False
        if nbytes <= self.max_small_bytes:
            return True
        capturing = False
        try:
            capturing = torch.cuda.is_current_stream_capturing()
        except Exception:
            capturing = False
        if self.enable_ar_ce and not capturing and nbytes <= self.max_ar_bytes:
            return True
        return False

    def all_reduce(self, x: torch.Tensor) -> torch.Tensor:
        ext = _ext()
        nbytes = x.numel() * x.element_size()
        out = torch.empty_like(x)

        capturing = False
        try:
            capturing = torch.cuda.is_current_stream_capturing()
        except Exception:
            capturing = False

        if self.enable_ar_ce and not capturing and nbytes > self.ce_min_bytes:
            self._ce_ar_seq += 1
            if self.world_size == 2:
                chunks = 2 if nbytes <= 2 * 1024 * 1024 else (4 if nbytes <= 16 * 1024 * 1024 else 8)
            else:
                chunks = 1 if nbytes <= 1024 * 1024 else (2 if nbytes <= 12 * 1024 * 1024 else 4)
            ext.run_pcie_ar_ce(
                x, out, self._rem_buf,
                self.ptr_ar_rs, self.ptr_ar_ag,
                self.cap_ar_rs, self.cap_ar_ag,
                self.rank, self.world_size,
                self._ce_ar_seq, chunks,
            )
            return out

        ext.run_pcie_ar_sm(
            x, out, self.ptr_ar_sm, self.cap_ar_sm,
            self.rank, self.world_size, self.seq_ar_sm, self.blocks_ar_sm,
        )
        return out

    def eligible_ag(self, x: torch.Tensor) -> bool:
        if not self.enable_ag or not x.is_cuda or not x.is_contiguous():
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
            dst = torch.empty((self.world_size,) + tuple(x.shape), dtype=x.dtype, device=x.device)
        else:
            if not (
                out.is_contiguous()
                and out.dtype == x.dtype
                and out.device == x.device
                and out.numel() == self.world_size * x.numel()
            ):
                raise ValueError("Invalid pre-allocated out tensor for PCIeCE all_gather")
            dst = out

        capturing = False
        try:
            capturing = torch.cuda.is_current_stream_capturing()
        except Exception:
            capturing = False

        if self.enable_ag_ce and not capturing and nbytes >= self.ag_ce_min_bytes:
            self._ce_ag_seq += 1
            chunks = 1 if nbytes <= 2 * 1024 * 1024 else (2 if nbytes <= 8 * 1024 * 1024 else 4)
            ext.run_pcie_ag_ce(
                x, dst, self.ptr_ag_ce, self.cap_ag_ce,
                self.rank, self.world_size, self._ce_ag_seq, chunks,
            )
            return dst

        ext.run_pcie_ag_sm(
            x, dst, self.ptr_ag_sm, self.cap_ag_sm,
            self.rank, self.world_size, self.seq_ag_sm, self.blocks_ag_sm,
        )
        return dst

    def close(self) -> None:
        self.ptr_ar_sm = self.ptr_ag_sm = 0
        self.ptr_ar_rs = self.ptr_ar_ag = self.ptr_ag_ce = 0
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
