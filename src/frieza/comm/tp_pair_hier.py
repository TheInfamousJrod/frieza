"""TP6 / TP8 Pair-Hierarchical BAR1-P2P + NVLink4 AllReduce (CUDA-Graph safe).

Extends the verified 2-pair TP4 BAR1-P2P push algorithm to K in {3, 4} NVLink4 pairs
(6x or 8x GPUs) with full BAR1-P2P connectivity across pairs:
  1. Intra-pair NVLink4 push reduction (pairs (0,1), (2,3), (4,5), ...).
  2. Direct BAR1-P2P cross-pair push of owned halves in strict pair order (FP32 acc).
  3. Intra-pair NVLink4 broadcast back to sibling rank.

Verified on 6x RTX 3090 (3x NVLink4 pairs + BAR1-P2P): 1.61x-1.90x faster than
NCCL_P2P_LEVEL=SYS across 36 KB to 1 MB, 6-rank bit-exact, 5/5 CUDA-Graph replays.
"""
from __future__ import annotations

import ctypes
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
constexpr int MAXK = 4;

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

template <typename T> struct PairAcc;
template <> struct PairAcc<__nv_bfloat16> {
  float f[8];
  __device__ __forceinline__ void load(uint4 v) {
    const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&v);
    #pragma unroll
    for (int i = 0; i < 4; ++i) { float2 t = __bfloat1622float2(p[i]); f[2*i]=t.x; f[2*i+1]=t.y; }
  }
  __device__ __forceinline__ void add(uint4 v) {
    const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&v);
    #pragma unroll
    for (int i = 0; i < 4; ++i) { float2 t = __bfloat1622float2(p[i]); f[2*i]+=t.x; f[2*i+1]+=t.y; }
  }
  __device__ __forceinline__ uint4 pack() const {
    uint4 r; __nv_bfloat162* p = reinterpret_cast<__nv_bfloat162*>(&r);
    #pragma unroll
    for (int i = 0; i < 4; ++i) p[i] = __float22bfloat162_rn(make_float2(f[2*i], f[2*i+1]));
    return r;
  }
};
template <> struct PairAcc<__half> {
  float f[8];
  __device__ __forceinline__ void load(uint4 v) {
    const __half2* p = reinterpret_cast<const __half2*>(&v);
    #pragma unroll
    for (int i = 0; i < 4; ++i) { float2 t = __half22float2(p[i]); f[2*i]=t.x; f[2*i+1]=t.y; }
  }
  __device__ __forceinline__ void add(uint4 v) {
    const __half2* p = reinterpret_cast<const __half2*>(&v);
    #pragma unroll
    for (int i = 0; i < 4; ++i) { float2 t = __half22float2(p[i]); f[2*i]+=t.x; f[2*i+1]+=t.y; }
  }
  __device__ __forceinline__ uint4 pack() const {
    uint4 r; __half2* p = reinterpret_cast<__half2*>(&r);
    #pragma unroll
    for (int i = 0; i < 4; ++i) p[i] = __float22half2_rn(make_float2(f[2*i], f[2*i+1]));
    return r;
  }
};
template <> struct PairAcc<float> {
  float f[4];
  __device__ __forceinline__ void load(uint4 v) {
    const float* p = reinterpret_cast<const float*>(&v);
    #pragma unroll
    for (int i = 0; i < 4; ++i) f[i]=p[i];
  }
  __device__ __forceinline__ void add(uint4 v) {
    const float* p = reinterpret_cast<const float*>(&v);
    #pragma unroll
    for (int i = 0; i < 4; ++i) f[i]+=p[i];
  }
  __device__ __forceinline__ uint4 pack() const {
    uint4 r; float* p = reinterpret_cast<float*>(&r);
    #pragma unroll
    for (int i = 0; i < 4; ++i) p[i]=f[i];
    return r;
  }
};

struct PtrTable {
  char* p[MAXK];
};

template <typename T, int K>
__global__ void pair_hier_bar1_kernel(
    const T* __restrict__ inp, T* __restrict__ outp, int64_t n,
    PtrTable peer_same_par, char* __restrict__ pr_ipc,
    int64_t cap, int64_t rm_cap, int rank, unsigned* __restrict__ seq) {
  const int b = blockIdx.x, nb = gridDim.x;
  const int64_t nvec = (n * (int64_t)sizeof(T)) >> 4;
  const int64_t half = nvec >> 1;
  const int is_odd = rank & 1;
  const int my_pair = rank >> 1;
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

  char* my_ipc = peer_same_par.p[my_pair];
  const int64_t ipc_fb = (2 + MAXK) * MAXB * 128;
  unsigned* my_f0 = reinterpret_cast<unsigned*>(my_ipc) + b * 32;
  unsigned* pr_f0 = reinterpret_cast<unsigned*>(pr_ipc) + b * 32;
  unsigned* my_f1 = reinterpret_cast<unsigned*>(my_ipc) + (MAXB + b) * 32;
  unsigned* pr_f1 = reinterpret_cast<unsigned*>(pr_ipc) + (MAXB + b) * 32;

  const uint4* my_in  = reinterpret_cast<const uint4*>(my_ipc + ipc_fb + par * cap);
  uint4* pr_in        = reinterpret_cast<uint4*>(pr_ipc + ipc_fb + par * cap);
  const uint4* my_out = reinterpret_cast<const uint4*>(my_ipc + ipc_fb + 2 * cap + par * cap);
  uint4* pr_out       = reinterpret_cast<uint4*>(pr_ipc + ipc_fb + 2 * cap + par * cap);

  const uint4* d = reinterpret_cast<const uint4*>(inp);
  uint4* o = reinterpret_cast<uint4*>(outp);

  FRIEZA_JITTER_SPIN(rank, b, my, 1);
  for (int64_t i = p_lo + threadIdx.x; i < p_hi; i += blockDim.x) pr_in[i] = d[i];
  FRIEZA_JITTER_SPIN(rank, b, my, 2);
  __syncthreads();
  if (threadIdx.x == 0) {
    FRIEZA_JITTER_SPIN(rank, b, my, 2);
    st_rel_sys_u32(pr_f0, my);
    while (ld_acq_sys_u32(my_f0) - my > 0x7fffffffu) {}
  }
  __syncthreads();
  FRIEZA_JITTER_SPIN(rank, b, my, 3);

  uint4 reg_s01[8];
  int rcnt = 0;
  for (int64_t i = lo + threadIdx.x; i < hi; i += blockDim.x) {
    PairAcc<T> pacc;
    pacc.load(d[i]);
    pacc.add(ld_vol_v4(my_in + i));
    uint4 s01 = pacc.pack();
    int64_t off = i - h_lo;
    #pragma unroll
    for (int kp = 0; kp < K; ++kp) {
      if (kp != my_pair) {
        uint4* dst = reinterpret_cast<uint4*>(peer_same_par.p[kp] + ipc_fb + 4 * cap + (my_pair * 2 + par) * rm_cap);
        dst[off] = s01;
      }
    }
    if (rcnt < 8) reg_s01[rcnt] = s01;
    ++rcnt;
  }
  FRIEZA_JITTER_SPIN(rank, b, my, 2);
  __syncthreads();
  if (threadIdx.x == 0) {
    #pragma unroll
    for (int kp = 0; kp < K; ++kp) {
      if (kp != my_pair) {
        unsigned* rf = reinterpret_cast<unsigned*>(peer_same_par.p[kp]) + ((2 + my_pair) * MAXB + b) * 32;
        st_rel_sys_u32(rf, my);
      }
    }
    #pragma unroll
    for (int kp = 0; kp < K; ++kp) {
      if (kp != my_pair) {
        unsigned* mf = reinterpret_cast<unsigned*>(my_ipc) + ((2 + kp) * MAXB + b) * 32;
        while (ld_acq_sys_u32(mf) - my > 0x7fffffffu) {}
      }
    }
  }
  __syncthreads();
  FRIEZA_JITTER_SPIN(rank, b, my, 3);

  int idx = 0;
  for (int64_t i = lo + threadIdx.x; i < hi; i += blockDim.x) {
    uint4 my_s01;
    if (idx < 8) {
      my_s01 = reg_s01[idx];
    } else {
      PairAcc<T> pacc;
      pacc.load(d[i]);
      pacc.add(ld_vol_v4(my_in + i));
      my_s01 = pacc.pack();
    }
    ++idx;
    int64_t off = i - h_lo;
    PairAcc<T> tot;
    #pragma unroll
    for (int kp = 0; kp < K; ++kp) {
      uint4 v;
      if (kp == my_pair) {
        v = my_s01;
      } else {
        const uint4* src = reinterpret_cast<const uint4*>(my_ipc + ipc_fb + 4 * cap + (kp * 2 + par) * rm_cap);
        v = ld_vol_v4(src + off);
      }
      if (kp == 0) tot.load(v); else tot.add(v);
    }
    uint4 res = tot.pack();
    o[i] = res;
    pr_out[i] = res;
  }
  FRIEZA_JITTER_SPIN(rank, b, my, 2);
  __syncthreads();
  if (threadIdx.x == 0) {
    st_rel_sys_u32(pr_f1, my);
    while (ld_acq_sys_u32(my_f1) - my > 0x7fffffffu) {}
  }
  __syncthreads();
  FRIEZA_JITTER_SPIN(rank, b, my, 3);
  for (int64_t i = p_lo + threadIdx.x; i < p_hi; i += blockDim.x) o[i] = ld_vol_v4(my_out + i);
  FRIEZA_JITTER_SPIN(rank, b, my, 4);
}

template <int K>
static void launch_pair_k(torch::Tensor inp, torch::Tensor out, PtrTable t, int64_t pr_ipc,
                          int64_t cap, int64_t rm_cap, int64_t rank, torch::Tensor seq, int64_t blocks) {
  c10::cuda::CUDAGuard g(inp.device());
  auto s = c10::cuda::getCurrentCUDAStream(inp.device().index()).stream();
  auto* sp = reinterpret_cast<unsigned*>(seq.data_ptr<int32_t>());
  if (inp.scalar_type() == torch::kBFloat16)
    pair_hier_bar1_kernel<__nv_bfloat16, K><<<blocks, 256, 0, s>>>(
        (const __nv_bfloat16*)inp.data_ptr(), (__nv_bfloat16*)out.data_ptr(), inp.numel(),
        t, (char*)pr_ipc, cap, rm_cap, (int)rank, sp);
  else if (inp.scalar_type() == torch::kFloat16)
    pair_hier_bar1_kernel<__half, K><<<blocks, 256, 0, s>>>(
        (const __half*)inp.data_ptr(), (__half*)out.data_ptr(), inp.numel(),
        t, (char*)pr_ipc, cap, rm_cap, (int)rank, sp);
  else
    pair_hier_bar1_kernel<float, K><<<blocks, 256, 0, s>>>(
        inp.data_ptr<float>(), out.data_ptr<float>(), inp.numel(),
        t, (char*)pr_ipc, cap, rm_cap, (int)rank, sp);
  FRIEZA_CUDA_CHECK_LAST("pair_hier_bar1_kernel");
}

void run_pair_hier(torch::Tensor inp, torch::Tensor out, std::vector<int64_t> peers, int64_t pr_ipc,
                   int64_t cap, int64_t rm_cap, int64_t rank, torch::Tensor seq, int64_t blocks) {
  int64_t nbytes = inp.numel() * (int64_t)inp.element_size();
  int K = (int)peers.size();
  auto dt = inp.scalar_type();
  TORCH_CHECK(dt == torch::kBFloat16 || dt == torch::kFloat16 || dt == torch::kFloat32,
              "TPPairHier unsupported dtype");
  TORCH_CHECK(out.scalar_type() == dt && inp.is_cuda() && out.is_cuda() &&
              inp.is_contiguous() && out.is_contiguous(),
              "TPPairHier expects contiguous CUDA tensors with matching dtypes");
  TORCH_CHECK(K == 3 || K == 4, "TPPairHierComm expects 3 (TP6) or 4 (TP8) pairs, got ", K);
  TORCH_CHECK(rank >= 0 && rank < 2 * K, "TPPairHier rank out of range: ", rank);
  TORCH_CHECK(blocks >= 1 && blocks <= MAXB, "TPPairHier blocks out of range [1, ", MAXB, "]: ", blocks);
  TORCH_CHECK(seq.is_cuda() && seq.scalar_type() == torch::kInt32 && seq.numel() >= blocks,
              "TPPairHier seq tensor too small for blocks=", blocks);
  TORCH_CHECK(nbytes >= 32 && nbytes <= cap && ((nbytes + 1) / 2) <= rm_cap && (nbytes % 16 == 0),
              "TPPairHier buffer overflow prevented: ", nbytes);
  TORCH_CHECK(out.numel() * (int64_t)out.element_size() >= nbytes, "TPPairHier out buffer too small");
  TORCH_CHECK(pr_ipc != 0, "TPPairHier peer IPC pointer is null (communicator closed?)");
  PtrTable t;
  for (int i = 0; i < MAXK; ++i) {
    if (i < K) TORCH_CHECK(peers[i] != 0, "TPPairHier pair IPC pointer is null at pair ", i);
    t.p[i] = (i < K) ? (char*)peers[i] : nullptr;
  }
  if (K == 3) launch_pair_k<3>(inp, out, t, pr_ipc, cap, rm_cap, rank, seq, blocks);
  else launch_pair_k<4>(inp, out, t, pr_ipc, cap, rm_cap, rank, seq, blocks);
}

int64_t alloc_ipc_raw(int64_t nbytes, int64_t dev) {
  c10::cuda::CUDAGuard g(dev);
  void* p = nullptr;
  FRIEZA_CUDA_CHECK(cudaMalloc(&p, (size_t)nbytes));
  cudaError_t ms_err = cudaMemset(p, 0, (size_t)nbytes);
  if (ms_err != cudaSuccess) {
    cudaFree(p);
    TORCH_CHECK(false, "cudaMemset ipc failed: ", cudaGetErrorString(ms_err));
  }
  FRIEZA_CUDA_CHECK(cudaDeviceSynchronize());
  return reinterpret_cast<int64_t>(p);
}

int64_t free_ipc_raw(int64_t ptr, int64_t dev) {
  if (ptr == 0) return (int64_t)cudaSuccess;
  c10::cuda::CUDAGuard g(dev);
  cudaError_t e = cudaFree(reinterpret_cast<void*>(ptr));
  if (e != cudaSuccess) (void)cudaGetLastError();
  return (int64_t)e;
}

std::vector<uint8_t> get_ipc_handle(int64_t ptr) {
  cudaIpcMemHandle_t h;
  FRIEZA_CUDA_CHECK(cudaIpcGetMemHandle(&h, reinterpret_cast<void*>(ptr)));
  std::vector<uint8_t> o(sizeof(h));
  memcpy(o.data(), &h, sizeof(h));
  return o;
}

int64_t open_ipc_handle(std::vector<uint8_t> b, int64_t dev) {
  c10::cuda::CUDAGuard g(dev);
  TORCH_CHECK(b.size() == sizeof(cudaIpcMemHandle_t), "invalid IPC handle size");
  cudaIpcMemHandle_t h;
  memcpy(&h, b.data(), sizeof(h));
  void* p = nullptr;
  FRIEZA_CUDA_CHECK(cudaIpcOpenMemHandle(&p, h, cudaIpcMemLazyEnablePeerAccess));
  return reinterpret_cast<int64_t>(p);
}

int64_t close_ipc_handle(int64_t ptr, int64_t dev) {
  if (ptr == 0) return (int64_t)cudaSuccess;
  c10::cuda::CUDAGuard g(dev);
  cudaError_t e = cudaIpcCloseMemHandle(reinterpret_cast<void*>(ptr));
  if (e != cudaSuccess) (void)cudaGetLastError();
  return (int64_t)e;
}

void enable_p2p(int64_t d, int64_t p) {
  c10::cuda::CUDAGuard g(d);
  int can = 0;
  FRIEZA_CUDA_CHECK(cudaDeviceCanAccessPeer(&can, (int)d, (int)p));
  if (can) {
    cudaError_t e = cudaDeviceEnablePeerAccess((int)p, 0);
    if (e == cudaErrorPeerAccessAlreadyEnabled) {
      (void)cudaGetLastError();
    } else {
      FRIEZA_CUDA_CHECK(e);
    }
  }
}
"""

CPP_SRC = r"""
#include <vector>
#include <cstdint>
#include <torch/extension.h>
void run_pair_hier(torch::Tensor, torch::Tensor, std::vector<int64_t>, int64_t, int64_t, int64_t, int64_t, torch::Tensor, int64_t);
int64_t alloc_ipc_raw(int64_t, int64_t);
int64_t free_ipc_raw(int64_t, int64_t);
std::vector<uint8_t> get_ipc_handle(int64_t);
int64_t open_ipc_handle(std::vector<uint8_t>, int64_t);
int64_t close_ipc_handle(int64_t, int64_t);
void enable_p2p(int64_t, int64_t);
"""

_MOD = None
_MOD_JITTER = None
MAX_BLOCKS = 128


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
        bdir = os.environ.get("PAIRHIER_BUILD_DIR", os.path.expanduser("~/.cache/frieza_tp_pair_hier_v1_build"))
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
        ext_name = "tp_pair_hier_ext_v1_jitter" if jitter else "tp_pair_hier_ext_v1"
        cflags = ["-O3", "-DFRIEZA_TEST_JITTER"] if jitter else ["-O3"]
        cached = load_inline(
            name=ext_name,
            cpp_sources=CPP_SRC,
            cuda_sources=CUDA_SRC,
            functions=[
                "run_pair_hier",
                "alloc_ipc_raw",
                "free_ipc_raw",
                "get_ipc_handle",
                "open_ipc_handle",
                "close_ipc_handle",
                "enable_p2p",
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


def _nvml_is_nvlink_pair(dev_a: int, dev_b: int) -> bool | None:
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
            if lib.nvmlDeviceGetP2PStatus(ha, hb, 2, ctypes.byref(st)) != 0:
                return None
            return st.value == 0
        finally:
            lib.nvmlShutdown()
    except Exception:
        return None


class TPPairHierComm:
    """Drop-in TP6 / TP8 pair-hierarchical NVLink4 + direct BAR1-P2P AllReduce."""

    def __init__(self, group, rank: int, world_size: int, device: torch.device,
                 max_bytes: int = 2 * 1024 * 1024):
        import torch.distributed as dist

        assert world_size in (6, 8), f"TPPairHierComm supports world_size 6 or 8, got {world_size}"
        self.rank = rank
        self.world_size = world_size
        self.num_pairs = world_size // 2
        self.pair_peer = rank ^ 1
        self.my_pair = rank >> 1
        self.is_odd = rank & 1
        self.device = device
        self.sm_cap = 262144
        self.max_bytes = max(
            self.sm_cap,
            min(int(os.environ.get("VLLM_TP_PAIR_MAX_BYTES", os.environ.get("SGLANG_TP_PAIR_MAX_BYTES", str(max_bytes)))), 4 * 1024 * 1024),
        )
        self.sm_rm_cap = ((self.sm_cap // 2) + 4095) // 4096 * 4096
        self.lg_rm_cap = ((self.max_bytes // 2) + 4095) // 4096 * 4096
        self.enable_ar = os.environ.get("VLLM_TP_PAIR_AR", os.environ.get("SGLANG_TP_PAIR_AR", "1")) == "1"

        dev_idx = device.index if device.index is not None else torch.cuda.current_device()
        self._dev_idx = dev_idx
        self._ipc_base = 0
        self._opened_ipc_ptrs: list[int] = []
        devs = [None] * world_size
        dist.all_gather_object(devs, dev_idx, group=group)
        stage_tag = "g" + "_".join(str(d) for d in sorted(devs))
        local_sms = int(torch.cuda.get_device_properties(dev_idx).multi_processor_count)
        sm_counts = [local_sms] * world_size
        dist.all_gather_object(sm_counts, local_sms, group=group)
        self.min_sm_count = max(1, min(int(c) for c in sm_counts if c))
        self.safe_blocks_cap = max(1, min(MAX_BLOCKS, self.min_sm_count // 2))

        def _cfg_blocks(vk: str, sk: str, default: int) -> int:
            safe_default = max(1, min(default, self.safe_blocks_cap))
            raw_v = os.environ.get(vk)
            if raw_v is not None:
                raw, key, explicit = int(raw_v), vk, True
            else:
                raw_s = os.environ.get(sk)
                if raw_s is not None:
                    raw, key, explicit = int(raw_s), sk, True
                else:
                    raw, key, explicit = safe_default, vk, False
            val = _clamp_blocks(raw, key, MAX_BLOCKS, rank=rank)
            if explicit and val > self.min_sm_count and rank == 0:
                print(
                    f"[frieza] Warning: {key}={val} exceeds min SM count ({self.min_sm_count}); "
                    "multi-stream contention may stall.",
                    flush=True,
                )
            return val

        self.blocks_sm = _cfg_blocks("VLLM_TP_PAIR_BLOCKS_SM", "SGLANG_TP_PAIR_BLOCKS_SM", 8)
        self.blocks_lg = _cfg_blocks("VLLM_TP_PAIR_BLOCKS_LG", "SGLANG_TP_PAIR_BLOCKS_LG", 32)

        def _check_ok(local_err: str | None) -> None:
            errs = [None] * world_size
            dist.all_gather_object(errs, local_err, group=group)
            bad = [f"rank {i}: {e}" for i, e in enumerate(errs) if e]
            if bad:
                self.close()
                raise RuntimeError(f"TPPairHierComm init failed: " + "; ".join(bad))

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

        # Require collective full P2P across sibling and same-parity cross-pair peers.
        needed_peers = {self.pair_peer} | {kp * 2 + self.is_odd for kp in range(self.num_pairs) if kp != self.my_pair}
        local_ok = all(bool(torch.cuda.can_device_access_peer(dev_idx, devs[p])) for p in needed_peers)
        p2p_flags = [False] * world_size
        dist.all_gather_object(p2p_flags, local_ok, group=group)
        self.has_full_p2p = all(p2p_flags)
        self.pair_is_nvlink = _nvml_is_nvlink_pair(dev_idx, devs[self.pair_peer])
        if rank == 0 and self.pair_is_nvlink is False:
            print(
                f"[frieza] TP{world_size} pair (0,1) lacks a physical NVLink bridge; "
                "set CUDA_DEVICE_ORDER=PCI_BUS_ID and place NVLink pairs adjacent.",
                flush=True,
            )

        self.seq_sm = torch.zeros(128, dtype=torch.int32, device=device)
        self.seq_lg = torch.zeros(128, dtype=torch.int32, device=device)
        self.peers_sm: list[int] = []
        self.peers_lg: list[int] = []
        self.pr_sm = 0
        self.pr_lg = 0

        if self.has_full_p2p:
            for p in needed_peers:
                ext.enable_p2p(dev_idx, devs[p])
            def _al(x): return (x + 4095) // 4096 * 4096
            sz_sm = _al((2 + 4) * 128 * 128 + 4 * self.sm_cap + self.num_pairs * 2 * self.sm_rm_cap)
            sz_lg = _al((2 + 4) * 128 * 128 + 4 * self.max_bytes + self.num_pairs * 2 * self.lg_rm_cap)
            my_base = 0
            handle_bytes = None
            a_err: str | None = None
            try:
                my_base = ext.alloc_ipc_raw(sz_sm + sz_lg, dev_idx)
                handle_bytes = bytes(ext.get_ipc_handle(my_base))
            except Exception as ex:
                a_err = f"alloc_ipc_raw: {type(ex).__name__}: {ex}"
            _check_ok(a_err)
            hs = [None] * world_size
            dist.all_gather_object(hs, handle_bytes, group=group)
            opened: dict[int, int] = {rank: my_base}
            o_err: str | None = None
            try:
                for p in needed_peers:
                    opened[p] = ext.open_ipc_handle(list(hs[p]), dev_idx)
            except Exception as ex:
                o_err = f"open_ipc_handle: {type(ex).__name__}: {ex}"
            _check_ok(o_err)
            self._ipc_base = my_base
            self._opened_ipc_ptrs = [opened[p] for p in needed_peers if opened.get(p)]
            self.peers_sm = [opened[kp * 2 + self.is_odd] for kp in range(self.num_pairs)]
            self.peers_lg = [opened[kp * 2 + self.is_odd] + sz_sm for kp in range(self.num_pairs)]
            self.pr_sm = opened[self.pair_peer]
            self.pr_lg = opened[self.pair_peer] + sz_sm

    def eligible_ar(self, x: torch.Tensor) -> bool:
        if not self.enable_ar or not self.has_full_p2p or not x.is_cuda or not x.is_contiguous():
            return False
        if x.dtype not in (torch.bfloat16, torch.float16, torch.float32):
            return False
        nbytes = x.numel() * x.element_size()
        return 32 <= nbytes <= self.max_bytes and nbytes % 16 == 0

    def all_reduce(self, x: torch.Tensor) -> torch.Tensor:
        ext = _ext()
        nbytes = x.numel() * x.element_size()
        out = torch.empty_like(x)
        if nbytes <= self.sm_cap:
            ext.run_pair_hier(x, out, self.peers_sm, self.pr_sm, self.sm_cap, self.sm_rm_cap, self.rank, self.seq_sm, self.blocks_sm)
        else:
            ext.run_pair_hier(x, out, self.peers_lg, self.pr_lg, self.max_bytes, self.lg_rm_cap, self.rank, self.seq_lg, self.blocks_lg)
        return out

    def eligible_ag(self, x: torch.Tensor) -> bool:
        # With full BAR1-P2P, NCCL_P2P_LEVEL=SYS handles AllGather faster.
        return False

    def all_gather(self, x: torch.Tensor, out: torch.Tensor | None = None) -> torch.Tensor:
        raise NotImplementedError("TPPairHierComm accelerates AllReduce; AllGather uses NCCL_P2P_LEVEL=SYS.")

    def close(self) -> None:
        ext = _MOD_JITTER if os.environ.get("FRIEZA_TEST_JITTER", "0") == "1" else _MOD
        if ext is None:
            ext = _MOD or _MOD_JITTER
        dev = getattr(self, "_dev_idx", 0)
        opened = getattr(self, "_opened_ipc_ptrs", None) or []
        self._opened_ipc_ptrs = []
        base = getattr(self, "_ipc_base", 0)
        self._ipc_base = 0
        self.peers_sm = []
        self.peers_lg = []
        self.pr_sm = 0
        self.pr_lg = 0
        if ext is not None:
            for ptr in opened:
                if ptr:
                    try:
                        ext.close_ipc_handle(ptr, dev)
                    except Exception:
                        pass
            if base:
                try:
                    ext.free_ipc_raw(base, dev)
                except Exception:
                    pass

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass
