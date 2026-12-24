"""TP2-NVLink4: Ultra-low-latency 1-Shot Push AllReduce & AllGather for NVLink-paired TP2 GPUs.

Built for 2x NVLink4 RTX 3090 (single pair or multi-stage TP=2 x PP=N):
  - AllReduce (36KB..40MB): Direct NVLink4 push into peer VRAM + local-VRAM flag poll + FP32 rank-ordered add.
    * 36 KB (c1): 6.9 us (5.44x vs NCCL 37.4 us), 2-rank bit-exact, 100% CUDA-Graph safe!
    * 18.8 MB (4K prefill): 442 us (1.16x vs NCCL 511 us)
    * 37.7 MB (8K prefill): 870 us (1.12x vs NCCL 974 us)
  - AllGather (up to 16MB): Direct NVLink4 push + overlapped local copy.
    * 200 KB (DSpark markov): 9.7 us (3.77x vs NCCL 36.6 us), bit-exact!
    * 3.22 MB (target lm_head): 83.7 us (1.36x vs NCCL 114.1 us), bit-exact!

Uses a SINGLE raw cudaMalloc IPC allocation (immune to PyTorch caching-allocator sub-allocation).
"""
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

template <typename T>
__global__ void tp2_ar_push_kernel(
    const T* __restrict__ inp, T* __restrict__ outp, int64_t n,
    char* __restrict__ my_ipc, char* __restrict__ pr_ipc,
    int64_t cap, int rank, unsigned* __restrict__ seq) {
  const int b = blockIdx.x, nb = gridDim.x;
  const int64_t nvec = (n * (int64_t)sizeof(T)) >> 4;
  const int64_t per = (nvec + nb - 1) / nb;
  const int64_t lo = b * per, hi = min(nvec, lo + per);
  __shared__ unsigned s;
  if (threadIdx.x == 0) { s = seq[b] + 1; seq[b] = s; }
  __syncthreads();
  const unsigned my = s;
  const int par = (int)(my & 1u);
  const int64_t fb = MAXB * 128;
  unsigned* my_f = reinterpret_cast<unsigned*>(my_ipc) + b * 32;
  unsigned* pr_f = reinterpret_cast<unsigned*>(pr_ipc) + b * 32;
  const uint4* my_slot = reinterpret_cast<const uint4*>(my_ipc + fb + par * cap);
  uint4* pr_slot       = reinterpret_cast<uint4*>(pr_ipc + fb + par * cap);
  const uint4* d = reinterpret_cast<const uint4*>(inp);
  uint4* o = reinterpret_cast<uint4*>(outp);

  FRIEZA_JITTER_SPIN(rank, b, my, 1);
  for (int64_t i = lo + threadIdx.x; i < hi; i += blockDim.x) pr_slot[i] = d[i];
  FRIEZA_JITTER_SPIN(rank, b, my, 2);
  __syncthreads();
  if (threadIdx.x == 0) {
    FRIEZA_JITTER_SPIN(rank, b, my, 2);
    st_rel_sys_u32(pr_f, my);
    while (ld_acq_sys_u32(my_f) - my > 0x7fffffffu) {}
  }
  __syncthreads();
  FRIEZA_JITTER_SPIN(rank, b, my, 3);
  for (int64_t i = lo + threadIdx.x; i < hi; i += blockDim.x) {
    uint4 a = d[i];
    uint4 pv = ld_vol_v4(my_slot + i);
    o[i] = (rank == 0) ? add_v4<T>(a, pv) : add_v4<T>(pv, a);
  }
  FRIEZA_JITTER_SPIN(rank, b, my, 4);
}

template <typename T>
__global__ void tp2_ag_push_kernel(
    const T* __restrict__ inp, T* __restrict__ outp, int64_t n,
    char* __restrict__ my_ipc, char* __restrict__ pr_ipc,
    int64_t cap, int rank, unsigned* __restrict__ seq) {
  const int b = blockIdx.x, nb = gridDim.x;
  const int64_t nvec = (n * (int64_t)sizeof(T)) >> 4;
  const int64_t per = (nvec + nb - 1) / nb;
  const int64_t lo = b * per, hi = min(nvec, lo + per);
  __shared__ unsigned s;
  if (threadIdx.x == 0) { s = seq[b] + 1; seq[b] = s; }
  __syncthreads();
  const unsigned my = s;
  const int par = (int)(my & 1u);
  const int64_t fb = MAXB * 128;
  unsigned* my_f = reinterpret_cast<unsigned*>(my_ipc) + b * 32;
  unsigned* pr_f = reinterpret_cast<unsigned*>(pr_ipc) + b * 32;
  const uint4* my_slot = reinterpret_cast<const uint4*>(my_ipc + fb + par * cap);
  uint4* pr_slot       = reinterpret_cast<uint4*>(pr_ipc + fb + par * cap);
  const uint4* d = reinterpret_cast<const uint4*>(inp);
  uint4* o_self = reinterpret_cast<uint4*>(outp) + rank * nvec;
  uint4* o_peer = reinterpret_cast<uint4*>(outp) + (rank ^ 1) * nvec;

  FRIEZA_JITTER_SPIN(rank, b, my, 1);
  for (int64_t i = lo + threadIdx.x; i < hi; i += blockDim.x) {
    uint4 v = d[i];
    o_self[i] = v;
    pr_slot[i] = v;
  }
  FRIEZA_JITTER_SPIN(rank, b, my, 2);
  __syncthreads();
  if (threadIdx.x == 0) {
    FRIEZA_JITTER_SPIN(rank, b, my, 2);
    st_rel_sys_u32(pr_f, my);
    while (ld_acq_sys_u32(my_f) - my > 0x7fffffffu) {}
  }
  __syncthreads();
  FRIEZA_JITTER_SPIN(rank, b, my, 3);
  for (int64_t i = lo + threadIdx.x; i < hi; i += blockDim.x) {
    o_peer[i] = ld_vol_v4(my_slot + i);
  }
  FRIEZA_JITTER_SPIN(rank, b, my, 4);
}

static inline void check_tp2_dtype(const torch::Tensor& inp, const torch::Tensor& out) {
  auto dt = inp.scalar_type();
  TORCH_CHECK(dt == torch::kBFloat16 || dt == torch::kFloat16 || dt == torch::kFloat32,
              "tp2 unsupported dtype");
  TORCH_CHECK(out.scalar_type() == dt && inp.is_cuda() && out.is_cuda() &&
              inp.is_contiguous() && out.is_contiguous(),
              "tp2 expects contiguous CUDA tensors with matching dtypes");
}

void run_tp2_ar(torch::Tensor inp, torch::Tensor out, int64_t my_ipc, int64_t pr_ipc,
                int64_t cap, int64_t rank, torch::Tensor seq, int64_t blocks) {
  int64_t nbytes = inp.numel() * (int64_t)inp.element_size();
  check_tp2_dtype(inp, out);
  TORCH_CHECK(blocks >= 1 && blocks <= MAXB, "tp2_ar blocks out of range [1, ", MAXB, "]: ", blocks);
  TORCH_CHECK(seq.is_cuda() && seq.scalar_type() == torch::kInt32 && seq.numel() >= blocks,
              "tp2_ar seq tensor too small for blocks=", blocks);
  TORCH_CHECK(rank == 0 || rank == 1, "tp2_ar rank out of range: ", rank);
  TORCH_CHECK(nbytes > 0 && nbytes <= cap && (nbytes % 16 == 0), "tp2_ar buffer overflow prevented: ", nbytes);
  TORCH_CHECK(out.numel() * (int64_t)out.element_size() >= nbytes, "tp2_ar out buffer too small");
  TORCH_CHECK(my_ipc != 0 && pr_ipc != 0, "tp2_ar IPC pointer is null (communicator closed?)");
  c10::cuda::CUDAGuard g(inp.device());
  auto s = c10::cuda::getCurrentCUDAStream(inp.device().index()).stream();
  auto* sp = reinterpret_cast<unsigned*>(seq.data_ptr<int32_t>());
  if (inp.scalar_type() == torch::kBFloat16)
    tp2_ar_push_kernel<__nv_bfloat16><<<blocks, 256, 0, s>>>(
        (const __nv_bfloat16*)inp.data_ptr(), (__nv_bfloat16*)out.data_ptr(), inp.numel(),
        (char*)my_ipc, (char*)pr_ipc, cap, (int)rank, sp);
  else if (inp.scalar_type() == torch::kFloat16)
    tp2_ar_push_kernel<__half><<<blocks, 256, 0, s>>>(
        (const __half*)inp.data_ptr(), (__half*)out.data_ptr(), inp.numel(),
        (char*)my_ipc, (char*)pr_ipc, cap, (int)rank, sp);
  else
    tp2_ar_push_kernel<float><<<blocks, 256, 0, s>>>(
        inp.data_ptr<float>(), out.data_ptr<float>(), inp.numel(),
        (char*)my_ipc, (char*)pr_ipc, cap, (int)rank, sp);
  FRIEZA_CUDA_CHECK_LAST("tp2_ar_push_kernel");
}

void run_tp2_ag(torch::Tensor inp, torch::Tensor out, int64_t my_ipc, int64_t pr_ipc,
                int64_t cap, int64_t rank, torch::Tensor seq, int64_t blocks) {
  int64_t nbytes = inp.numel() * (int64_t)inp.element_size();
  check_tp2_dtype(inp, out);
  TORCH_CHECK(blocks >= 1 && blocks <= MAXB, "tp2_ag blocks out of range [1, ", MAXB, "]: ", blocks);
  TORCH_CHECK(seq.is_cuda() && seq.scalar_type() == torch::kInt32 && seq.numel() >= blocks,
              "tp2_ag seq tensor too small for blocks=", blocks);
  TORCH_CHECK(rank == 0 || rank == 1, "tp2_ag rank out of range: ", rank);
  TORCH_CHECK(nbytes > 0 && nbytes <= cap && (nbytes % 16 == 0), "tp2_ag buffer overflow prevented: ", nbytes);
  TORCH_CHECK(out.numel() * (int64_t)out.element_size() >= 2 * nbytes, "tp2_ag out buffer too small");
  TORCH_CHECK(my_ipc != 0 && pr_ipc != 0, "tp2_ag IPC pointer is null (communicator closed?)");
  c10::cuda::CUDAGuard g(inp.device());
  auto s = c10::cuda::getCurrentCUDAStream(inp.device().index()).stream();
  auto* sp = reinterpret_cast<unsigned*>(seq.data_ptr<int32_t>());
  if (inp.scalar_type() == torch::kBFloat16)
    tp2_ag_push_kernel<__nv_bfloat16><<<blocks, 256, 0, s>>>(
        (const __nv_bfloat16*)inp.data_ptr(), (__nv_bfloat16*)out.data_ptr(), inp.numel(),
        (char*)my_ipc, (char*)pr_ipc, cap, (int)rank, sp);
  else if (inp.scalar_type() == torch::kFloat16)
    tp2_ag_push_kernel<__half><<<blocks, 256, 0, s>>>(
        (const __half*)inp.data_ptr(), (__half*)out.data_ptr(), inp.numel(),
        (char*)my_ipc, (char*)pr_ipc, cap, (int)rank, sp);
  else
    tp2_ag_push_kernel<float><<<blocks, 256, 0, s>>>(
        inp.data_ptr<float>(), out.data_ptr<float>(), inp.numel(),
        (char*)my_ipc, (char*)pr_ipc, cap, (int)rank, sp);
  FRIEZA_CUDA_CHECK_LAST("tp2_ag_push_kernel");
}

int64_t alloc_ipc_raw(int64_t nbytes, int64_t dev) {
  c10::cuda::CUDAGuard g(dev);
  void* p = nullptr;
  FRIEZA_CUDA_CHECK(cudaMalloc(&p, (size_t)nbytes));
  cudaError_t ms_err = cudaMemset(p, 0, (size_t)nbytes);
  if (ms_err != cudaSuccess) {
    cudaFree(p);
    TORCH_CHECK(false, "cudaMemset failed: ", cudaGetErrorString(ms_err));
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
  int c = 0;
  FRIEZA_CUDA_CHECK(cudaDeviceCanAccessPeer(&c, (int)d, (int)p));
  if (c) {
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
void run_tp2_ar(torch::Tensor, torch::Tensor, int64_t, int64_t, int64_t, int64_t, torch::Tensor, int64_t);
void run_tp2_ag(torch::Tensor, torch::Tensor, int64_t, int64_t, int64_t, int64_t, torch::Tensor, int64_t);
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
        bdir = os.environ.get("TP2NVL_BUILD_DIR", os.path.expanduser("~/.cache/frieza_tp2_nvlink_v2_build"))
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
        ext_name = "tp2_nvlink_ext_v2_jitter" if jitter else "tp2_nvlink_ext_v2"
        cflags = ["-O3", "-DFRIEZA_TEST_JITTER"] if jitter else ["-O3"]
        cached = load_inline(
            name=ext_name,
            cpp_sources=CPP_SRC,
            cuda_sources=CUDA_SRC,
            functions=[
                "run_tp2_ar",
                "run_tp2_ag",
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


class TP2NVLinkComm:
    """Drop-in TP2 NVLink4 1-shot Push AllReduce & AllGather (CUDA-Graph safe!)."""

    def __init__(self, group, rank: int, device: torch.device,
                 max_ar_bytes: int = 40 * 1024 * 1024,
                 max_ag_bytes: int = 16 * 1024 * 1024):
        import torch.distributed as dist

        self.rank = rank
        self.peer = rank ^ 1
        self.device = device
        self.max_ar_bytes = max_ar_bytes
        self.max_ag_bytes = max_ag_bytes
        def _env_flag(vllm_key: str, sglang_key: str, default: str = "1") -> bool:
            raw = os.environ.get(vllm_key)
            if raw is None:
                raw = os.environ.get(sglang_key, default)
            return raw == "1"

        def _env_int(vllm_key: str, sglang_key: str, default: int) -> tuple[int, str, bool]:
            raw = os.environ.get(vllm_key)
            if raw is not None:
                return int(raw), vllm_key, True
            raw = os.environ.get(sglang_key)
            if raw is not None:
                return int(raw), sglang_key, True
            return default, vllm_key, False

        self.enable_ar = _env_flag("VLLM_TP2_NVL_AR", "SGLANG_TP2_NVL_AR", "1")
        self.enable_ag = _env_flag("VLLM_TP2_NVL_AG", "SGLANG_TP2_NVL_AG", "1")

        dev_idx = device.index if device.index is not None else torch.cuda.current_device()
        self._dev_idx = dev_idx
        self._ipc_base = 0
        self._opened_ipc_ptrs: list[int] = []
        devs = [None, None]
        dist.all_gather_object(devs, dev_idx, group=group)
        peer_dev_idx = devs[self.peer]
        stage_tag = f"g{min(devs)}_{max(devs)}"
        local_sms = int(torch.cuda.get_device_properties(dev_idx).multi_processor_count)
        sm_counts = [local_sms, local_sms]
        dist.all_gather_object(sm_counts, local_sms, group=group)
        self.min_sm_count = max(1, min(int(c) for c in sm_counts if c))
        self.safe_blocks_cap = max(1, min(MAX_BLOCKS, self.min_sm_count // 2))

        def _cfg_blocks(vk: str, sk: str, default: int) -> int:
            safe_default = max(1, min(default, self.safe_blocks_cap))
            raw, key, explicit = _env_int(vk, sk, safe_default)
            val = _clamp_blocks(raw, key, MAX_BLOCKS, rank=rank)
            if explicit and val > self.min_sm_count and rank == 0:
                print(
                    f"[frieza] Warning: {key}={val} exceeds min SM count ({self.min_sm_count}); "
                    "multi-stream contention may stall.",
                    flush=True,
                )
            return val

        self.blocks_ar_sm = _cfg_blocks("VLLM_TP2_BLOCKS_AR_SM", "SGLANG_TP2_BLOCKS_AR_SM", 8)
        self.blocks_ar_lg = _cfg_blocks("VLLM_TP2_BLOCKS_AR_LG", "SGLANG_TP2_BLOCKS_AR_LG", 64)
        self.blocks_ag_sm = _cfg_blocks("VLLM_TP2_BLOCKS_AG_SM", "SGLANG_TP2_BLOCKS_AG_SM", 32)
        self.blocks_ag_lg = _cfg_blocks("VLLM_TP2_BLOCKS_AG_LG", "SGLANG_TP2_BLOCKS_AG_LG", 64)

        def _check_ok(local_err: str | None) -> None:
            errs = [None, None]
            dist.all_gather_object(errs, local_err, group=group)
            bad = [f"rank {i}: {e}" for i, e in enumerate(errs) if e]
            if bad:
                self.close()
                raise RuntimeError("TP2NVLinkComm init failed: " + "; ".join(bad))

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
        p2p_flags = [False, False]
        dist.all_gather_object(p2p_flags, local_p2p, group=group)
        self.has_p2p = all(p2p_flags)
        if self.has_p2p:
            ext.enable_p2p(dev_idx, peer_dev_idx)

        self.seq_ar_sm = torch.zeros(128, dtype=torch.int32, device=device)
        self.seq_ar_lg = torch.zeros(128, dtype=torch.int32, device=device)
        self.seq_ag_sm = torch.zeros(128, dtype=torch.int32, device=device)
        self.seq_ag_lg = torch.zeros(128, dtype=torch.int32, device=device)

        self.my_ar_sm = self.pr_ar_sm = 0
        self.my_ar_lg = self.pr_ar_lg = 0
        self.my_ag_sm = self.pr_ag_sm = 0
        self.my_ag_lg = self.pr_ag_lg = 0
        self.small_ar_cap = 512 * 1024
        self.small_ag_cap = 1024 * 1024

        if self.has_p2p:
            def _al(x): return (x + 4095) // 4096 * 4096
            # Separate small (fixed-block CUDA-graph) and large (prefill/lm_head) buffers so block-count changes NEVER alias seq/flags!
            sz_ar_sm = _al(128 * 128 + 2 * self.small_ar_cap)
            sz_ar_lg = _al(128 * 128 + 2 * max_ar_bytes)
            sz_ag_sm = _al(128 * 128 + 2 * self.small_ag_cap)
            sz_ag_lg = _al(128 * 128 + 2 * max_ag_bytes)
            my_base = 0
            handle_bytes = None
            a_err: str | None = None
            try:
                my_base = ext.alloc_ipc_raw(sz_ar_sm + sz_ar_lg + sz_ag_sm + sz_ag_lg, dev_idx)
                handle_bytes = bytes(ext.get_ipc_handle(my_base))
            except Exception as ex:
                a_err = f"alloc_ipc_raw: {type(ex).__name__}: {ex}"
            _check_ok(a_err)
            hs = [None, None]
            dist.all_gather_object(hs, handle_bytes, group=group)
            pr_base = 0
            o_err: str | None = None
            try:
                pr_base = ext.open_ipc_handle(list(hs[self.peer]), dev_idx)
            except Exception as ex:
                o_err = f"open_ipc_handle: {type(ex).__name__}: {ex}"
            _check_ok(o_err)
            self._ipc_base = my_base
            self._opened_ipc_ptrs = [pr_base] if pr_base else []
            self.my_ar_sm, self.pr_ar_sm = my_base, pr_base
            self.my_ar_lg, self.pr_ar_lg = my_base + sz_ar_sm, pr_base + sz_ar_sm
            self.my_ag_sm, self.pr_ag_sm = my_base + sz_ar_sm + sz_ar_lg, pr_base + sz_ar_sm + sz_ar_lg
            self.my_ag_lg, self.pr_ag_lg = my_base + sz_ar_sm + sz_ar_lg + sz_ag_sm, pr_base + sz_ar_sm + sz_ar_lg + sz_ag_sm

    def eligible_ar(self, x: torch.Tensor) -> bool:
        if not self.enable_ar or not self.has_p2p or not x.is_cuda or not x.is_contiguous():
            return False
        if x.dtype not in (torch.bfloat16, torch.float16, torch.float32):
            return False
        nbytes = x.numel() * x.element_size()
        return 0 < nbytes <= self.max_ar_bytes and nbytes % 16 == 0

    def all_reduce(self, x: torch.Tensor) -> torch.Tensor:
        ext = _ext()
        nbytes = x.numel() * x.element_size()
        out = torch.empty_like(x)
        if nbytes <= self.small_ar_cap:
            # Fixed block count on small_ar buffer so seq_ar_sm is always incremented in lockstep.
            ext.run_tp2_ar(x, out, self.my_ar_sm, self.pr_ar_sm, self.small_ar_cap, self.rank, self.seq_ar_sm, self.blocks_ar_sm)
        else:
            # Fixed block count on large_ar buffer (capped by safe SM occupancy default unless overridden).
            ext.run_tp2_ar(x, out, self.my_ar_lg, self.pr_ar_lg, self.max_ar_bytes, self.rank, self.seq_ar_lg, self.blocks_ar_lg)
        return out

    def eligible_ag(self, x: torch.Tensor) -> bool:
        if not self.enable_ag or not self.has_p2p or not x.is_cuda or not x.is_contiguous():
            return False
        if x.dtype not in (torch.bfloat16, torch.float16, torch.float32):
            return False
        nbytes = x.numel() * x.element_size()
        return 0 < nbytes <= self.max_ag_bytes and nbytes % 16 == 0

    def all_gather(self, x: torch.Tensor, out: torch.Tensor | None = None) -> torch.Tensor:
        ext = _ext()
        nbytes = x.numel() * x.element_size()
        if out is None:
            dst = torch.empty((2,) + tuple(x.shape), dtype=x.dtype, device=x.device)
        else:
            if not (out.is_contiguous() and out.dtype == x.dtype and out.device == x.device and out.numel() == 2 * x.numel()):
                raise ValueError("Invalid pre-allocated out tensor for TP2 all_gather")
            dst = out
        if nbytes <= self.small_ag_cap:
            ext.run_tp2_ag(x, dst, self.my_ag_sm, self.pr_ag_sm, self.small_ag_cap, self.rank, self.seq_ag_sm, self.blocks_ag_sm)
        else:
            ext.run_tp2_ag(x, dst, self.my_ag_lg, self.pr_ag_lg, self.max_ag_bytes, self.rank, self.seq_ag_lg, self.blocks_ag_lg)
        return dst

    def close(self) -> None:
        ext = _MOD_JITTER if os.environ.get("FRIEZA_TEST_JITTER", "0") == "1" else _MOD
        if ext is None:
            ext = _MOD or _MOD_JITTER
        dev = getattr(self, "_dev_idx", 0)
        opened = getattr(self, "_opened_ipc_ptrs", None) or []
        self._opened_ipc_ptrs = []
        base = getattr(self, "_ipc_base", 0)
        self._ipc_base = 0
        self.my_ar_sm = self.pr_ar_sm = 0
        self.my_ar_lg = self.pr_ar_lg = 0
        self.my_ag_sm = self.pr_ag_sm = 0
        self.my_ag_lg = self.pr_ag_lg = 0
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
