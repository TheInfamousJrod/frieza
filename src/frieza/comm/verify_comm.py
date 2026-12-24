#!/usr/bin/env python3
"""Standalone correctness, jitter, CUDA-Graph replay, edge-case, and latency verifier for Frieza comms.

Usage:
  # 4-GPU 2xNVLink-pair node (pairs (0,1) and (2,3) in PCI_BUS_ID order):
  CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0,1,2,3 python3 verify_comm.py --mode tp4
  CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0,1,2,3 python3 verify_comm.py --mode tp4 --jitter --graph-replays 1000
  CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0,1,2,3 python3 verify_comm.py --mode tp4 --tp4-shm --jitter --graph-replays 1000

  # 2-GPU NVLink pair:
  CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0,1 python3 verify_comm.py --mode tp2 --jitter --graph-replays 1000

  # 6-GPU / 8-GPU NVLink-pair nodes with BAR1-P2P:
  CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0,1,2,3,4,5 python3 verify_comm.py --mode tp6 --jitter
  CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 python3 verify_comm.py --mode tp8 --jitter

  # Non-NVLink PCIe workstations:
  CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0,1 python3 verify_comm.py --mode tp2-pcie --jitter
  CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0,1,2,3 python3 verify_comm.py --mode tp4-pcie --jitter
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

BOUNDARY_AR_BYTES: tuple[tuple[str, int], ...] = (
    ("16B", 16),
    ("32B", 32),
    ("48B", 48),
    ("112B_odd", 16 * 7),
    ("208B_odd", 16 * 13),
    ("2064B_odd", 16 * 129),
    ("16KB", 16 * 1024),
    ("16KB+16B", 16 * 1024 + 16),
    ("48KB", 48 * 1024),
    ("48KB+16B", 48 * 1024 + 16),
    ("96KB", 96 * 1024),
    ("96KB+16B", 96 * 1024 + 16),
    ("262128B", 262144 - 16),
    ("262144B", 262144),
    ("262160B", 262144 + 16),
    ("262192B_odd", 262144 + 48),
    ("512KB-16B", 512 * 1024 - 16),
    ("512KB", 512 * 1024),
    ("512KB+16B", 512 * 1024 + 16),
    ("4MB-16B", 4 * 1024 * 1024 - 16),
    ("4MB", 4 * 1024 * 1024),
    ("4MB+16B", 4 * 1024 * 1024 + 16),
    ("4MB+48B_odd", 4 * 1024 * 1024 + 48),
    ("12MB-16B", 12 * 1024 * 1024 - 16),
    ("12MB", 12 * 1024 * 1024),
    ("12MB+16B", 12 * 1024 * 1024 + 16),
    ("20MB-16B", 20 * 1024 * 1024 - 16),
    ("20MB", 20 * 1024 * 1024),
    ("20MB+16B", 20 * 1024 * 1024 + 16),
    ("40MB", 40 * 1024 * 1024),
)

_CONTENTION_MOD = None


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Frieza multi-GPU communicator rigor verifier and benchmark")
    ap.add_argument("--mode", choices=["tp8", "tp6", "tp4", "tp2", "tp4-pcie", "tp2-pcie"], required=True)
    ap.add_argument("--port", type=int, default=29690)
    ap.add_argument(
        "--force-no-p2p",
        action="store_true",
        help="Set NCCL_P2P_DISABLE=1 (benchmark pure-PCIe mode on hosts with NVLink bridges)",
    )
    ap.add_argument(
        "--tp4-shm",
        action="store_true",
        help="Force VLLM_TP4_BAR1=0 so TP4 exercises /dev/shm and CE-DMA paths even on BAR1-P2P hosts",
    )
    ap.add_argument(
        "--jitter",
        action="store_true",
        help="Compile communicators with -DFRIEZA_TEST_JITTER into isolated build dirs and add CPU rank skew",
    )
    ap.add_argument(
        "--graph-replays",
        type=int,
        default=200,
        help="Number of barrier-free CUDA-Graph replays per captured shape (e.g. 1000 for stress)",
    )
    ap.add_argument(
        "--verify-iters",
        type=int,
        default=0,
        help="Per-iteration rotating-seed validation count (0 = auto: 20 normal, 100 with --jitter)",
    )
    ap.add_argument("--skip-bench", action="store_true", help="Skip NCCL timing comparison table")
    ap.add_argument("--skip-boundaries", action="store_true", help="Skip boundary/odd size sweep")
    ap.add_argument("--skip-negative", action="store_true", help="Skip negative bounds/aliasing checks")
    ap.add_argument("--skip-contention", action="store_true", help="Skip multi-stream SM occupancy contention test")
    return ap


def _effective_verify_iters(args) -> int:
    if args.verify_iters > 0:
        return args.verify_iters
    return 100 if args.jitter else 20


def _skew_sleep(rank: int, it: int, enabled: bool) -> None:
    if not enabled:
        return
    # Deterministic rotating CPU-side launch skew up to ~400 us across ranks.
    slot = (rank + it * 3) % 7
    if slot >= 4:
        time.sleep((slot - 3) * 0.00012)


def _tensor_exact_equal(torch, a, b) -> bool:
    """Bitwise equality check handling NaN masks and -0.0 sign bits identically."""
    if a.dtype != b.dtype or a.shape != b.shape:
        return False
    if a.dtype == torch.bfloat16 or a.dtype == torch.float16:
        va = a.view(torch.int16)
        vb = b.view(torch.int16)
    elif a.dtype == torch.float32:
        va = a.view(torch.int32)
        vb = b.view(torch.int32)
    else:
        return bool(torch.equal(a, b))
    if bool(torch.equal(va, vb)):
        return True
    # BF16/FP16 hardware ops may canonicalize NaN payload bits: require identical NaN positions and exact bits elsewhere.
    na = torch.isnan(a)
    nb = torch.isnan(b)
    if not bool(torch.equal(na, nb)):
        return False
    if bool(na.any()):
        return bool(torch.equal(va[~na], vb[~nb]))
    return False


def _tensor_sig_u64(torch, t) -> int:
    """Fast GPU bitwise signature (zero CPU-side full-tensor copy)."""
    if t.dtype in (torch.bfloat16, torch.float16):
        flat = t.contiguous().view(torch.int16).view(-1)
    elif t.dtype == torch.float32:
        flat = t.contiguous().view(torch.int32).view(-1)
    else:
        flat = t.contiguous().view(-1)
    # Two-lane hash over int64 view to detect both value flips and lane transpositions.
    vals = flat.to(torch.int64)
    n = vals.numel()
    idx = torch.arange(1, n + 1, device=vals.device, dtype=torch.int64)
    # Mask NaN payloads deterministically so canonical NaN bit differences across ops don't false-fail.
    nan_mask = torch.isnan(t.contiguous().view(-1))
    if bool(nan_mask.any()):
        vals = torch.where(nan_mask, torch.full_like(vals, 0x7FC00001), vals)
    s1 = int(((vals * 1315423911 + idx * 2654435761) & 0x7FFFFFFFFFFFFFFF).sum().item()) & 0x7FFFFFFFFFFFFFFF
    s2 = int((((vals ^ (idx * 0x9E3779B9)) & 0x7FFFFFFFFFFFFFFF)).sum().item()) & 0x7FFFFFFFFFFFFFFF
    return s1 ^ ((s2 << 17) & 0x7FFFFFFFFFFFFFFF)


def bench(torch, dist, fn, iters=100, warmup=15):
    for _ in range(warmup):
        out = fn()
    torch.cuda.synchronize()
    dist.barrier()
    s = torch.cuda.Event(enable_timing=True)
    e = torch.cuda.Event(enable_timing=True)
    s.record()
    for _ in range(iters):
        out = fn()
    e.record()
    torch.cuda.synchronize()
    return s.elapsed_time(e) * 1000.0 / iters, out


def _assert_all_ranks_exact(torch, dist, out, world_size: int, label: str) -> None:
    gs = [torch.empty_like(out) for _ in range(world_size)]
    dist.all_gather(gs, out)
    for r in range(1, world_size):
        assert _tensor_exact_equal(torch, gs[0], gs[r]), f"{label} cross-rank bit mismatch: rank 0 vs rank {r}"


def _verify_ar_every_iter(
    torch, dist, comm, shape, dtype, rank: int, world_size: int, iters: int, jitter: bool, label: str
) -> None:
    tol = 0.05 if dtype == torch.bfloat16 else (0.02 if dtype == torch.float16 else 1e-4)
    for it in range(iters):
        torch.manual_seed(5000 + it * 997 + rank)
        x = torch.randn(shape, dtype=dtype, device="cuda") * 0.25
        if not comm.eligible_ar(x):
            return
        ref = x.float().clone()
        dist.all_reduce(ref)
        _skew_sleep(rank, it, jitter)
        out = comm.all_reduce(x)
        torch.cuda.synchronize()
        err = (out.float() - ref).abs().max().item()
        assert err <= tol, f"{label} iter {it}/{iters} err={err:.6f} > tol={tol}"
        _assert_all_ranks_exact(torch, dist, out, world_size, f"{label} iter {it}")
    if rank == 0:
        print(f"  [every-iter AR] {label}: {iters}/{iters} exact PASS (dtype={dtype})", flush=True)


def _verify_ag_every_iter(
    torch, dist, comm, shape, dtype, rank: int, world_size: int, iters: int, jitter: bool, label: str
) -> None:
    ag_buf = torch.empty((world_size,) + tuple(shape), dtype=dtype, device="cuda")
    for it in range(iters):
        torch.manual_seed(9000 + it * 991 + rank)
        x = torch.randn(shape, dtype=dtype, device="cuda")
        if not comm.eligible_ag(x):
            return
        rl = [torch.empty_like(x) for _ in range(world_size)]
        dist.all_gather(rl, x)
        ref = torch.stack(rl, dim=0)
        _skew_sleep(rank, it, jitter)
        out = comm.all_gather(x, out=ag_buf)
        torch.cuda.synchronize()
        assert out.data_ptr() == ag_buf.data_ptr(), f"{label} iter {it} not zero-copy"
        assert _tensor_exact_equal(torch, out, ref), f"{label} iter {it}/{iters} mismatch"
    if rank == 0:
        print(f"  [every-iter AG] {label}: {iters}/{iters} exact PASS (dtype={dtype})", flush=True)


def _check_special_values(torch, dist, comm, rank: int, world_size: int, label: str) -> None:
    # 1. FP32 subnormal preservation (if eligible at 64 B)
    sub_val = torch.tensor(1e-40, dtype=torch.float32, device="cuda")
    sx = torch.zeros(16, dtype=torch.float32, device="cuda")
    if rank == 0:
        sx[0] = sub_val
    if comm.eligible_ar(sx):
        so = comm.all_reduce(sx)
        torch.cuda.synchronize()
        assert torch.equal(so[0], sub_val), f"{label} FP32 subnormal lost: {so[0].item()!r}"
        _assert_all_ranks_exact(torch, dist, so, world_size, f"{label} fp32_subnormal")

    # 2. NaN, +Inf, -Inf, -0.0, and extreme cancellation across BF16, FP16, FP32
    for dt, cancel_big in (
        (torch.float32, 1e10),
        (torch.float16, 65504.0),
        (torch.bfloat16, 1e10),
    ):
        x = torch.zeros(32, dtype=dt, device="cuda")
        # -0.0 on all ranks: (-0.0) + (-0.0) must keep sign bit set on every rank.
        x[0] = torch.tensor(-0.0, dtype=dt, device="cuda")
        # +Inf / -Inf
        x[1] = torch.tensor(float("inf"), dtype=dt, device="cuda")
        x[2] = torch.tensor(float("-inf"), dtype=dt, device="cuda")
        # NaN injected by rank 1 (must propagate cleanly with zero hang!)
        if rank == 1:
            x[3] = torch.tensor(float("nan"), dtype=dt, device="cuda")
        # Extreme cancellation: rank 0 adds +cancel_big, rank 1 adds -cancel_big, plus small constant
        x[4] = torch.tensor(cancel_big if rank == 0 else (-cancel_big if rank == 1 else 1.0), dtype=dt, device="cuda")
        if dt == torch.float32:
            x[5] = torch.tensor(1e-40 if rank == 0 else 0.0, dtype=dt, device="cuda")
        if not comm.eligible_ar(x):
            continue
        out = comm.all_reduce(x)
        torch.cuda.synchronize()
        # Check -0.0 sign bit strictly preserved
        if dt == torch.float32:
            assert int(out[0].view(torch.int32).item()) == -2147483648, f"{label} {dt} -0.0 sign bit lost"
        else:
            assert (int(out[0].view(torch.int16).item()) & 0xFFFF) == (0x8000), f"{label} {dt} -0.0 sign bit lost"
        assert bool(torch.isposinf(out[1]).item()), f"{label} {dt} +Inf failed"
        assert bool(torch.isneginf(out[2]).item()), f"{label} {dt} -Inf failed"
        assert bool(torch.isnan(out[3]).item()), f"{label} {dt} NaN failed"
        if dt == torch.float32:
            assert bool(torch.equal(out[5], torch.tensor(1e-40, dtype=dt, device="cuda"))), f"{label} fp32 subnormal[5] lost"
        # Cross-rank exactness (handling NaN payload canonicalization cleanly)
        _assert_all_ranks_exact(torch, dist, out, world_size, f"{label} special_{dt}")
    if rank == 0:
        print(f"  Special values (FP32 subnormal, NaN, +/-Inf, -0.0 sign, cancellation; BF16/FP16/FP32): PASS", flush=True)


def _check_boundary_sizes(torch, dist, comm, rank: int, world_size: int, jitter: bool, label: str) -> None:
    tested = 0
    for lbl, nbytes in BOUNDARY_AR_BYTES:
        numel = nbytes // 2  # bfloat16
        torch.manual_seed(777 + nbytes + rank)
        x = torch.randn((numel,), dtype=torch.bfloat16, device="cuda") * 0.25
        if not comm.eligible_ar(x):
            continue
        ref = x.float().clone()
        dist.all_reduce(ref)
        _skew_sleep(rank, tested, jitter)
        out = comm.all_reduce(x)
        torch.cuda.synchronize()
        err = (out.float() - ref).abs().max().item()
        assert err <= 0.05, f"{label} boundary {lbl} ({nbytes} B) err={err:.5f}"
        _assert_all_ranks_exact(torch, dist, out, world_size, f"{label} boundary {lbl}")
        tested += 1
    if rank == 0:
        print(f"  Boundary & odd-size sweep ({tested}/{len(BOUNDARY_AR_BYTES)} eligible shapes): PASS", flush=True)


def _graph_stress_ar(
    torch, dist, comm, shape, dtype, rank: int, world_size: int, replays: int, jitter: bool, label: str
) -> None:
    gx = torch.randn(shape, dtype=dtype, device="cuda") * 0.25
    if not comm.eligible_ar(gx):
        if rank == 0:
            print(f"  [graph AR] {label}: skipped (ineligible)", flush=True)
        return
    cg_probe = torch.cuda.CUDAGraph()
    with torch.cuda.graph(cg_probe):
        cap_ok = comm.eligible_ar(gx)
    if not cap_ok:
        if rank == 0:
            print(f"  [graph AR] {label}: skipped (ineligible during CUDA graph capture)", flush=True)
        return
    nbytes = gx.numel() * gx.element_size()
    pool_n = 4 if nbytes >= 4 * 1024 * 1024 else 8
    in_pool = []
    ref_pool = []
    tol = 0.05 if dtype == torch.bfloat16 else (0.02 if dtype == torch.float16 else 1e-4)
    for k in range(pool_n):
        torch.manual_seed(12000 + k * 313 + rank)
        inp_k = torch.randn(shape, dtype=dtype, device="cuda") * 0.25
        nccl_ref = inp_k.float().clone()
        dist.all_reduce(nccl_ref)
        exp_k = comm.all_reduce(inp_k)
        torch.cuda.synchronize()
        assert (exp_k.float() - nccl_ref).abs().max().item() <= tol, f"{label} pool[{k}] baseline mismatch"
        _assert_all_ranks_exact(torch, dist, exp_k, world_size, f"{label} pool[{k}]")
        in_pool.append(inp_k)
        ref_pool.append(exp_k)

    # Warmup and capture inside CUDA Graph.
    gx.copy_(in_pool[0])
    for _ in range(3):
        go = comm.all_reduce(gx)
    torch.cuda.synchronize()
    cg = torch.cuda.CUDAGraph()
    with torch.cuda.graph(cg):
        go = comm.all_reduce(gx)
    # Re-baseline expected sequence offset inside graph (graph replays advance seq deterministically).
    torch.cuda.synchronize()
    dist.barrier()

    # Barrier-free replay stress: ZERO dist.* calls between replays!
    view_dt = torch.int32 if dtype == torch.float32 else torch.int16
    bad_flags = torch.zeros(replays, dtype=torch.bool, device="cuda")
    sig_out = torch.empty(replays, dtype=torch.int64, device="cuda")
    ref_views = [r.view(view_dt) for r in ref_pool]
    for i in range(replays):
        k = i % pool_n
        _skew_sleep(rank, i, jitter)
        gx.copy_(in_pool[k], non_blocking=True)
        cg.replay()
        bad_flags[i] = (go.view(view_dt) != ref_views[k]).any()
        sig_out[i] = (go.view(view_dt).to(torch.int64).sum() & 0x7FFFFFFFFFFFFFFF)
    torch.cuda.synchronize()
    bad_n = int(bad_flags.sum().item())
    assert bad_n == 0, f"{label} CUDA-Graph barrier-free stress failed on {bad_n}/{replays} replays"
    all_sigs = [torch.empty_like(sig_out) for _ in range(world_size)]
    dist.all_gather(all_sigs, sig_out)
    for r in range(1, world_size):
        assert bool(torch.equal(all_sigs[0], all_sigs[r])), (
            f"{label} CUDA-Graph cross-rank mismatch between rank 0 and rank {r} over {replays} replays"
        )
    if rank == 0:
        print(f"  [graph AR] {label}: {replays}/{replays} barrier-free replays exact+cross-rank PASS", flush=True)


def _graph_stress_ag(
    torch, dist, comm, shape, dtype, rank: int, world_size: int, replays: int, jitter: bool, label: str
) -> None:
    gx = torch.randn(shape, dtype=dtype, device="cuda")
    if not comm.eligible_ag(gx):
        if rank == 0:
            print(f"  [graph AG] {label}: skipped (ineligible)", flush=True)
        return
    cg_probe = torch.cuda.CUDAGraph()
    with torch.cuda.graph(cg_probe):
        cap_ok = comm.eligible_ag(gx)
    if not cap_ok:
        if rank == 0:
            print(f"  [graph AG] {label}: skipped (ineligible during CUDA graph capture)", flush=True)
        return
    nbytes = gx.numel() * gx.element_size()
    pool_n = 4 if nbytes >= 2 * 1024 * 1024 else 8
    in_pool = []
    ref_pool = []
    for k in range(pool_n):
        torch.manual_seed(22000 + k * 271 + rank)
        inp_k = torch.randn(shape, dtype=dtype, device="cuda")
        rl = [torch.empty_like(inp_k) for _ in range(world_size)]
        dist.all_gather(rl, inp_k)
        in_pool.append(inp_k)
        ref_pool.append(torch.stack(rl, dim=0))

    gx.copy_(in_pool[0])
    ag_buf = torch.empty((world_size,) + tuple(shape), dtype=dtype, device="cuda")
    for _ in range(3):
        go = comm.all_gather(gx, out=ag_buf)
    torch.cuda.synchronize()
    cg = torch.cuda.CUDAGraph()
    with torch.cuda.graph(cg):
        go = comm.all_gather(gx, out=ag_buf)
    assert go.data_ptr() == ag_buf.data_ptr(), f"{label} graph AG not zero-copy"
    torch.cuda.synchronize()
    dist.barrier()

    view_dt = torch.int32 if dtype == torch.float32 else torch.int16
    bad_flags = torch.zeros(replays, dtype=torch.bool, device="cuda")
    sig_out = torch.empty(replays, dtype=torch.int64, device="cuda")
    ref_views = [r.view(view_dt) for r in ref_pool]
    for i in range(replays):
        k = i % pool_n
        _skew_sleep(rank, i, jitter)
        gx.copy_(in_pool[k], non_blocking=True)
        cg.replay()
        bad_flags[i] = (go.view(view_dt) != ref_views[k]).any()
        sig_out[i] = (go.view(view_dt).to(torch.int64).sum() & 0x7FFFFFFFFFFFFFFF)
    torch.cuda.synchronize()
    bad_n = int(bad_flags.sum().item())
    assert bad_n == 0, f"{label} CUDA-Graph AG stress failed on {bad_n}/{replays} replays"
    all_sigs = [torch.empty_like(sig_out) for _ in range(world_size)]
    dist.all_gather(all_sigs, sig_out)
    for r in range(1, world_size):
        assert bool(torch.equal(all_sigs[0], all_sigs[r])), (
            f"{label} CUDA-Graph AG cross-rank mismatch between rank 0 and rank {r}"
        )
    if rank == 0:
        print(f"  [graph AG] {label}: {replays}/{replays} barrier-free replays exact+cross-rank PASS", flush=True)


def _get_contention_ext(torch):
    global _CONTENTION_MOD
    if _CONTENTION_MOD is None:
        from torch.utils.cpp_extension import load_inline

        maj, min_ = torch.cuda.get_device_capability()
        os.environ["TORCH_CUDA_ARCH_LIST"] = f"{maj}.{min_}"
        bdir = os.path.expanduser("~/.cache/frieza_verify_contention_build")
        os.makedirs(bdir, exist_ok=True)
        src = r"""
        #include <cuda_runtime.h>
        #include <torch/extension.h>
        #include <c10/cuda/CUDAGuard.h>
        #include <c10/cuda/CUDAStream.h>
        __global__ void occupy_sms_kernel(long long cycles) {
          long long start = clock64();
          while (clock64() - start < cycles) {}
        }
        void launch_occupy(int64_t blocks, int64_t smem_bytes, int64_t cycles, int64_t dev) {
          c10::cuda::CUDAGuard g(dev);
          auto s = c10::cuda::getCurrentCUDAStream(dev).stream();
          occupy_sms_kernel<<<blocks, 256, (size_t)smem_bytes, s>>>(cycles);
          cudaError_t err = cudaGetLastError();
          TORCH_CHECK(err == cudaSuccess, "occupy_sms_kernel failed: ", cudaGetErrorString(err));
        }
        """
        cpp = "void launch_occupy(int64_t, int64_t, int64_t, int64_t);"
        _CONTENTION_MOD = load_inline(
            name="frieza_verify_contention_ext",
            cpp_sources=cpp,
            cuda_sources=src,
            functions=["launch_occupy"],
            extra_cuda_cflags=["-O3"],
            build_directory=bdir,
            verbose=False,
        )
    return _CONTENTION_MOD


def _check_occupancy_contention(torch, dist, comm, rank: int, world_size: int, label: str) -> None:
    """Launch a finite (<= 40 ms) SM-occupying kernel on a secondary stream alongside AR."""
    dev_idx = torch.cuda.current_device()
    props = torch.cuda.get_device_properties(dev_idx)
    sm_count = int(props.multi_processor_count)
    # Default safe cap occupies <= sm_count // 2 SMs; hold up to half the SMs for ~35 ms so we test
    # true multi-stream co-residency without ever risking a permanent spin deadlock.
    dummy_blocks = max(1, sm_count // 2)
    clock_khz = max(500_000, int(getattr(props, "clock_rate", None) or 1_500_000))
    cycles = int(clock_khz * 35)  # ~35 ms finite bound (NEVER infinite!)
    # Request ~24 KiB SMEM per block (still bounded by default 48 KiB limit).
    smem_bytes = 24 * 1024
    ext = _get_contention_ext(torch)
    aux_stream = torch.cuda.Stream(device=dev_idx)
    # Pick a large eligible shape so TP2/TP4 exercise their high-block-count path.
    shape = (910, 2304) if comm.eligible_ar(torch.empty((910, 2304), dtype=torch.bfloat16, device="cuda")) else (8, 2304)
    torch.manual_seed(33000 + rank)
    x = torch.randn(shape, dtype=torch.bfloat16, device="cuda") * 0.25
    ref = x.float().clone()
    dist.all_reduce(ref)
    dist.barrier()
    with torch.cuda.stream(aux_stream):
        ext.launch_occupy(dummy_blocks, smem_bytes, cycles, dev_idx)
    for it in range(10):
        out = comm.all_reduce(x)
        torch.cuda.synchronize()
        assert (out.float() - ref).abs().max().item() <= 0.05, f"{label} contention iter {it} mismatch"
        _assert_all_ranks_exact(torch, dist, out, world_size, f"{label} contention iter {it}")
    aux_stream.synchronize()
    if rank == 0:
        print(
            f"  Multi-stream SM contention ({dummy_blocks}/{sm_count} SMs busy, 35ms bound, shape={shape}): PASS",
            flush=True,
        )


def _check_tp4_h5120_ce_interleaved(torch, dist, comm, rank: int, iters: int, jitter: bool) -> None:
    """Interleave H=5120 eager CE calls (327,680 B, 512 KB, 4 MB) with captured decode CUDA graphs."""
    # Capture a decode-sized graph (256 KB <= max_small_bytes) and verify eager CE > 262 KB never aliases it.
    gx = torch.randn((25, 5120), dtype=torch.bfloat16, device="cuda") * 0.25  # 256,000 B
    g_ref_in = gx.clone()
    for _ in range(3):
        go = comm.all_reduce(gx)
    torch.cuda.synchronize()
    cg = torch.cuda.CUDAGraph()
    with torch.cuda.graph(cg):
        go = comm.all_reduce(gx)
    torch.cuda.synchronize()

    ce_shapes = (
        ("327680B_H5120", (32, 5120)),   # 327,680 B (old H=5120 c=4 decode corruption trigger)
        ("512KB_H5120", (51, 5120)),     # 522,240 B
        ("4MB_H5120", (409, 5120)),      # 4,188,160 B
    )
    for it in range(iters):
        # 1) Captured decode graph (should NOT be eligible for CE, uses seq_h2sm + my_ipc_sm)
        torch.manual_seed(41000 + it * 97 + rank)
        gin = torch.randn((25, 5120), dtype=torch.bfloat16, device="cuda") * 0.25
        gref = gin.float().clone()
        dist.all_reduce(gref)
        gx.copy_(gin, non_blocking=True)
        _skew_sleep(rank, it, jitter)
        cg.replay()
        torch.cuda.synchronize()
        assert (go.float() - gref).abs().max().item() <= 0.05, f"H=5120 interleaved graph iter {it} err"
        _assert_all_ranks_exact(torch, dist, go, 4, f"H=5120 interleaved graph iter {it}")

        # 2) Eager CE call (uses _ce_seq + my_ipc_ce)
        lbl, shp = ce_shapes[it % len(ce_shapes)]
        torch.manual_seed(45000 + it * 131 + rank)
        cx = torch.randn(shp, dtype=torch.bfloat16, device="cuda") * 0.25
        assert comm.eligible_ar(cx), f"Expected {lbl} eligible for eager TP4 SHM/CE"
        cref = cx.float().clone()
        dist.all_reduce(cref)
        _skew_sleep(rank, it + 1, jitter)
        co = comm.all_reduce(cx)
        torch.cuda.synchronize()
        assert (co.float() - cref).abs().max().item() <= 0.05, f"H=5120 interleaved CE {lbl} iter {it} err"
        _assert_all_ranks_exact(torch, dist, co, 4, f"H=5120 interleaved CE {lbl} iter {it}")

    # 3) Confirm capturing > max_small_bytes (327,680 B) is rejected by eligible_ar() during graph capture.
    del g_ref_in
    big_x = torch.randn((32, 5120), dtype=torch.bfloat16, device="cuda") * 0.25
    cg_chk = torch.cuda.CUDAGraph()
    with torch.cuda.graph(cg_chk):
        cap_elig = comm.eligible_ar(big_x)
    assert not cap_elig, "H=5120 327,680 B must NOT be eligible_ar during CUDA graph capture!"
    if rank == 0:
        print(f"  H=5120 interleaved eager CE (327,680B/512KB/4MB) + captured graph: {iters}/{iters} exact PASS", flush=True)


def _check_negative_guards(torch, comm, rank: int, world_size: int, mode: str) -> None:
    """Verify C++ TORCH_CHECK guards reject blocks > MAXB, blocks <= 0, cap_ag overflow, and AG overlap."""
    def _expect_fail(fn, desc: str) -> None:
        try:
            fn()
            raise AssertionError(f"Expected RuntimeError for {desc}, but call succeeded")
        except RuntimeError:
            torch.cuda.synchronize()

    if mode == "tp2":
        from frieza.comm import tp2_nvlink as mod
        ext = mod._ext()
        x = torch.zeros((8, 2304), dtype=torch.bfloat16, device="cuda")
        o = torch.empty_like(x)
        _expect_fail(
            lambda: ext.run_tp2_ar(x, o, comm.my_ar_sm, comm.pr_ar_sm, comm.small_ar_cap, rank, comm.seq_ar_sm, 129),
            "tp2 blocks=129 > MAXB",
        )
        _expect_fail(
            lambda: ext.run_tp2_ar(x, o, comm.my_ar_sm, comm.pr_ar_sm, comm.small_ar_cap, rank, comm.seq_ar_sm, 0),
            "tp2 blocks=0",
        )
    elif mode == "tp4":
        from frieza.comm import tp4_hierar as mod
        ext = mod._ext()
        x = torch.zeros((8, 2304), dtype=torch.bfloat16, device="cuda")
        o = torch.empty_like(x)
        if comm._use_bar1_only:
            _expect_fail(
                lambda: ext.run_hier2_bar1(
                    x, o, comm.my_b1_sm, comm.pr_b1_sm, comm.rm_b1_sm,
                    comm.b1_sm_cap, comm.b1_sm_rm_cap, rank, comm.seq_b1_sm, 129,
                ),
                "tp4 bar1 blocks=129 > MAXB",
            )
            _expect_fail(
                lambda: ext.run_hier2_bar1(
                    x, o, comm.my_b1_sm, comm.pr_b1_sm, comm.rm_b1_sm,
                    comm.b1_sm_cap, comm.b1_sm_rm_cap, rank, comm.seq_b1_sm, 0,
                ),
                "tp4 bar1 blocks=0",
            )
            if comm._use_bar1_ag:
                ag_out = torch.empty((4, 1, 50256), dtype=torch.bfloat16, device="cuda")
                ag_in = torch.zeros((1, 50256), dtype=torch.bfloat16, device="cuda")
                _expect_fail(
                    lambda: ext.run_ag4_hier_bar1(
                        ag_in, ag_out, comm.my_b1_ag, comm.pr_b1_ag, comm.rm_b1_ag,
                        comm.b1_ag_cap, rank, comm.seq_b1_ag, 129,
                    ),
                    "tp4 ag4_hier_bar1 blocks=129 > MAXB",
                )
                _expect_fail(
                    lambda: ext.run_ag4_hier_bar1(
                        ag_in, ag_out, comm.my_b1_ag, comm.pr_b1_ag, comm.rm_b1_ag,
                        comm.b1_ag_cap, rank, comm.seq_b1_ag, 0,
                    ),
                    "tp4 ag4_hier_bar1 blocks=0",
                )
                _expect_fail(
                    lambda: ext.run_ag4_hier_bar1(
                        ag_out[rank], ag_out, comm.my_b1_ag, comm.pr_b1_ag, comm.rm_b1_ag,
                        comm.b1_ag_cap, rank, comm.seq_b1_ag, comm.blocks_b1_ag,
                    ),
                    "tp4 ag4_hier_bar1 overlapping x/out",
                )
                # Misaligned pointer must be rejected by eligible_ag and TORCH_CHECK.
                ag_mis_base = torch.zeros(16 * 1024 + 8, dtype=torch.bfloat16, device="cuda")
                ag_mis = ag_mis_base[1 : 1 + 16 * 1024]
                assert not comm.eligible_ag(ag_mis), "misaligned tensor must not be eligible_ag"
                _expect_fail(
                    lambda: ext.run_ag4_hier_bar1(
                        ag_mis, torch.empty((4, 16 * 1024), dtype=torch.bfloat16, device="cuda"),
                        comm.my_b1_ag, comm.pr_b1_ag, comm.rm_b1_ag,
                        comm.b1_ag_cap, rank, comm.seq_b1_ag, comm.blocks_b1_ag,
                    ),
                    "tp4 ag4_hier_bar1 misaligned input pointer",
                )
                oversize = torch.zeros(comm.b1_ag_cap // 2 + 8, dtype=torch.bfloat16, device="cuda")
                assert not comm.eligible_ag(oversize), "oversize tensor must not be eligible_ag"
                _expect_fail(
                    lambda: ext.run_ag4_hier_bar1(
                        oversize, torch.empty((4, oversize.numel()), dtype=torch.bfloat16, device="cuda"),
                        comm.my_b1_ag, comm.pr_b1_ag, comm.rm_b1_ag,
                        comm.b1_ag_cap, rank, comm.seq_b1_ag, comm.blocks_b1_ag,
                    ),
                    "tp4 ag4_hier_bar1 oversize > b1_ag_cap",
                )
        else:
            _expect_fail(
                lambda: ext.run_hier2_small(
                    x, o, comm.my_ipc_sm, comm.pr_ipc_sm, comm.ptr_h2sm,
                    comm.max_small_bytes, comm.host_cap_sm, rank, comm.seq_h2sm, 129,
                ),
                "tp4 shm blocks=129 > MAXB",
            )
            # Check hostag4_ce overlap guard
            ag_out = torch.empty((4, 1, 50256), dtype=torch.float32, device="cuda")
            ag_in_alias = ag_out[rank]
            _expect_fail(
                lambda: ext.run_hostag4_ce(
                    ag_in_alias, ag_out, comm.my_ipc_agce, comm.pr_ipc_agce,
                    comm.ptr_agce, comm.max_ag_ce_bytes, rank, 1, 1,
                ),
                "tp4 hostag4_ce overlapping x/out",
            )
            # Check hierar4_ce undersized rem_buf guard
            big_x = torch.zeros((256, 2304), dtype=torch.bfloat16, device="cuda")
            big_o = torch.empty_like(big_x)
            tiny_rem = torch.empty(16, dtype=torch.uint8, device="cuda")
            _expect_fail(
                lambda: ext.run_hierar4_ce(
                    big_x, big_o, tiny_rem, comm.my_ipc_ce, comm.pr_ipc_ce,
                    comm.ptr_ce, comm.max_hier_bytes, comm.host_cap_hier, rank, 1, 2, 8,
                ),
                "tp4 hierar4_ce rem_buf too small",
            )
    elif mode in ("tp6", "tp8"):
        from frieza.comm import tp_pair_hier as mod
        ext = mod._ext()
        x = torch.zeros((8, 2304), dtype=torch.bfloat16, device="cuda")
        o = torch.empty_like(x)
        _expect_fail(
            lambda: ext.run_pair_hier(
                x, o, comm.peers_sm, comm.pr_sm, comm.sm_cap, comm.sm_rm_cap, rank, comm.seq_sm, 129
            ),
            f"{mode} blocks=129 > MAXB",
        )
    elif mode in ("tp2-pcie", "tp4-pcie"):
        from frieza.comm import pcie_comm as mod
        ext = mod._ext()
        x = torch.zeros((8, 2304), dtype=torch.bfloat16, device="cuda")
        o = torch.empty_like(x)
        _expect_fail(
            lambda: ext.run_pcie_ar_sm(
                x, o, comm.ptr_ar_sm, comm.cap_ar_sm, rank, world_size, comm.seq_ar_sm, 65
            ),
            f"{mode} blocks=65 > MAXB(64)",
        )
        _expect_fail(
            lambda: ext.run_pcie_ag_sm(
                x, torch.empty((world_size, 8, 2304), dtype=torch.bfloat16, device="cuda"),
                comm.ptr_ag_sm, comm.cap_ag_sm, rank, world_size, comm.seq_ag_sm, 0,
            ),
            f"{mode} ag_sm blocks=0",
        )
        # Check run_pcie_ag_ce overlapping x/out guard
        ag_buf = torch.empty((world_size, 64 * 1024), dtype=torch.float32, device="cuda")
        _expect_fail(
            lambda: ext.run_pcie_ag_ce(
                ag_buf[rank], ag_buf, comm.ptr_ag_ce, comm.cap_ag_ce, rank, world_size, 1, 1
            ),
            f"{mode} run_pcie_ag_ce overlapping x/out",
        )
        if world_size >= 3:
            # Check run_pcie_ar_ce cap_ag overflow guard
            big = torch.zeros((1024 * 1024,), dtype=torch.float32, device="cuda")
            big_o = torch.empty_like(big)
            _expect_fail(
                lambda: ext.run_pcie_ar_ce(
                    big, big_o, comm._rem_buf, comm.ptr_ar_rs, comm.ptr_ar_ag,
                    comm.cap_ar_rs, 16, rank, world_size, 1, 1,
                ),
                f"{mode} run_pcie_ar_ce cap_ag=16 overflow",
            )
            # Check run_pcie_ar_ce rem_buf too small guard
            tiny_rem = torch.empty(16, dtype=torch.uint8, device="cuda")
            _expect_fail(
                lambda: ext.run_pcie_ar_ce(
                    big, big_o, tiny_rem, comm.ptr_ar_rs, comm.ptr_ar_ag,
                    comm.cap_ar_rs, comm.cap_ar_ag, rank, world_size, 1, 1,
                ),
                f"{mode} run_pcie_ar_ce rem_buf too small",
            )
    if rank == 0:
        print(f"  Negative bounds/aliasing TORCH_CHECK guards ({mode}): PASS", flush=True)


def _setup_worker_env(args) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(args.port)
    if args.jitter:
        os.environ["FRIEZA_TEST_JITTER"] = "1"
    else:
        os.environ["FRIEZA_TEST_JITTER"] = "0"
    if args.tp4_shm:
        os.environ["VLLM_TP4_BAR1"] = "0"
        os.environ["VLLM_TP4_AG_FORCE"] = "1"


def worker_tp4(rank, args):
    import torch
    import torch.distributed as dist

    _setup_worker_env(args)
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", rank=rank, world_size=4)
    g = dist.new_group([0, 1, 2, 3], backend="gloo")
    from frieza.comm import TP4HierAllReduce

    comm = TP4HierAllReduce(g, rank, torch.device(f"cuda:{rank}"))
    try:
        if rank == 0:
            path_mode = "SHM/CE (BAR1 disabled)" if not comm._use_bar1_only else "BAR1-only"
            ag_mode = "ag4_hier_bar1" if comm._use_bar1_ag else ("SHM/CE" if comm.force_ag else "NCCL")
            print(
                f"TP4-HIERAR v4 initialized | device={torch.cuda.get_device_name(rank)} "
                f"| mode={path_mode} | ag={ag_mode} | bar1_max={comm.bar1_max_bytes // (1024 * 1024)}MiB | jitter={args.jitter} "
                f"| pair NVLink P2P={comm.has_pair_p2p} | cross-pair BAR1-P2P={comm.has_cross_p2p} "
                f"| blocks(b1_16k/48k/96k/256k/512k/md/lg,b1_ag)="
                f"{comm.blocks_b1_16k}/{comm.blocks_b1_48k}/{comm.blocks_b1_96k}/"
                f"{comm.blocks_b1_sm}/{comm.blocks_b1_512k}/{comm.blocks_b1_md}/{comm.blocks_b1_lg},{comm.blocks_b1_ag}",
                flush=True,
            )
        assert comm.has_pair_p2p, (
            "Expected NVLink P2P between ranks (0<->1) and (2<->3). "
            "Reorder CUDA_VISIBLE_DEVICES with CUDA_DEVICE_ORDER=PCI_BUS_ID, or use --mode tp4-pcie."
        )
        if args.tp4_shm:
            assert not comm._use_bar1_only, "--tp4-shm requested, but _use_bar1_only remained True!"
            assert comm.force_ag, "--tp4-shm requested, but force_ag is False (SHM/CE AG would be skipped)!"

        if not args.skip_bench:
            if rank == 0:
                print("\n--- TP4 AllReduce (NCCL vs TP4-HIERAR v4) ---", flush=True)
            for lbl, shape, iters in [
                ("4KB", (2, 1024), 120),
                ("16KB", (8, 1024), 120),
                ("32KB", (8, 2048), 120),
                ("36KB", (8, 2304), 120),
                ("64KB", (16, 2048), 120),
                ("72KB", (16, 2304), 120),
                ("128KB", (32, 2048), 120),
                ("144KB", (32, 2304), 120),
                ("256KB", (56, 2304), 100),
                ("512KB", (112, 2304), 80),
                ("1.0MB", (228, 2304), 60),
                ("2.0MB", (455, 2304), 50),
                ("4.0MB", (910, 2304), 35),
                ("8.0MB", (1824, 2304), 25),
                ("12.0MB", (3072, 2048), 25),
                ("18.8MB", (4096, 2304), 25),
                ("37.7MB", (8192, 2304), 15),
            ]:
                torch.manual_seed(100 + rank)
                x = torch.randn(shape, dtype=torch.bfloat16, device="cuda") * 0.25
                ref = x.float().clone()
                dist.all_reduce(ref)
                nccl_t = x.clone()
                us_nccl, _ = bench(torch, dist, lambda: dist.all_reduce(nccl_t), iters=iters)
                if not comm.eligible_ar(x):
                    if rank == 0:
                        print(f"  [{lbl:6s}] NCCL={us_nccl:8.1f} us -> fallback to NCCL", flush=True)
                    continue
                us_ours, out = bench(torch, dist, lambda: comm.all_reduce(x), iters=iters)
                err = (out.float() - ref).abs().max().item()
                _assert_all_ranks_exact(torch, dist, out, 4, f"TP4 AR {lbl}")
                assert err <= 0.05, f"TP4 AR {lbl} err={err}"
                if rank == 0:
                    print(f"  [{lbl:6s}] NCCL={us_nccl:8.1f} us -> TP4-HIERAR={us_ours:7.1f} us ({us_nccl/us_ours:4.2f}x) | err={err:.4f} | 4-rank exact=OK", flush=True)

        v_iters = _effective_verify_iters(args)
        _verify_ar_every_iter(torch, dist, comm, (8, 2304), torch.bfloat16, rank, 4, v_iters, args.jitter, "TP4 36KB bf16")
        _verify_ar_every_iter(torch, dist, comm, (8, 2304), torch.float16, rank, 4, v_iters, args.jitter, "TP4 36KB fp16")
        _verify_ar_every_iter(torch, dist, comm, (910, 2304), torch.float16, rank, 4, max(10, v_iters // 4), args.jitter, "TP4 4MB fp16")
        _verify_ar_every_iter(torch, dist, comm, (4096, 2304), torch.bfloat16, rank, 4, max(8, v_iters // 5), args.jitter, "TP4 18.8MB bf16")
        _check_special_values(torch, dist, comm, rank, 4, "TP4-HIERAR")
        if not args.skip_boundaries:
            _check_boundary_sizes(torch, dist, comm, rank, 4, args.jitter, "TP4-HIERAR")

        replays = args.graph_replays
        _graph_stress_ar(torch, dist, comm, (2, 1024), torch.bfloat16, rank, 4, replays, args.jitter, "TP4 4KB b1_16k")
        _graph_stress_ar(torch, dist, comm, (8, 1024), torch.bfloat16, rank, 4, replays, args.jitter, "TP4 16KB b1_16k")
        _graph_stress_ar(torch, dist, comm, (8, 2048), torch.bfloat16, rank, 4, replays, args.jitter, "TP4 32KB b1_48k")
        _graph_stress_ar(torch, dist, comm, (8, 2304), torch.bfloat16, rank, 4, replays, args.jitter, "TP4 36KB bf16")
        _graph_stress_ar(torch, dist, comm, (8, 2304), torch.float16, rank, 4, replays, args.jitter, "TP4 36KB fp16")
        _graph_stress_ar(torch, dist, comm, (16, 2048), torch.bfloat16, rank, 4, replays, args.jitter, "TP4 64KB b1_96k")
        _graph_stress_ar(torch, dist, comm, (32, 2048), torch.bfloat16, rank, 4, replays, args.jitter, "TP4 128KB b1_sm")
        _graph_stress_ar(torch, dist, comm, (112, 2304), torch.bfloat16, rank, 4, max(40, replays // 4), args.jitter, "TP4 512KB b1_512k")
        _graph_stress_ar(torch, dist, comm, (910, 2304), torch.bfloat16, rank, 4, max(20, replays // 5), args.jitter, "TP4 4MB b1_md")
        _graph_stress_ar(torch, dist, comm, (3072, 2048), torch.bfloat16, rank, 4, max(20, replays // 10), args.jitter, "TP4 12MB b1_lg")
        _graph_stress_ar(torch, dist, comm, (4551, 2304), torch.bfloat16, rank, 4, max(10, replays // 20), args.jitter, "TP4 20MB b1_lg")

        if rank == 0:
            print("\n--- TP4 AllGather (NCCL vs TP4-HIERAR v4) ---", flush=True)
        for lbl, shape, dt in [
            ("100KB_bf16", (1, 50256), torch.bfloat16),
            ("100KB_fp16", (1, 50256), torch.float16),
            ("995KB_bf16", (1, 509440), torch.bfloat16),
            ("1.61MB_fp32", (8, 50256), torch.float32),
            ("1.99MB_fp32", (1, 521728), torch.float32),
            ("3.98MB_bf16", (4, 521728), torch.bfloat16),
            ("6.43MB_fp32", (32, 50256), torch.float32),
            ("7.96MB_fp32", (4, 521728), torch.float32),
        ]:
            torch.manual_seed(300 + rank)
            x = torch.randn(shape, dtype=dt, device="cuda")
            if not comm.eligible_ag(x):
                if rank == 0:
                    print(f"  [{lbl:11s}] bypassed to NCCL_P2P_LEVEL=SYS (outside active AG range or disabled)", flush=True)
                continue
            rl = [torch.empty_like(x) for _ in range(4)]
            dist.all_gather(rl, x)
            ref = torch.stack(rl, dim=0)
            nccl_out = torch.empty((4 * shape[0], shape[1]), dtype=dt, device="cuda")
            if not args.skip_bench:
                us_nccl, _ = bench(torch, dist, lambda: dist.all_gather_into_tensor(nccl_out, x), iters=50)
                ag_buf = torch.empty((4,) + tuple(x.shape), dtype=dt, device="cuda")
                us_ours, out = bench(torch, dist, lambda: comm.all_gather(x, out=ag_buf), iters=50)
                assert out.data_ptr() == ag_buf.data_ptr()
                assert _tensor_exact_equal(torch, out, ref), f"TP4 AG {lbl} mismatch!"
                if rank == 0:
                    print(f"  [{lbl:11s}] NCCL={us_nccl:7.1f} us -> TP4-HIERAR={us_ours:7.1f} us ({us_nccl/us_ours:4.2f}x) | zero-copy+exact=OK", flush=True)
            _verify_ag_every_iter(torch, dist, comm, shape, dt, rank, 4, max(10, v_iters // 2), args.jitter, f"TP4 AG {lbl}")
        _graph_stress_ag(torch, dist, comm, (1, 50256), torch.bfloat16, rank, 4, replays, args.jitter, "TP4 AG 100KB bf16")
        if comm._use_bar1_ag:
            _graph_stress_ag(torch, dist, comm, (1, 509440), torch.bfloat16, rank, 4, replays, args.jitter, "TP4 AG 995KB bf16")
            _graph_stress_ag(torch, dist, comm, (1, 521728), torch.float32, rank, 4, max(50, replays // 2), args.jitter, "TP4 AG 1.99MB fp32")
            _graph_stress_ag(torch, dist, comm, (4, 521728), torch.bfloat16, rank, 4, max(40, replays // 5), args.jitter, "TP4 AG 3.98MB bf16")
            _graph_stress_ag(torch, dist, comm, (4, 521728), torch.float32, rank, 4, max(20, replays // 10), args.jitter, "TP4 AG 7.96MB fp32")

        if not comm._use_bar1_only:
            _check_tp4_h5120_ce_interleaved(torch, dist, comm, rank, max(16, v_iters // 2), args.jitter)

        if not args.skip_negative:
            _check_negative_guards(torch, comm, rank, 4, "tp4")
        if not args.skip_contention:
            _check_occupancy_contention(torch, dist, comm, rank, 4, "TP4-HIERAR")
        if rank == 0:
            print("\nTP4-HIERAR v4 VERIFICATION: ALL PASS!", flush=True)
    finally:
        comm.close()
        dist.destroy_process_group()


def worker_pair_hier(rank, world_size: int, args):
    import torch
    import torch.distributed as dist

    _setup_worker_env(args)
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", rank=rank, world_size=world_size)
    g = dist.new_group(list(range(world_size)), backend="gloo")
    from frieza.comm import TPPairHierComm

    comm = TPPairHierComm(g, rank, world_size, torch.device(f"cuda:{rank}"))
    try:
        if rank == 0:
            print(
                f"TP{world_size}-PAIR-HIER v1 initialized | device={torch.cuda.get_device_name(rank)} "
                f"| jitter={args.jitter} | full P2P={comm.has_full_p2p} | pair01 NVLink={comm.pair_is_nvlink} "
                f"| blocks(sm/lg)={comm.blocks_sm}/{comm.blocks_lg}",
                flush=True,
            )
        assert comm.has_full_p2p, f"Expected full intra-pair + cross-pair P2P across {world_size} GPUs."

        if not args.skip_bench:
            if rank == 0:
                print(f"\n--- TP{world_size} AllReduce (NCCL vs TP{world_size}-PAIR-HIER v1) ---", flush=True)
            for lbl, shape, iters in [
                ("36KB", (8, 2304), 100),
                ("72KB", (16, 2304), 100),
                ("144KB", (32, 2304), 100),
                ("256KB", (56, 2304), 80),
                ("512KB", (112, 2304), 60),
                ("1.0MB", (228, 2304), 50),
                ("2.0MB", (455, 2304), 40),
            ]:
                torch.manual_seed(200 + rank)
                x = torch.randn(shape, dtype=torch.bfloat16, device="cuda") * 0.25
                ref = x.float().clone()
                dist.all_reduce(ref)
                nccl_t = x.clone()
                us_nccl, _ = bench(torch, dist, lambda: dist.all_reduce(nccl_t), iters=iters)
                if not comm.eligible_ar(x):
                    if rank == 0:
                        print(f"  [{lbl:6s}] NCCL={us_nccl:8.1f} us -> fallback to NCCL", flush=True)
                    continue
                us_ours, out = bench(torch, dist, lambda: comm.all_reduce(x), iters=iters)
                err = (out.float() - ref).abs().max().item()
                _assert_all_ranks_exact(torch, dist, out, world_size, f"TP{world_size} AR {lbl}")
                assert err <= 0.05
                if rank == 0:
                    print(f"  [{lbl:6s}] NCCL={us_nccl:8.1f} us -> TP{world_size}-BAR1={us_ours:7.1f} us ({us_nccl/us_ours:4.2f}x) | err={err:.4f} | {world_size}-rank exact=OK", flush=True)

        v_iters = _effective_verify_iters(args)
        _verify_ar_every_iter(torch, dist, comm, (8, 2304), torch.bfloat16, rank, world_size, v_iters, args.jitter, f"TP{world_size} 36KB bf16")
        _verify_ar_every_iter(torch, dist, comm, (8, 2304), torch.float16, rank, world_size, v_iters, args.jitter, f"TP{world_size} 36KB fp16")
        _verify_ar_every_iter(torch, dist, comm, (112, 2304), torch.float16, rank, world_size, max(10, v_iters // 3), args.jitter, f"TP{world_size} 512KB fp16")
        _check_special_values(torch, dist, comm, rank, world_size, f"TP{world_size}-PAIR-HIER")
        if not args.skip_boundaries:
            _check_boundary_sizes(torch, dist, comm, rank, world_size, args.jitter, f"TP{world_size}-PAIR-HIER")

        replays = args.graph_replays
        _graph_stress_ar(torch, dist, comm, (8, 2304), torch.bfloat16, rank, world_size, replays, args.jitter, f"TP{world_size} 36KB bf16")
        _graph_stress_ar(torch, dist, comm, (455, 2304), torch.bfloat16, rank, world_size, max(20, replays // 5), args.jitter, f"TP{world_size} 2MB lg")

        if not args.skip_negative:
            _check_negative_guards(torch, comm, rank, world_size, f"tp{world_size}")
        if not args.skip_contention:
            _check_occupancy_contention(torch, dist, comm, rank, world_size, f"TP{world_size}-PAIR-HIER")
        if rank == 0:
            print(f"\nTP{world_size}-PAIR-HIER v1 VERIFICATION: ALL PASS!", flush=True)
    finally:
        comm.close()
        dist.destroy_process_group()


def worker_tp2(rank, args):
    import torch
    import torch.distributed as dist

    _setup_worker_env(args)
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", rank=rank, world_size=2)
    g = dist.new_group([0, 1], backend="gloo")
    from frieza.comm import TP2NVLinkComm

    comm = TP2NVLinkComm(g, rank, torch.device(f"cuda:{rank}"))
    try:
        if rank == 0:
            print(
                f"TP2-NVLink4 v2 initialized | device={torch.cuda.get_device_name(rank)} "
                f"| jitter={args.jitter} | NVLink P2P={comm.has_p2p} "
                f"| blocks(ar_sm/lg,ag_sm/lg)={comm.blocks_ar_sm}/{comm.blocks_ar_lg},{comm.blocks_ag_sm}/{comm.blocks_ag_lg}",
                flush=True,
            )
        assert comm.has_p2p, "Expected NVLink P2P between ranks 0 and 1! Use --mode tp2-pcie for non-NVLink rigs."

        if not args.skip_bench:
            if rank == 0:
                print("\n--- TP2 AllReduce (NCCL vs TP2-NVLink4 v2) ---", flush=True)
            for lbl, shape, iters in [
                ("36KB", (8, 2304), 150),
                ("144KB", (32, 2304), 150),
                ("18.8MB", (4096, 2304), 30),
                ("37.7MB", (8192, 2304), 20),
            ]:
                torch.manual_seed(10 + rank)
                x = torch.randn(shape, dtype=torch.bfloat16, device="cuda") * 0.25
                ref = x.float().clone()
                dist.all_reduce(ref)
                nccl_t = x.clone()
                us_nccl, _ = bench(torch, dist, lambda: dist.all_reduce(nccl_t), iters=iters)
                us_ours, out = bench(torch, dist, lambda: comm.all_reduce(x), iters=iters)
                err = (out.float() - ref).abs().max().item()
                _assert_all_ranks_exact(torch, dist, out, 2, f"TP2 AR {lbl}")
                assert err <= 0.05
                if rank == 0:
                    print(f"  [{lbl:6s}] NCCL={us_nccl:7.1f} us -> TP2-NVLink={us_ours:6.1f} us ({us_nccl/us_ours:4.2f}x) | err={err:.4f} | 2-rank exact=OK", flush=True)

        v_iters = _effective_verify_iters(args)
        _verify_ar_every_iter(torch, dist, comm, (8, 2304), torch.bfloat16, rank, 2, v_iters, args.jitter, "TP2 36KB bf16")
        _verify_ar_every_iter(torch, dist, comm, (8, 2304), torch.float16, rank, 2, v_iters, args.jitter, "TP2 36KB fp16")
        _verify_ar_every_iter(torch, dist, comm, (4096, 2304), torch.float16, rank, 2, max(8, v_iters // 5), args.jitter, "TP2 18.8MB fp16")
        _check_special_values(torch, dist, comm, rank, 2, "TP2-NVLink4")
        if not args.skip_boundaries:
            _check_boundary_sizes(torch, dist, comm, rank, 2, args.jitter, "TP2-NVLink4")

        replays = args.graph_replays
        _graph_stress_ar(torch, dist, comm, (8, 2304), torch.bfloat16, rank, 2, replays, args.jitter, "TP2 36KB bf16")
        _graph_stress_ar(torch, dist, comm, (8, 2304), torch.float16, rank, 2, replays, args.jitter, "TP2 36KB fp16")
        _graph_stress_ar(torch, dist, comm, (4551, 2304), torch.bfloat16, rank, 2, max(10, replays // 20), args.jitter, "TP2 20MB large_ar")

        if rank == 0:
            print("\n--- TP2 AllGather (NCCL vs TP2-NVLink4 v2) ---", flush=True)
        for lbl, shape, dt in [
            ("200KB_bf16", (1, 100512), torch.bfloat16),
            ("200KB_fp16", (1, 100512), torch.float16),
            ("3.22MB_fp32", (8, 100512), torch.float32),
        ]:
            torch.manual_seed(50 + rank)
            x = torch.randn(shape, dtype=dt, device="cuda")
            rl = [torch.empty_like(x) for _ in range(2)]
            dist.all_gather(rl, x)
            ref = torch.stack(rl, dim=0)
            if not args.skip_bench:
                nccl_out = torch.empty((2 * shape[0], shape[1]), dtype=dt, device="cuda")
                us_nccl, _ = bench(torch, dist, lambda: dist.all_gather_into_tensor(nccl_out, x), iters=80)
                ag_buf = torch.empty((2,) + tuple(x.shape), dtype=dt, device="cuda")
                us_ours, out = bench(torch, dist, lambda: comm.all_gather(x, out=ag_buf), iters=80)
                assert out.data_ptr() == ag_buf.data_ptr()
                assert _tensor_exact_equal(torch, out, ref)
                if rank == 0:
                    print(f"  [{lbl:11s}] NCCL={us_nccl:7.1f} us -> TP2-NVLink={us_ours:6.1f} us ({us_nccl/us_ours:4.2f}x) | zero-copy+exact=OK", flush=True)
            _verify_ag_every_iter(torch, dist, comm, shape, dt, rank, 2, max(10, v_iters // 2), args.jitter, f"TP2 AG {lbl}")

        _graph_stress_ag(torch, dist, comm, (1, 100512), torch.bfloat16, rank, 2, replays, args.jitter, "TP2 AG 200KB bf16")
        _graph_stress_ag(torch, dist, comm, (8, 100512), torch.float32, rank, 2, max(15, replays // 10), args.jitter, "TP2 AG 3.22MB fp32")

        if not args.skip_negative:
            _check_negative_guards(torch, comm, rank, 2, "tp2")
        if not args.skip_contention:
            _check_occupancy_contention(torch, dist, comm, rank, 2, "TP2-NVLink4")
        if rank == 0:
            print("\nTP2-NVLINK v2 VERIFICATION: ALL PASS!", flush=True)
    finally:
        comm.close()
        dist.destroy_process_group()


def worker_pcie(rank, world_size: int, args):
    import torch
    import torch.distributed as dist

    _setup_worker_env(args)
    os.environ["NCCL_IB_DISABLE"] = "1"
    if args.force_no_p2p:
        os.environ["NCCL_P2P_DISABLE"] = "1"
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", rank=rank, world_size=world_size)
    g = dist.new_group(list(range(world_size)), backend="gloo")
    from frieza.comm import PCIeCEComm

    comm = PCIeCEComm(g, rank, world_size, torch.device(f"cuda:{rank}"))
    mode_lbl = f"tp{world_size}-pcie"
    try:
        if rank == 0:
            p2p_lbl = "NCCL_P2P_DISABLE=1 (simulated non-NVLink)" if args.force_no_p2p else "stock NCCL"
            print(
                f"PCIe-CE v2 (TP{world_size}, ZERO NVLink/P2P) | device={torch.cuda.get_device_name(rank)} "
                f"| jitter={args.jitter} | baseline={p2p_lbl} | blocks(ar/ag)={comm.blocks_ar_sm}/{comm.blocks_ag_sm}",
                flush=True,
            )

        if not args.skip_bench:
            if rank == 0:
                print(f"\n--- TP{world_size} Pure-PCIe AllReduce ---", flush=True)
            for lbl, shape, iters in [
                ("36KB", (8, 2304), 150),
                ("72KB", (16, 2304), 150),
                ("144KB", (32, 2304), 120),
                ("512KB", (112, 2304), 80),
                ("2.0MB", (455, 2304), 50),
                ("18.8MB", (4096, 2304), 25),
                ("37.7MB", (8192, 2304), 15),
            ]:
                torch.manual_seed(100 + rank)
                x = torch.randn(shape, dtype=torch.bfloat16, device="cuda") * 0.25
                ref = x.float().clone()
                dist.all_reduce(ref)
                nccl_t = x.clone()
                us_nccl, _ = bench(torch, dist, lambda: dist.all_reduce(nccl_t), iters=iters)
                us_ours, out = bench(torch, dist, lambda: comm.all_reduce(x), iters=iters)
                err = (out.float() - ref).abs().max().item()
                _assert_all_ranks_exact(torch, dist, out, world_size, f"PCIe AR {lbl}")
                assert err <= 0.05
                if rank == 0:
                    print(f"  [{lbl:6s}] NCCL={us_nccl:8.1f} us -> PCIe-CE={us_ours:7.1f} us ({us_nccl/us_ours:4.2f}x) | err={err:.4f} | {world_size}-rank exact=OK", flush=True)

        v_iters = _effective_verify_iters(args)
        _verify_ar_every_iter(torch, dist, comm, (8, 2304), torch.bfloat16, rank, world_size, v_iters, args.jitter, f"PCIe-TP{world_size} 36KB bf16")
        _verify_ar_every_iter(torch, dist, comm, (8, 2304), torch.float16, rank, world_size, v_iters, args.jitter, f"PCIe-TP{world_size} 36KB fp16")
        _verify_ar_every_iter(torch, dist, comm, (455, 2304), torch.float16, rank, world_size, max(10, v_iters // 4), args.jitter, f"PCIe-TP{world_size} 2MB fp16")
        _check_special_values(torch, dist, comm, rank, world_size, f"PCIe-CE-TP{world_size}")
        if not args.skip_boundaries:
            _check_boundary_sizes(torch, dist, comm, rank, world_size, args.jitter, f"PCIe-CE-TP{world_size}")

        replays = args.graph_replays
        _graph_stress_ar(torch, dist, comm, (8, 2304), torch.bfloat16, rank, world_size, replays, args.jitter, f"PCIe-TP{world_size} 36KB bf16")
        _graph_stress_ar(torch, dist, comm, (8, 2304), torch.float16, rank, world_size, replays, args.jitter, f"PCIe-TP{world_size} 36KB fp16")
        _graph_stress_ag(torch, dist, comm, (1, 50256), torch.bfloat16, rank, world_size, replays, args.jitter, f"PCIe-TP{world_size} AG 100KB bf16")

        if rank == 0:
            print(f"\n--- TP{world_size} Pure-PCIe AllGather ---", flush=True)
        ag_cases = (
            [("200KB_bf16", (1, 100512), torch.bfloat16, 100), ("200KB_fp16", (1, 100512), torch.float16, 80), ("3.22MB_fp32", (8, 100512), torch.float32, 50), ("12.9MB_fp32", (32, 100512), torch.float32, 25)]
            if world_size == 2
            else [("100KB_bf16", (1, 50256), torch.bfloat16, 100), ("100KB_fp16", (1, 50256), torch.float16, 80), ("1.61MB_fp32", (8, 50256), torch.float32, 50), ("6.43MB_fp32", (32, 50256), torch.float32, 25)]
        )
        for lbl, shape, dt, iters in ag_cases:
            torch.manual_seed(300 + rank)
            x = torch.randn(shape, dtype=dt, device="cuda")
            rl = [torch.empty_like(x) for _ in range(world_size)]
            dist.all_gather(rl, x)
            ref = torch.stack(rl, dim=0)
            if not args.skip_bench:
                nccl_out = torch.empty((world_size * shape[0], shape[1]), dtype=dt, device="cuda")
                us_nccl, _ = bench(torch, dist, lambda: dist.all_gather_into_tensor(nccl_out, x), iters=iters)
                ag_buf = torch.empty((world_size,) + tuple(x.shape), dtype=dt, device="cuda")
                us_ours, out = bench(torch, dist, lambda: comm.all_gather(x, out=ag_buf), iters=iters)
                assert out.data_ptr() == ag_buf.data_ptr()
                assert _tensor_exact_equal(torch, out, ref)
                if rank == 0:
                    print(f"  [{lbl:11s}] NCCL={us_nccl:8.1f} us -> PCIe-CE={us_ours:7.1f} us ({us_nccl/us_ours:4.2f}x) | zero-copy+exact=OK", flush=True)
            _verify_ag_every_iter(torch, dist, comm, shape, dt, rank, world_size, max(10, v_iters // 3), args.jitter, f"PCIe AG {lbl}")

        if not args.skip_negative:
            _check_negative_guards(torch, comm, rank, world_size, mode_lbl)
        if not args.skip_contention:
            _check_occupancy_contention(torch, dist, comm, rank, world_size, f"PCIe-CE-TP{world_size}")
        if rank == 0:
            print(f"\nPCIe-CE v2 (TP{world_size}) VERIFICATION: ALL PASS!", flush=True)
    finally:
        comm.close()
        dist.destroy_process_group()


def main(argv: list[str] | None = None) -> int:
    import torch.multiprocessing as mp

    args = build_parser().parse_args(argv)
    if args.jitter:
        os.environ["FRIEZA_TEST_JITTER"] = "1"
    if args.tp4_shm:
        os.environ["VLLM_TP4_BAR1"] = "0"
        os.environ["VLLM_TP4_AG_FORCE"] = "1"
    if args.mode == "tp8":
        mp.spawn(worker_pair_hier, args=(8, args), nprocs=8)
    elif args.mode == "tp6":
        mp.spawn(worker_pair_hier, args=(6, args), nprocs=6)
    elif args.mode == "tp4":
        mp.spawn(worker_tp4, args=(args,), nprocs=4)
    elif args.mode == "tp2":
        mp.spawn(worker_tp2, args=(args,), nprocs=2)
    elif args.mode == "tp4-pcie":
        mp.spawn(worker_pcie, args=(4, args), nprocs=4)
    else:
        mp.spawn(worker_pcie, args=(2, args), nprocs=2)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
