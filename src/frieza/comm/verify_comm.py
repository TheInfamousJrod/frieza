#!/usr/bin/env python3
"""Standalone correctness, CUDA-Graph replay, and latency benchmark vs NCCL for vllm-nvlink-pair-comm.

Usage:
  # On a 4-GPU 2xNVLink-pair node (pairs (0,1) and (2,3) in PCI_BUS_ID order):
  CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0,5,7,8 python3 verify_comm.py --mode tp4

  # On a 2-GPU NVLink pair:
  CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1,6 python3 verify_comm.py --mode tp2

  # On a 6-GPU 3xNVLink-pair node with BAR1-P2P (pairs (0,1), (2,3), (4,5) in PCI_BUS_ID order):
  CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0,5,1,6,7,8 python3 verify_comm.py --mode tp6

  # On ANY non-NVLink PCIe workstation (RTX 3090 / 4090 / 5090, zero NVLink/P2P):
  CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0,1 python3 verify_comm.py --mode tp2-pcie
  CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0,1,2,3 python3 verify_comm.py --mode tp4-pcie
"""
import argparse
import os
import sys
from pathlib import Path
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


def bench(fn, iters=100, warmup=15):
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


def _check_subnormal(comm, rank, world_size, label):
    sub_val = torch.tensor(1e-40, dtype=torch.float32, device="cuda")
    sx = torch.zeros(16, dtype=torch.float32, device="cuda")
    if rank == 0:
        sx[0] = sub_val
    so = comm.all_reduce(sx)
    torch.cuda.synchronize()
    assert torch.equal(so[0], sub_val), f"{label} FP32 subnormal lost: got {so[0].item()!r}, expected {sub_val.item()!r}"
    if rank == 0:
        print(f"  FP32 subnormal (1e-40) preservation: PASS", flush=True)


def worker_tp4(rank, port):
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", rank=rank, world_size=4)
    g = dist.new_group([0, 1, 2, 3], backend="gloo")
    from frieza.comm import TP4HierAllReduce

    comm = TP4HierAllReduce(g, rank, torch.device(f"cuda:{rank}"))
    if rank == 0:
        print(
            f"TP4-HIERAR v4 initialized | device={torch.cuda.get_device_name(rank)} "
            f"| intra-pair NVLink P2P={comm.has_pair_p2p} | cross-pair BAR1-P2P={comm.has_cross_p2p}",
            flush=True,
        )
    assert comm.has_pair_p2p, "Expected NVLink P2P between ranks (0<->1) and (2<->3). Reorder CUDA_VISIBLE_DEVICES (with CUDA_DEVICE_ORDER=PCI_BUS_ID), or use --mode tp4-pcie for non-NVLink rigs!"

    if rank == 0:
        print("\n--- TP4 AllReduce (NCCL vs TP4-HIERAR v4) ---", flush=True)
    for lbl, shape, iters in [
        ("36KB", (8, 2304), 120),
        ("72KB", (16, 2304), 120),
        ("144KB", (32, 2304), 120),
        ("256KB", (56, 2304), 100),
        ("512KB", (112, 2304), 80),
        ("1.0MB", (228, 2304), 60),
        ("2.0MB", (456, 2304), 50),
        ("4.0MB", (912, 2304), 35),
        ("8.0MB", (1824, 2304), 25),
        ("18.8MB", (4096, 2304), 25),
        ("37.7MB", (8192, 2304), 15),
    ]:
        torch.manual_seed(100 + rank)
        x = torch.randn(shape, dtype=torch.bfloat16, device="cuda") * 0.25
        ref = x.float().clone()
        dist.all_reduce(ref)
        nccl_t = x.clone()
        us_nccl, _ = bench(lambda: dist.all_reduce(nccl_t), iters=iters)
        if not comm.eligible_ar(x):
            if rank == 0:
                print(f"  [{lbl:6s}] NCCL={us_nccl:8.1f} us -> fallback to NCCL (above direct/BAR1 cap)", flush=True)
            continue
        us_ours, out = bench(lambda: comm.all_reduce(x), iters=iters)
        err = (out.float() - ref).abs().max().item()
        gs = [torch.empty_like(out) for _ in range(4)]
        dist.all_gather(gs, out)
        exact = all(torch.equal(gs[0], t) for t in gs[1:])
        assert exact and err <= 0.05, f"TP4 AR {lbl} failed: exact={exact}, err={err}"
        if rank == 0:
            print(f"  [{lbl:6s}] NCCL={us_nccl:8.1f} us -> TP4-HIERAR={us_ours:7.1f} us ({us_nccl/us_ours:4.2f}x) | err={err:.4f} | 4-rank bit-exact=OK", flush=True)

    _check_subnormal(comm, rank, 4, "TP4-HIERAR")

    gx = torch.randn((8, 2304), dtype=torch.bfloat16, device="cuda") * 0.25
    for _ in range(3):
        go = comm.all_reduce(gx)
    torch.cuda.synchronize()
    cg = torch.cuda.CUDAGraph()
    with torch.cuda.graph(cg):
        go = comm.all_reduce(gx)
    for _ in range(5):
        gx.copy_(torch.randn_like(gx) * 0.25)
        gr = gx.float().clone()
        dist.all_reduce(gr)
        cg.replay()
        torch.cuda.synchronize()
        assert (go.float() - gr).abs().max().item() <= 0.05
    if rank == 0:
        print("  CUDA Graph 5/5 replays: PASS", flush=True)
        print("\n--- TP4 AllGather (NCCL vs TP4-HIERAR v4) ---", flush=True)

    for lbl, shape, dt in [
        ("100KB_bf16", (1, 50256), torch.bfloat16),
        ("1.61MB_fp32", (8, 50256), torch.float32),
        ("6.43MB_fp32", (32, 50256), torch.float32),
    ]:
        torch.manual_seed(300 + rank)
        x = torch.randn(shape, dtype=dt, device="cuda")
        rl = [torch.empty_like(x) for _ in range(4)]
        dist.all_gather(rl, x)
        ref = torch.stack(rl, dim=0)
        nccl_out = torch.empty((4 * shape[0], shape[1]), dtype=dt, device="cuda")
        us_nccl, _ = bench(lambda: dist.all_gather_into_tensor(nccl_out, x), iters=50)
        if not comm.eligible_ag(x):
            if rank == 0:
                print(f"  [{lbl:11s}] NCCL={us_nccl:7.1f} us -> bypassed to NCCL_P2P_LEVEL=SYS (BAR1-P2P active; set VLLM_TP4_AG_FORCE=1 to override)", flush=True)
            continue
        ag_buf = torch.empty((4,) + tuple(x.shape), dtype=dt, device="cuda")
        us_ours, out = bench(lambda: comm.all_gather(x, out=ag_buf), iters=50)
        assert out.data_ptr() == ag_buf.data_ptr(), f"TP4 AG {lbl} did not write zero-copy into out="
        assert torch.equal(out, ref), f"TP4 AG {lbl} mismatch!"
        if rank == 0:
            print(f"  [{lbl:11s}] NCCL={us_nccl:7.1f} us -> TP4-HIERAR={us_ours:7.1f} us ({us_nccl/us_ours:4.2f}x) | zero-copy+bit-exact=OK", flush=True)

    if rank == 0:
        print("\nTP4-HIERAR v4 VERIFICATION: ALL PASS!", flush=True)
    dist.destroy_process_group()


def worker_tp6(rank, port):
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", rank=rank, world_size=6)
    g = dist.new_group(list(range(6)), backend="gloo")
    from frieza.comm import TPPairHierComm

    comm = TPPairHierComm(g, rank, 6, torch.device(f"cuda:{rank}"))
    if rank == 0:
        print(
            f"TP6-PAIR-HIER v1 initialized | device={torch.cuda.get_device_name(rank)} "
            f"| full P2P={comm.has_full_p2p} | pair01 NVLink={comm.pair_is_nvlink}",
            flush=True,
        )
    assert comm.has_full_p2p, "Expected full intra-pair + cross-pair P2P across 6 GPUs (NCCL_P2P_LEVEL=SYS)."

    if rank == 0:
        print("\n--- TP6 AllReduce (NCCL vs TP6-PAIR-HIER v1) ---", flush=True)
    for lbl, shape, iters in [
        ("36KB", (8, 2304), 100),
        ("72KB", (16, 2304), 100),
        ("144KB", (32, 2304), 100),
        ("256KB", (56, 2304), 80),
        ("512KB", (112, 2304), 60),
        ("1.0MB", (228, 2304), 50),
        ("2.0MB", (456, 2304), 40),
    ]:
        torch.manual_seed(200 + rank)
        x = torch.randn(shape, dtype=torch.bfloat16, device="cuda") * 0.25
        ref = x.float().clone()
        dist.all_reduce(ref)
        nccl_t = x.clone()
        us_nccl, _ = bench(lambda: dist.all_reduce(nccl_t), iters=iters)
        if not comm.eligible_ar(x):
            if rank == 0:
                print(f"  [{lbl:6s}] NCCL={us_nccl:8.1f} us -> fallback to NCCL (above TP6 max_bytes={comm.max_bytes})", flush=True)
            continue
        us_ours, out = bench(lambda: comm.all_reduce(x), iters=iters)
        err = (out.float() - ref).abs().max().item()
        gs = [torch.empty_like(out) for _ in range(6)]
        dist.all_gather(gs, out)
        exact = all(torch.equal(gs[0], t) for t in gs[1:])
        assert exact and err <= 0.05, f"TP6 AR {lbl} failed: exact={exact}, err={err}"
        if rank == 0:
            print(f"  [{lbl:6s}] NCCL={us_nccl:8.1f} us -> TP6-BAR1={us_ours:7.1f} us ({us_nccl/us_ours:4.2f}x) | err={err:.4f} | 6-rank bit-exact=OK", flush=True)

    _check_subnormal(comm, rank, 6, "TP6-PAIR-HIER")

    gx = torch.randn((8, 2304), dtype=torch.bfloat16, device="cuda") * 0.25
    for _ in range(3):
        go = comm.all_reduce(gx)
    torch.cuda.synchronize()
    cg = torch.cuda.CUDAGraph()
    with torch.cuda.graph(cg):
        go = comm.all_reduce(gx)
    for _ in range(5):
        gx.copy_(torch.randn_like(gx) * 0.25)
        gr = gx.float().clone()
        dist.all_reduce(gr)
        cg.replay()
        torch.cuda.synchronize()
        assert (go.float() - gr).abs().max().item() <= 0.05
    if rank == 0:
        print("  CUDA Graph 5/5 replays: PASS", flush=True)
        print("\nTP6-PAIR-HIER v1 VERIFICATION: ALL PASS!", flush=True)
    dist.destroy_process_group()


def worker_tp2(rank, port):
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", rank=rank, world_size=2)
    g = dist.new_group([0, 1], backend="gloo")
    from frieza.comm import TP2NVLinkComm

    comm = TP2NVLinkComm(g, rank, torch.device(f"cuda:{rank}"))
    if rank == 0:
        print(f"TP2-NVLink4 v2 initialized | device={torch.cuda.get_device_name(rank)} | NVLink P2P={comm.has_p2p}", flush=True)
    assert comm.has_p2p, "Expected NVLink P2P between ranks 0 and 1! Use --mode tp2-pcie for non-NVLink rigs."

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
        us_nccl, _ = bench(lambda: dist.all_reduce(nccl_t), iters=iters)
        us_ours, out = bench(lambda: comm.all_reduce(x), iters=iters)
        err = (out.float() - ref).abs().max().item()
        gs = [torch.empty_like(out) for _ in range(2)]
        dist.all_gather(gs, out)
        assert torch.equal(gs[0], gs[1]) and err <= 0.05
        if rank == 0:
            print(f"  [{lbl:6s}] NCCL={us_nccl:7.1f} us -> TP2-NVLink={us_ours:6.1f} us ({us_nccl/us_ours:4.2f}x) | err={err:.4f} | 2-rank bit-exact=OK", flush=True)

    _check_subnormal(comm, rank, 2, "TP2-NVLink4")

    gx = torch.randn((8, 2304), dtype=torch.bfloat16, device="cuda") * 0.25
    for _ in range(3):
        go = comm.all_reduce(gx)
    torch.cuda.synchronize()
    cg = torch.cuda.CUDAGraph()
    with torch.cuda.graph(cg):
        go = comm.all_reduce(gx)
    for _ in range(5):
        gx.copy_(torch.randn_like(gx) * 0.25)
        gr = gx.float().clone()
        dist.all_reduce(gr)
        cg.replay()
        torch.cuda.synchronize()
        assert (go.float() - gr).abs().max().item() <= 0.05
    if rank == 0:
        print("  CUDA Graph 5/5 replays: PASS", flush=True)
        print("\n--- TP2 AllGather (NCCL vs TP2-NVLink4 v1) ---", flush=True)

    for lbl, shape, dt in [
        ("200KB_bf16", (1, 100512), torch.bfloat16),
        ("3.22MB_fp32", (8, 100512), torch.float32),
    ]:
        torch.manual_seed(50 + rank)
        x = torch.randn(shape, dtype=dt, device="cuda")
        rl = [torch.empty_like(x) for _ in range(2)]
        dist.all_gather(rl, x)
        ref = torch.stack(rl, dim=0)
        nccl_out = torch.empty((2 * shape[0], shape[1]), dtype=dt, device="cuda")
        us_nccl, _ = bench(lambda: dist.all_gather_into_tensor(nccl_out, x), iters=80)
        ag_buf = torch.empty((2,) + tuple(x.shape), dtype=dt, device="cuda")
        us_ours, out = bench(lambda: comm.all_gather(x, out=ag_buf), iters=80)
        assert out.data_ptr() == ag_buf.data_ptr(), f"TP2 AG {lbl} did not write zero-copy into out="
        assert torch.equal(out, ref)
        if rank == 0:
            print(f"  [{lbl:11s}] NCCL={us_nccl:7.1f} us -> TP2-NVLink={us_ours:6.1f} us ({us_nccl/us_ours:4.2f}x) | zero-copy+bit-exact=OK", flush=True)

    if rank == 0:
        print("\nTP2-NVLINK v2 VERIFICATION: ALL PASS!", flush=True)
    dist.destroy_process_group()


def worker_pcie(rank, world_size, port, force_no_p2p):
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    os.environ["NCCL_IB_DISABLE"] = "1"
    if force_no_p2p:
        os.environ["NCCL_P2P_DISABLE"] = "1"
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", rank=rank, world_size=world_size)
    g = dist.new_group(list(range(world_size)), backend="gloo")
    from frieza.comm import PCIeCEComm

    comm = PCIeCEComm(g, rank, world_size, torch.device(f"cuda:{rank}"))
    if rank == 0:
        p2p_lbl = "NCCL_P2P_DISABLE=1 (simulated non-NVLink)" if force_no_p2p else "stock NCCL"
        print(f"PCIe-CE v2 (TP{world_size}, ZERO NVLink/P2P) | device={torch.cuda.get_device_name(rank)} | baseline={p2p_lbl}", flush=True)
        print(f"\n--- TP{world_size} Pure-PCIe AllReduce ({p2p_lbl} vs PCIe-CE v2) ---", flush=True)

    for lbl, shape, iters in [
        ("36KB", (8, 2304), 150),
        ("72KB", (16, 2304), 150),
        ("144KB", (32, 2304), 120),
        ("512KB", (112, 2304), 80),
        ("2.0MB", (456, 2304), 50),
        ("18.8MB", (4096, 2304), 25),
        ("37.7MB", (8192, 2304), 15),
    ]:
        torch.manual_seed(100 + rank)
        x = torch.randn(shape, dtype=torch.bfloat16, device="cuda") * 0.25
        ref = x.float().clone()
        dist.all_reduce(ref)
        nccl_t = x.clone()
        us_nccl, _ = bench(lambda: dist.all_reduce(nccl_t), iters=iters)
        us_ours, out = bench(lambda: comm.all_reduce(x), iters=iters)
        err = (out.float() - ref).abs().max().item()
        gs = [torch.empty_like(out) for _ in range(world_size)]
        dist.all_gather(gs, out)
        exact = all(torch.equal(gs[0], t) for t in gs[1:])
        assert exact and err <= 0.05, f"PCIe AR {lbl} failed: exact={exact}, err={err}"
        if rank == 0:
            print(f"  [{lbl:6s}] NCCL={us_nccl:8.1f} us -> PCIe-CE={us_ours:7.1f} us ({us_nccl/us_ours:4.2f}x) | err={err:.4f} | {world_size}-rank bit-exact=OK", flush=True)

    _check_subnormal(comm, rank, world_size, f"PCIe-CE-TP{world_size}")

    # CUDA-Graph 5/5 replay verification (AR + AG)
    gx = torch.randn((8, 2304), dtype=torch.bfloat16, device="cuda") * 0.25
    for _ in range(3):
        go = comm.all_reduce(gx)
    torch.cuda.synchronize()
    cg = torch.cuda.CUDAGraph()
    with torch.cuda.graph(cg):
        go = comm.all_reduce(gx)
    for _ in range(5):
        gx.copy_(torch.randn_like(gx) * 0.25)
        gr = gx.float().clone()
        dist.all_reduce(gr)
        cg.replay()
        torch.cuda.synchronize()
        assert (go.float() - gr).abs().max().item() <= 0.05

    agx = torch.randn((1, 50256), dtype=torch.bfloat16, device="cuda")
    for _ in range(3):
        ago = comm.all_gather(agx)
    torch.cuda.synchronize()
    cg_ag = torch.cuda.CUDAGraph()
    with torch.cuda.graph(cg_ag):
        ago = comm.all_gather(agx)
    for _ in range(5):
        agx.copy_(torch.randn_like(agx))
        rl = [torch.empty_like(agx) for _ in range(world_size)]
        dist.all_gather(rl, agx)
        cg_ag.replay()
        torch.cuda.synchronize()
        assert torch.equal(ago, torch.stack(rl, dim=0))

    if rank == 0:
        print("  CUDA Graph 5/5 replays (AR 36KB + AG 100KB): PASS", flush=True)
        print(f"\n--- TP{world_size} Pure-PCIe AllGather (vs PCIe-CE v1) ---", flush=True)

    ag_cases = (
        [("200KB_bf16", (1, 100512), torch.bfloat16, 100), ("3.22MB_fp32", (8, 100512), torch.float32, 50), ("12.9MB_fp32", (32, 100512), torch.float32, 25)]
        if world_size == 2
        else [("100KB_bf16", (1, 50256), torch.bfloat16, 100), ("1.61MB_fp32", (8, 50256), torch.float32, 50), ("6.43MB_fp32", (32, 50256), torch.float32, 25)]
    )
    for lbl, shape, dt, iters in ag_cases:
        torch.manual_seed(300 + rank)
        x = torch.randn(shape, dtype=dt, device="cuda")
        rl = [torch.empty_like(x) for _ in range(world_size)]
        dist.all_gather(rl, x)
        ref = torch.stack(rl, dim=0)
        nccl_out = torch.empty((world_size * shape[0], shape[1]), dtype=dt, device="cuda")
        us_nccl, _ = bench(lambda: dist.all_gather_into_tensor(nccl_out, x), iters=iters)
        ag_buf = torch.empty((world_size,) + tuple(x.shape), dtype=dt, device="cuda")
        us_ours, out = bench(lambda: comm.all_gather(x, out=ag_buf), iters=iters)
        assert out.data_ptr() == ag_buf.data_ptr(), f"PCIe AG {lbl} did not write zero-copy into out="
        assert torch.equal(out, ref), f"PCIe AG {lbl} mismatch!"
        if rank == 0:
            print(f"  [{lbl:11s}] NCCL={us_nccl:8.1f} us -> PCIe-CE={us_ours:7.1f} us ({us_nccl/us_ours:4.2f}x) | zero-copy+bit-exact=OK", flush=True)

    if rank == 0:
        print(f"\nPCIe-CE v2 (TP{world_size}) VERIFICATION: ALL PASS!", flush=True)
    dist.destroy_process_group()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["tp6", "tp4", "tp2", "tp4-pcie", "tp2-pcie"], required=True)
    ap.add_argument("--port", type=int, default=29690)
    ap.add_argument("--force-no-p2p", action="store_true", help="Set NCCL_P2P_DISABLE=1 (useful when benchmarking pure-PCIe mode on a machine that has NVLink bridges installed)")
    args = ap.parse_args()
    if args.mode == "tp6":
        mp.spawn(worker_tp6, args=(args.port,), nprocs=6)
    elif args.mode == "tp4":
        mp.spawn(worker_tp4, args=(args.port,), nprocs=4)
    elif args.mode == "tp2":
        mp.spawn(worker_tp2, args=(args.port,), nprocs=2)
    elif args.mode == "tp4-pcie":
        mp.spawn(worker_pcie, args=(4, args.port, args.force_no_p2p), nprocs=4)
    else:
        mp.spawn(worker_pcie, args=(2, args.port, args.force_no_p2p), nprocs=2)
