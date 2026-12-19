"""Optional PyTorch/CUDA stress worker (compute, sparse-MoE VRAM, combined), tune, and bench."""
from __future__ import annotations

import json
import math
import multiprocessing as mp
from pathlib import Path
import time
import traceback
from typing import Any

from frieza.nvml import NVMLClient
from frieza.thermals import query_gpus, read_xid_count

BINNING_PATH = Path.home() / ".config/frieza/binning.json"


def _require_torch():
    try:
        import torch  # type: ignore

        return torch
    except ImportError as ex:
        raise RuntimeError(
            "PyTorch with CUDA is required for `frieza stress`, `frieza tune`, `frieza bench`, and `--standalone` soak. "
            "Run inside your PyTorch/vLLM/SGLang virtualenv or install torch."
        ) from ex


def _gpu_child(dev: int, mode: str, duration: float, q: mp.Queue) -> None:
    res: dict[str, Any] = {"dev": dev, "ok": False, "fail_reason": None}
    try:
        import torch  # type: ignore
        import torch.nn.functional as F  # type: ignore

        torch.cuda.set_device(dev)
        device = torch.device(f"cuda:{dev}")
        torch.backends.cuda.matmul.allow_tf32 = False

        if mode == "compute":
            g = torch.Generator(device=device).manual_seed(1337)
            a_bf = torch.randn((4096, 4096), device=device, dtype=torch.bfloat16, generator=g) * 0.02
            b_bf = torch.randn((4096, 4096), device=device, dtype=torch.bfloat16, generator=g) * 0.02
            q_t = torch.randn((4, 16, 1024, 128), device=device, dtype=torch.bfloat16, generator=g) * 0.2
            k_t = torch.randn((4, 16, 1024, 128), device=device, dtype=torch.bfloat16, generator=g) * 0.2
            v_t = torch.randn((4, 16, 1024, 128), device=device, dtype=torch.bfloat16, generator=g) * 0.2
            flops_iter = 6.0 * (2.0 * 4096**3) + 2.0 * (4.0 * 16.0 * 2.0 * (1024**2) * 128.0)

            for _ in range(2):
                _ = a_bf @ b_bf
            torch.cuda.synchronize(device)
            t0 = time.perf_counter()
            iters = 0
            c_bf = att = None
            while time.perf_counter() < t0 + duration:
                for _ in range(6):
                    c_bf = a_bf @ b_bf
                for _ in range(2):
                    att = F.scaled_dot_product_attention(q_t, k_t, v_t, is_causal=True)
                iters += 1
                if iters % 8 == 0:
                    torch.cuda.synchronize(device)
                    if not (torch.isfinite(c_bf).all() and torch.isfinite(att).all()):
                        res["fail_reason"] = f"NaN/Inf at iter {iters}"
                        q.put(res)
                        return
            torch.cuda.synchronize(device)
            dt = max(1e-6, time.perf_counter() - t0)
            res.update(
                {
                    "ok": True,
                    "iters": iters,
                    "elapsed_s": round(dt, 2),
                    "tflops": round((iters * flops_iter) / (dt * 1e12), 2),
                    "checksum": round(float(c_bf.float().sum().item()), 4),
                }
            )

        elif mode in ("memory", "combined"):
            # Sequential GDDR6X streaming + 256-expert-style sparse random gather stress
            # (catches GDDR6X ECC retries and GSP faults missed by sequential copies alone).
            numel = 128 * 1024 * 1024  # 512 MiB float32 >> L2 cache
            a = torch.arange(numel, device=device, dtype=torch.float32) * 1e-7
            b = torch.empty_like(a)

            n_experts, expert_dim = 256, 2048
            g = torch.Generator(device=device).manual_seed(2026)
            bank = torch.randn((n_experts, expert_dim, 64), device=device, dtype=torch.bfloat16, generator=g) * 0.05
            idx_seq = torch.randint(0, n_experts, (32, 8), device=device, generator=g)
            m1 = torch.randn((4096, 4096), device=device, dtype=torch.bfloat16, generator=g) * 0.02
            m2 = torch.randn((4096, 4096), device=device, dtype=torch.bfloat16, generator=g) * 0.02

            for _ in range(3):
                b.copy_(a)
                _ = bank[idx_seq.view(-1)]
                if mode == "combined":
                    _ = m1 @ m2
            torch.cuda.synchronize(device)

            bws: list[float] = []
            tflops_arr: list[float] = []
            blocks = 0
            t0 = time.perf_counter()
            gemm_out = None
            gather_out = None
            while time.perf_counter() < t0 + duration:
                tb = time.perf_counter()
                for _ in range(10):
                    b.copy_(a)
                torch.cuda.synchronize(device)
                dtb = max(1e-6, time.perf_counter() - tb)
                bws.append((10.0 * 2.0 * numel * 4.0) / (dtb * 1e9))

                for _ in range(12):
                    idx_seq = (idx_seq * 37 + 13) % n_experts
                    gather_out = bank[idx_seq.view(-1)]
                if mode == "combined":
                    tc = time.perf_counter()
                    for _ in range(4):
                        gemm_out = m1 @ m2
                    torch.cuda.synchronize(device)
                    dtc = max(1e-6, time.perf_counter() - tc)
                    tflops_arr.append((4.0 * 2.0 * 4096**3) / (dtc * 1e12))
                else:
                    torch.cuda.synchronize(device)
                blocks += 1

            chk = float(b[:1048576].sum().item())
            if not math.isfinite(chk) or not torch.isfinite(gather_out).all():
                res["fail_reason"] = "Non-finite value detected in memory/sparse-gather stress"
                q.put(res)
                return
            if mode == "combined" and gemm_out is not None and not torch.isfinite(gemm_out).all():
                res["fail_reason"] = "Non-finite value detected in combined GEMM"
                q.put(res)
                return

            bws_s = sorted(bws)
            med_bw = bws_s[len(bws_s) // 2]
            p05 = bws_s[max(0, int(len(bws_s) * 0.05))]
            p95 = bws_s[min(len(bws_s) - 1, int(len(bws_s) * 0.95))]
            spread = 100.0 * (p95 - p05) / max(med_bw, 1e-6)
            res.update(
                {
                    "ok": True,
                    "blocks": blocks,
                    "median_gb_s": round(med_bw, 1),
                    "iqr_spread_pct": round(spread, 2),
                    "checksum": round(chk, 3),
                }
            )
            if tflops_arr:
                tf_s = sorted(tflops_arr)
                res["median_tflops"] = round(tf_s[len(tf_s) // 2], 2)
        else:
            res["fail_reason"] = f"Unknown stress mode: {mode}"
    except Exception as ex:
        res["ok"] = False
        res["fail_reason"] = f"{type(ex).__name__}: {ex}"
        res["traceback"] = traceback.format_exc()[-500:]
    q.put(res)


def run_stress(gpu_ids: tuple[int, ...], mode: str = "combined", duration: float = 15.0) -> dict[str, Any]:
    """Run isolated per-GPU stress workers using CUDA_VISIBLE_DEVICES mapping."""
    torch = _require_torch()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available in this Python environment.")

    xids_before = read_xid_count()
    ctx = mp.get_context("spawn")
    q: mp.Queue = ctx.Queue()
    procs: list[tuple[int, mp.Process]] = []
    # Map visible indices directly when CUDA_VISIBLE_DEVICES is already restricted by caller.
    vis_count = torch.cuda.device_count()
    use_devs = list(range(vis_count)) if not gpu_ids else [d for d in gpu_ids if d < vis_count]
    if not use_devs:
        use_devs = list(range(vis_count))

    for d in use_devs:
        p = ctx.Process(target=_gpu_child, args=(d, mode, duration, q))
        p.start()
        procs.append((d, p))

    results: dict[str, Any] = {}
    deadline = time.perf_counter() + duration + 60.0
    for d, p in procs:
        rem = max(0.5, deadline - time.perf_counter())
        p.join(timeout=rem)
        if p.is_alive():
            p.terminate()
            p.join(timeout=5)
            results[str(d)] = {"dev": d, "ok": False, "fail_reason": "Worker timeout"}

    while not q.empty():
        r = q.get_nowait()
        results[str(r["dev"])] = r

    for d, p in procs:
        if str(d) not in results:
            results[str(d)] = {"dev": d, "ok": False, "fail_reason": f"Worker exited ({p.exitcode})"}

    xids_after = read_xid_count()
    new_xids = (xids_after - xids_before) if (xids_before is not None and xids_after is not None) else 0
    all_ok = all(r.get("ok") for r in results.values()) and new_xids == 0
    return {"mode": mode, "duration_s": duration, "new_xids": new_xids, "ok": all_ok, "gpus": results}


def run_bench(gpu_ids: tuple[int, ...] = ()) -> dict[str, Any]:
    """Measure BF16/FP16-acc32 GEMM TFLOPS, GDDR6X bandwidth, mid-kernel P-state, and P2P matrix."""
    torch = _require_torch()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available in this Python environment.")

    n = torch.cuda.device_count()
    devs = [d for d in gpu_ids if d < n] if gpu_ids else list(range(n))
    if not devs:
        devs = list(range(n))

    xids_before = read_xid_count()
    out: dict[str, Any] = {"gpus": {}, "pcie_dma": {}, "p2p_pairs": []}

    for d in devs:
        torch.cuda.set_device(d)
        dev = torch.device(f"cuda:{d}")
        name = torch.cuda.get_device_name(d)

        # BF16 GEMM (8192^3) verifying Tensor Core unlock (~71 locked vs ~142 unlocked on RTX 3090)
        a = torch.randn((8192, 8192), device=dev, dtype=torch.bfloat16)
        b = torch.randn((8192, 8192), device=dev, dtype=torch.bfloat16)
        for _ in range(5):
            _ = a @ b
        torch.cuda.synchronize(dev)
        s = torch.cuda.Event(enable_timing=True)
        e = torch.cuda.Event(enable_timing=True)
        s.record()
        for _ in range(20):
            _ = a @ b
        e.record()
        torch.cuda.synchronize(dev)
        bf16_ms = s.elapsed_time(e) / 20.0
        bf16_tflops = (2.0 * 8192**3) / (bf16_ms * 1e9)

        # FP16 with FP32 accumulation (sanity check)
        ah = a.half()
        bh = b.half()
        torch.cuda.synchronize(dev)
        s.record()
        for _ in range(20):
            _ = ah @ bh
        e.record()
        torch.cuda.synchronize(dev)
        fp16_ms = s.elapsed_time(e) / 20.0
        fp16_tflops = (2.0 * 8192**3) / (fp16_ms * 1e9)
        del a, b, ah, bh

        # 1 GiB D2D bandwidth + mid-kernel clock sampling
        numel = 256 * 1024 * 1024
        x = torch.empty(numel, device=dev, dtype=torch.float32)
        y = torch.empty_like(x)
        for _ in range(3):
            y.copy_(x)
        torch.cuda.synchronize(dev)
        s.record()
        for _ in range(15):
            y.copy_(x)
        e.record()
        torch.cuda.synchronize(dev)
        d2d_ms = s.elapsed_time(e) / 15.0
        d2d_gbs = (2.0 * numel * 4.0) / (d2d_ms * 1e6)

        # Sample clock during sustained copy matching by PCI bus ID so
        # CUDA_VISIBLE_DEVICES renumbering never queries the wrong physical GPU.
        dev_props = torch.cuda.get_device_properties(d)
        target_bdf = ""
        if hasattr(dev_props, "pci_bus_id"):
            target_bdf = str(dev_props.pci_bus_id).lower()
        all_rows, _ = query_gpus()
        mid_row = {}
        if target_bdf:
            for rr in all_rows:
                if rr.get("pci_bus_id", "").lower().endswith(target_bdf[-7:]):
                    mid_row = rr
                    break
        if not mid_row and d < len(all_rows):
            mid_row = all_rows[d]
        del x, y

        # PCIe H2D / D2H on first GPU
        if d == devs[0]:
            h_buf = torch.empty(64 * 1024 * 1024, dtype=torch.float32, pin_memory=True)
            d_buf = torch.empty(64 * 1024 * 1024, dtype=torch.float32, device=dev)
            d_buf.copy_(h_buf)
            torch.cuda.synchronize(dev)
            s.record()
            for _ in range(5):
                d_buf.copy_(h_buf)
            e.record()
            torch.cuda.synchronize(dev)
            h2d_gbs = (5.0 * h_buf.nbytes) / (s.elapsed_time(e) * 1e6)
            s.record()
            for _ in range(5):
                h_buf.copy_(d_buf)
            e.record()
            torch.cuda.synchronize(dev)
            d2h_gbs = (5.0 * h_buf.nbytes) / (s.elapsed_time(e) * 1e6)
            out["pcie_dma"] = {"h2d_gb_s": round(h2d_gbs, 2), "d2h_gb_s": round(d2h_gbs, 2)}
            del h_buf, d_buf

        out["gpus"][str(d)] = {
            "name": name,
            "bf16_tflops": round(bf16_tflops, 2),
            "fp16_tflops": round(fp16_tflops, 2),
            "d2d_gb_s": round(d2d_gbs, 2),
            "mid_pstate": mid_row.get("pstate"),
            "mid_mem_mhz": mid_row.get("mem_mhz"),
            "core_c": mid_row.get("core_c"),
            "junc_c": mid_row.get("junc_c"),
            "junc_source": mid_row.get("junc_source"),
            "power_w": mid_row.get("power_w"),
        }

    # Directed P2P peer access check
    for i in devs:
        for j in devs:
            if i == j:
                continue
            can = bool(torch.cuda.can_device_access_peer(i, j))
            out["p2p_pairs"].append({"src": i, "dst": j, "can_access_peer": can})

    xids_after = read_xid_count()
    out["new_xids"] = (xids_after - xids_before) if (xids_before is not None and xids_after is not None) else 0
    return out


def run_tune(gpu_ids: tuple[int, ...], p0_active: bool, duration_per_step: float = 8.0) -> dict[str, Any]:
    """Automated per-GPU V/F and memory sweep saving binning.json (requires root)."""
    import os
    import subprocess

    if os.geteuid() != 0:
        raise PermissionError("`frieza tune` changes NVML offsets and requires root (sudo).")
    _require_torch()

    mem_steps = [1200, 1500, 1700] if p0_active else [1700, 2000, 2200]
    gpc_steps = [90, 120, 150]
    nvml = NVMLClient(gpu_ids)
    report: dict[str, Any] = {"p0_active": p0_active, "gpus": {}}
    try:
        for g in gpu_ids:
            best_gpc = 0
            best_mem = 0
            history: list[dict[str, Any]] = []
            # Lock cap at 1950 before sweeping GPC offsets
            subprocess.run(["nvidia-smi", "-i", str(g), "-lgc", "210,1950"], check=True, stdout=subprocess.DEVNULL)
            for goff in gpc_steps:
                nvml.set_offsets(g, goff, 0)
                st = run_stress((g,), mode="compute", duration=duration_per_step)
                ok = st["ok"]
                history.append({"stage": "gpc", "offset_mhz": goff, "ok": ok, "data": st["gpus"].get(str(g))})
                if ok:
                    best_gpc = goff
                else:
                    break
            nvml.set_offsets(g, best_gpc, 0)
            for moff in mem_steps:
                nvml.set_offsets(g, best_gpc, moff)
                st = run_stress((g,), mode="memory", duration=duration_per_step)
                ok = st["ok"]
                history.append({"stage": "mem", "offset_mhz": moff, "ok": ok, "data": st["gpus"].get(str(g))})
                if ok:
                    best_mem = moff
                else:
                    break
            nvml.set_offsets(g, best_gpc, best_mem)
            report["gpus"][str(g)] = {"best_gpc_mhz": best_gpc, "best_mem_mhz": best_mem, "history": history}
    finally:
        nvml.close()

    BINNING_PATH.parent.mkdir(parents=True, exist_ok=True)
    BINNING_PATH.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report
