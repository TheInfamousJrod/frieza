"""Optional PyTorch/CUDA stress worker (compute, sparse-MoE VRAM, combined), tune, and bench."""
from __future__ import annotations

from datetime import datetime, timezone
import json
import math
import multiprocessing as mp
from pathlib import Path
import time
import traceback
from typing import Any

from frieza.nvml import NVML_PSTATE_0, NVML_PSTATE_2, NVMLClient
from frieza.profiles import build_profiles, check_preapply_safety
from frieza.thermals import chown_to_invoking_user, is_root, normalize_bdf, query_gpus, read_xid_count, resolve_user_home

BINNING_PATH = Path.home() / ".config/frieza/binning.json"


def _require_torch():
    try:
        import torch  # type: ignore

        return torch
    except ImportError as ex:
        raise RuntimeError(
            "PyTorch with CUDA is required for `frieza tune`, `frieza bench`, and `--standalone` soak. "
            "Run inside your PyTorch/vLLM/SGLang virtualenv or install torch."
        ) from ex


def torch_device_bdf(torch, dev_idx: int) -> str:
    """Build normalized PCI BDF string from PyTorch integer device properties."""
    props = torch.cuda.get_device_properties(dev_idx)
    if all(hasattr(props, attr) for attr in ("pci_domain_id", "pci_bus_id", "pci_device_id")):
        return normalize_bdf(
            f"{int(props.pci_domain_id):04x}:{int(props.pci_bus_id):02x}:{int(props.pci_device_id):02x}.0"
        )
    return ""


def map_nvml_to_torch_devices(torch, gpu_ids: tuple[int, ...]) -> list[tuple[int, int]]:
    """Map physical NVML GPU indices to visible PyTorch CUDA indices strictly by PCI BDF."""
    n_vis = torch.cuda.device_count()
    torch_by_bdf: dict[str, int] = {}
    for t_idx in range(n_vis):
        bdf = torch_device_bdf(torch, t_idx)
        if bdf:
            torch_by_bdf[bdf] = t_idx

    rows, _ = query_gpus(gpu_filter=set(gpu_ids) if gpu_ids else None)
    nvml_by_idx = {r["index"]: normalize_bdf(r["pci_bus_id"]) for r in rows if r.get("pci_bus_id") != "n/a"}

    if not gpu_ids:
        if nvml_by_idx and torch_by_bdf:
            bdf_to_nvml = {bdf: idx for idx, bdf in nvml_by_idx.items()}
            return [(bdf_to_nvml.get(torch_device_bdf(torch, t), t), t) for t in range(n_vis)]
        return [(t, t) for t in range(n_vis)]

    pairs: list[tuple[int, int]] = []
    for g in gpu_ids:
        bdf = nvml_by_idx.get(g)
        if not bdf or bdf not in torch_by_bdf:
            raise RuntimeError(
                f"NVML GPU {g} (BDF={bdf or 'unknown'}) is not visible in CUDA_VISIBLE_DEVICES; "
                "refusing mismatched NVML/CUDA device indexing."
            )
        pairs.append((g, torch_by_bdf[bdf]))
    return pairs


def compute_tensor_checksum(t) -> float:
    """Compute a full-buffer double-precision sum checksum."""
    return float(t.double().sum().item())


def verify_buffer_copy(torch_mod, a, b) -> tuple[bool, float, str | None]:
    """Validate 100% of copied buffer bytes via torch.equal and finite full checksum."""
    if not bool(torch_mod.equal(b, a)):
        return False, float("nan"), "Full-buffer copy mismatch detected (b != a)"
    chk = compute_tensor_checksum(b)
    if not math.isfinite(chk):
        return False, chk, "Non-finite full-buffer copy checksum"
    return True, chk, None


def compare_golden_checksum(
    actual: float,
    golden: float,
    label: str = "checksum",
    rtol: float = 1e-4,
    atol: float = 1e-2,
) -> tuple[bool, str | None]:
    """Compare an actual checksum against a stock/reference golden checksum."""
    if not math.isfinite(actual) or not math.isfinite(golden):
        return False, f"Non-finite {label}: actual={actual!r}, golden={golden!r}"
    if not math.isclose(actual, golden, rel_tol=rtol, abs_tol=atol):
        return False, f"Golden {label} mismatch: actual={actual:.6f} vs golden={golden:.6f}"
    return True, None


def _gpu_child(
    dev: int,
    mode: str,
    duration: float,
    q: mp.Queue,
    golden: dict[str, float] | None = None,
) -> None:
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
            c_bf = att = c_ref = att_ref = None
            while iters == 0 or time.perf_counter() < t0 + duration:
                for _ in range(6):
                    c_bf = a_bf @ b_bf
                for _ in range(2):
                    att = F.scaled_dot_product_attention(q_t, k_t, v_t, is_causal=True)
                iters += 1
                if not (torch.isfinite(c_bf).all() and torch.isfinite(att).all()):
                    res["fail_reason"] = f"NaN/Inf at iter {iters}"
                    q.put(res)
                    return
                if c_ref is None:
                    c_ref = c_bf.clone()
                    att_ref = att.clone()
                elif not (torch.equal(c_bf, c_ref) and torch.equal(att, att_ref)):
                    res["fail_reason"] = f"Silent data corruption (compute output drift) at iter {iters}"
                    q.put(res)
                    return
            torch.cuda.synchronize(device)
            dt = max(1e-6, time.perf_counter() - t0)
            c_chk = compute_tensor_checksum(c_bf)
            att_chk = compute_tensor_checksum(att)
            if not (math.isfinite(c_chk) and math.isfinite(att_chk)):
                res["fail_reason"] = "Non-finite compute checksum"
                q.put(res)
                return
            golden_verified = False
            if golden and "checksum" in golden:
                ok_c, msg_c = compare_golden_checksum(c_chk, float(golden["checksum"]), label="compute checksum")
                if not ok_c:
                    res["fail_reason"] = msg_c
                    q.put(res)
                    return
                if "att_checksum" in golden:
                    ok_a, msg_a = compare_golden_checksum(att_chk, float(golden["att_checksum"]), label="attention checksum")
                    if not ok_a:
                        res["fail_reason"] = msg_a
                        q.put(res)
                        return
                golden_verified = True
            res.update(
                {
                    "ok": True,
                    "iters": iters,
                    "elapsed_s": round(dt, 2),
                    "tflops": round((iters * flops_iter) / (dt * 1e12), 2),
                    "checksum": round(c_chk, 4),
                    "att_checksum": round(att_chk, 4),
                    "golden_verified": golden_verified,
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
            ref_idx = idx_seq.clone()
            gather_ref = bank[ref_idx.view(-1)].clone()
            if not torch.isfinite(gather_ref).all():
                res["fail_reason"] = "Non-finite initial gather reference"
                q.put(res)
                return
            m1 = torch.randn((4096, 4096), device=device, dtype=torch.bfloat16, generator=g) * 0.02
            m2 = torch.randn((4096, 4096), device=device, dtype=torch.bfloat16, generator=g) * 0.02
            gemm_ref = (m1 @ m2).clone() if mode == "combined" else None
            if gemm_ref is not None and not torch.isfinite(gemm_ref).all():
                res["fail_reason"] = "Non-finite initial combined GEMM reference"
                q.put(res)
                return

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
            last_chk = float("nan")
            while blocks == 0 or time.perf_counter() < t0 + duration:
                tb = time.perf_counter()
                for _ in range(10):
                    b.copy_(a)
                torch.cuda.synchronize(device)
                dtb = max(1e-6, time.perf_counter() - tb)
                bws.append((10.0 * 2.0 * numel * 4.0) / (dtb * 1e9))

                ok_copy, chk_val, copy_err = verify_buffer_copy(torch, a, b)
                if not ok_copy:
                    res["fail_reason"] = f"{copy_err} at block {blocks + 1}"
                    q.put(res)
                    return
                last_chk = chk_val

                for _ in range(12):
                    idx_seq = (idx_seq * 37 + 13) % n_experts
                    gather_out = bank[idx_seq.view(-1)]
                if not torch.isfinite(gather_out).all():
                    res["fail_reason"] = f"Non-finite value in sparse-gather stress at block {blocks + 1}"
                    q.put(res)
                    return
                if not torch.equal(bank[ref_idx.view(-1)], gather_ref):
                    res["fail_reason"] = f"Silent data corruption in sparse-gather bank at block {blocks + 1}"
                    q.put(res)
                    return

                if mode == "combined":
                    tc = time.perf_counter()
                    for _ in range(4):
                        gemm_out = m1 @ m2
                    torch.cuda.synchronize(device)
                    dtc = max(1e-6, time.perf_counter() - tc)
                    tflops_arr.append((4.0 * 2.0 * 4096**3) / (dtc * 1e12))
                    if not torch.isfinite(gemm_out).all():
                        res["fail_reason"] = f"Non-finite value in combined GEMM at block {blocks + 1}"
                        q.put(res)
                        return
                    if gemm_ref is not None and not torch.equal(gemm_out, gemm_ref):
                        res["fail_reason"] = f"Silent data corruption in combined GEMM at block {blocks + 1}"
                        q.put(res)
                        return
                else:
                    torch.cuda.synchronize(device)
                blocks += 1

            gather_chk = compute_tensor_checksum(gather_ref)
            if not math.isfinite(gather_chk):
                res["fail_reason"] = "Non-finite sparse-gather checksum"
                q.put(res)
                return
            gemm_chk = compute_tensor_checksum(gemm_ref) if gemm_ref is not None else None
            if gemm_chk is not None and not math.isfinite(gemm_chk):
                res["fail_reason"] = "Non-finite combined GEMM checksum"
                q.put(res)
                return

            golden_verified = False
            if golden:
                checks = [("checksum", last_chk), ("gather_checksum", gather_chk)]
                if gemm_chk is not None:
                    checks.append(("gemm_checksum", gemm_chk))
                for key, actual_val in checks:
                    if key in golden:
                        ok_g, msg_g = compare_golden_checksum(actual_val, float(golden[key]), label=key)
                        if not ok_g:
                            res["fail_reason"] = msg_g
                            q.put(res)
                            return
                        golden_verified = True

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
                    "checksum": round(last_chk, 3),
                    "gather_checksum": round(gather_chk, 4),
                    "full_buffer_verified": True,
                    "golden_verified": golden_verified,
                }
            )
            if gemm_chk is not None:
                res["gemm_checksum"] = round(gemm_chk, 4)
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


def run_stress(
    gpu_ids: tuple[int, ...],
    mode: str = "combined",
    duration: float = 15.0,
    golden_by_gpu: dict[str, dict[str, float]] | None = None,
) -> dict[str, Any]:
    """Run isolated per-GPU stress workers mapped strictly by PCI BDF."""
    torch = _require_torch()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available in this Python environment.")

    pairs = map_nvml_to_torch_devices(torch, gpu_ids)
    xids_before = read_xid_count()
    ctx = mp.get_context("spawn")
    q: mp.Queue = ctx.Queue()
    procs: list[tuple[int, int, mp.Process]] = []
    results: dict[str, Any] = {}
    torch_to_nvml = {t: n for n, t in pairs}

    try:
        for nvml_idx, torch_idx in pairs:
            g_ref = golden_by_gpu.get(str(nvml_idx)) if golden_by_gpu else None
            p = ctx.Process(target=_gpu_child, args=(torch_idx, mode, duration, q, g_ref))
            p.start()
            procs.append((nvml_idx, torch_idx, p))

        deadline = time.perf_counter() + duration + 60.0
        for nvml_idx, _torch_idx, p in procs:
            rem = max(0.5, deadline - time.perf_counter())
            p.join(timeout=rem)
            if p.is_alive():
                p.terminate()
                p.join(timeout=5)
                results[str(nvml_idx)] = {"dev": nvml_idx, "ok": False, "fail_reason": "Worker timeout"}
    finally:
        for _nvml_idx, _torch_idx, p in procs:
            if p.is_alive():
                p.terminate()
                p.join(timeout=5)

    import queue as _queue

    remaining = len(procs)
    while remaining > 0:
        try:
            r = q.get(timeout=0.5)
        except _queue.Empty:
            break
        remaining -= 1
        nvml_idx = torch_to_nvml.get(r["dev"], r["dev"])
        r["dev"] = nvml_idx
        results[str(nvml_idx)] = r

    for nvml_idx, _torch_idx, p in procs:
        if str(nvml_idx) not in results:
            results[str(nvml_idx)] = {"dev": nvml_idx, "ok": False, "fail_reason": f"Worker exited ({p.exitcode})"}

    xids_after = read_xid_count()
    xid_verified = xids_before is not None and xids_after is not None
    new_xids: int | None = (xids_after - xids_before) if xid_verified else None
    all_ok = all(r.get("ok") for r in results.values()) and xid_verified and new_xids == 0
    return {
        "mode": mode,
        "duration_s": duration,
        "xid_verified": xid_verified,
        "new_xids": new_xids,
        "ok": all_ok,
        "gpus": results,
    }


def _snapshot_hw_counters(gpu_ids: tuple[int, ...]) -> dict[int, dict[str, int | None]]:
    out: dict[int, dict[str, int | None]] = {}
    try:
        with NVMLClient(gpu_ids) as nvml:
            for g in gpu_ids:
                out[g] = {
                    "pcie_replay": nvml.read_pcie_replay_counter(g),
                    "nvlink_err": nvml.read_nvlink_crc_errors(g),
                }
    except Exception:
        pass
    return out


def _diff_hw_counters(
    before: dict[int, dict[str, int | None]],
    after: dict[int, dict[str, int | None]],
) -> dict[str, dict[str, int | None]]:
    delta: dict[str, dict[str, int | None]] = {}
    for g in sorted(set(before.keys()) | set(after.keys())):
        b, a = before.get(g, {}), after.get(g, {})
        pr = (a["pcie_replay"] - b["pcie_replay"]) if (b.get("pcie_replay") is not None and a.get("pcie_replay") is not None) else None
        nl = (a["nvlink_err"] - b["nvlink_err"]) if (b.get("nvlink_err") is not None and a.get("nvlink_err") is not None) else None
        delta[str(g)] = {"pcie_replay_delta": pr, "nvlink_err_delta": nl}
    return delta


def run_bench(gpu_ids: tuple[int, ...] = (), allow_busy: bool = False) -> dict[str, Any]:
    """Measure BF16/FP16-acc32 GEMM TFLOPS, GDDR6X BW, H2D/D2H/BiDir DMA, and P2P BW matrix."""
    torch = _require_torch()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available in this Python environment.")

    pairs = map_nvml_to_torch_devices(torch, gpu_ids)
    nvml_ids = tuple(n for n, _ in pairs)
    if not allow_busy:
        status_rows, _ = query_gpus(gpu_filter=set(nvml_ids), include_apps=True)
        busy_msgs = []
        for r in status_rows:
            apps = r.get("compute_apps") or []
            if apps:
                pids = ", ".join(f"{a.get('name', 'proc')}({a.get('pid', '?')})" for a in apps[:3])
                busy_msgs.append(f"GPU {r['index']}: {pids}")
        if busy_msgs:
            raise RuntimeError(
                "Target GPU(s) are busy; stop active workloads before running `frieza bench` "
                f"(or pass allow_busy=True to override): {'; '.join(busy_msgs)}"
            )
    xids_before = read_xid_count()
    cnt_before = _snapshot_hw_counters(nvml_ids)
    out: dict[str, Any] = {
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "gpus": {},
        "pcie_dma": {},
        "pcie_dma_per_gpu": {},
        "p2p_pairs": [],
    }

    for nvml_idx, d in pairs:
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

        # FP16 with strict FP32 accumulation (sanity check)
        ah = a.half()
        bh = b.half()
        prev_fp16_red = getattr(torch.backends.cuda.matmul, "allow_fp16_reduced_precision_reduction", True)
        try:
            if hasattr(torch.backends.cuda.matmul, "allow_fp16_reduced_precision_reduction"):
                torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
            for _ in range(5):
                _ = ah @ bh
            torch.cuda.synchronize(dev)
            s.record()
            for _ in range(20):
                _ = ah @ bh
            e.record()
            torch.cuda.synchronize(dev)
        finally:
            if hasattr(torch.backends.cuda.matmul, "allow_fp16_reduced_precision_reduction"):
                torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = prev_fp16_red
        fp16_ms = s.elapsed_time(e) / 20.0
        fp16_tflops = (2.0 * 8192**3) / (fp16_ms * 1e9)
        del a, b, ah, bh

        # 1 GiB D2D bandwidth + true mid-kernel clock sampling (before synchronize!)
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
        # Sample nvidia-smi while the queued D2D copies are actively executing.
        target_bdf = torch_device_bdf(torch, d)
        all_rows, _ = query_gpus(gpu_filter={nvml_idx})
        mid_row: dict[str, Any] = {}
        for rr in all_rows:
            if rr.get("index") == nvml_idx or (target_bdf and rr.get("pci_bus_id", "").lower() == target_bdf):
                mid_row = rr
                break
        torch.cuda.synchronize(dev)
        d2d_ms = s.elapsed_time(e) / 15.0
        d2d_gbs = (2.0 * numel * 4.0) / (d2d_ms * 1e6)
        del x, y

        # Per-GPU PCIe H2D, D2H, and concurrent full-duplex BiDir DMA (256 MiB each direction)
        h_tx = torch.empty(64 * 1024 * 1024, dtype=torch.float32, pin_memory=True)
        h_rx = torch.empty(64 * 1024 * 1024, dtype=torch.float32, pin_memory=True)
        d_rx = torch.empty(64 * 1024 * 1024, dtype=torch.float32, device=dev)
        d_tx = torch.empty(64 * 1024 * 1024, dtype=torch.float32, device=dev)
        d_rx.copy_(h_tx)
        h_rx.copy_(d_tx)
        torch.cuda.synchronize(dev)
        s.record()
        for _ in range(5):
            d_rx.copy_(h_tx)
        e.record()
        torch.cuda.synchronize(dev)
        h2d_gbs = (5.0 * h_tx.nbytes) / (s.elapsed_time(e) * 1e6)
        s.record()
        for _ in range(5):
            h_rx.copy_(d_tx)
        e.record()
        torch.cuda.synchronize(dev)
        d2h_gbs = (5.0 * h_rx.nbytes) / (s.elapsed_time(e) * 1e6)
        st1 = torch.cuda.Stream(device=dev)
        st2 = torch.cuda.Stream(device=dev)
        torch.cuda.synchronize(dev)
        t0_bi = time.perf_counter()
        with torch.cuda.stream(st1):
            for _ in range(5):
                d_rx.copy_(h_tx, non_blocking=True)
        with torch.cuda.stream(st2):
            for _ in range(5):
                h_rx.copy_(d_tx, non_blocking=True)
        st1.synchronize()
        st2.synchronize()
        bi_s = max(1e-6, time.perf_counter() - t0_bi)
        bidir_gbs = (5.0 * 2.0 * h_tx.nbytes) / (bi_s * 1e9)
        dma_entry = {
            "h2d_gb_s": round(h2d_gbs, 2),
            "d2h_gb_s": round(d2h_gbs, 2),
            "bidir_gb_s": round(bidir_gbs, 2),
        }
        out["pcie_dma_per_gpu"][str(nvml_idx)] = dma_entry
        if d == pairs[0][1]:
            out["pcie_dma"] = dma_entry
        del h_tx, h_rx, d_rx, d_tx, st1, st2

        out["gpus"][str(nvml_idx)] = {
            "name": name,
            "pci_bus_id": target_bdf or mid_row.get("pci_bus_id", "n/a"),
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

    # Directed P2P peer access + 128 MiB BW matrix
    p2p_bytes = 128 * 1024 * 1024
    p2p_numel = p2p_bytes // 4
    for src_nvml, src_t in pairs:
        for dst_nvml, dst_t in pairs:
            if src_t == dst_t:
                continue
            can = bool(torch.cuda.can_device_access_peer(src_t, dst_t))
            bw_gbs = None
            if can:
                try:
                    sb = torch.empty(p2p_numel, dtype=torch.float32, device=f"cuda:{src_t}")
                    db = torch.empty(p2p_numel, dtype=torch.float32, device=f"cuda:{dst_t}")
                    db.copy_(sb)
                    torch.cuda.synchronize(src_t)
                    torch.cuda.synchronize(dst_t)
                    ps = torch.cuda.Event(enable_timing=True)
                    pe = torch.cuda.Event(enable_timing=True)
                    with torch.cuda.device(dst_t):
                        ps.record()
                        for _ in range(8):
                            db.copy_(sb)
                        pe.record()
                    torch.cuda.synchronize(dst_t)
                    bw_gbs = round((8.0 * p2p_bytes) / (ps.elapsed_time(pe) * 1e6), 2)
                    del sb, db
                except Exception:
                    bw_gbs = None
            out["p2p_pairs"].append(
                {"src": src_nvml, "dst": dst_nvml, "can_access_peer": can, "bw_gb_s": bw_gbs}
            )

    cnt_after = _snapshot_hw_counters(nvml_ids)
    out["counters_delta"] = _diff_hw_counters(cnt_before, cnt_after)
    xids_after = read_xid_count()
    xid_verified = xids_before is not None and xids_after is not None
    out["xid_verified"] = xid_verified
    out["new_xids"] = (xids_after - xids_before) if xid_verified else None
    return out


def check_memory_retry_plateau(
    base_bw: float,
    base_spread: float,
    cur_bw: float,
    cur_spread: float,
    best_bw_so_far: float,
    replay_delta: int | None = None,
) -> tuple[bool, str]:
    """Detect GDDR6X ECC retry plateau during memory tuning.

    PCIe replay counter deltas are reported as a separate link warning because
    pure VRAM copy stress does not exercise the PCIe bus.
    """
    warn = (
        f" (PCIe link warning: replay counter increased by +{replay_delta}; VRAM copy test does not exercise PCIe)"
        if replay_delta is not None and replay_delta > 0
        else ""
    )
    spread_limit = max(4.0, base_spread * 2.5)
    if cur_spread > spread_limit:
        return False, f"Bandwidth IQR spread {cur_spread:.2f}% exceeds limit {spread_limit:.2f}% (ECC retry jitter).{warn}"
    if best_bw_so_far > 0 and cur_bw < best_bw_so_far * 0.99:
        return False, f"Bandwidth regressed ({cur_bw:.1f} vs prior best {best_bw_so_far:.1f} GB/s; retry plateau).{warn}"
    if base_bw > 0 and cur_bw < base_bw * 0.98:
        return False, f"Bandwidth dropped below baseline ({cur_bw:.1f} vs {base_bw:.1f} GB/s).{warn}"
    return True, f"OK{warn}"


def _step_backoff(passed: list[int]) -> int:
    """Return a conservative 1-step safety backoff from an ordered list of passing offsets."""
    if len(passed) >= 2:
        return passed[-2]
    return 0


def run_tune(
    gpu_ids: tuple[int, ...],
    p0_active: bool,
    duration_per_step: float = 8.0,
    dry_run: bool = False,
    allow_non_3090: bool = False,
    allow_busy: bool = False,
) -> dict[str, Any]:
    """Automated per-GPU V/F and memory sweep saving binning.json (restores baseline after sweep)."""
    import subprocess

    if duration_per_step <= 0:
        raise ValueError("duration_per_step must be > 0.")
    mem_steps = [800, 1000, 1200, 1500, 1700] if p0_active else [1300, 1500, 1700, 2000, 2200]
    gpc_steps = [60, 90, 120, 150]
    target_pstate = NVML_PSTATE_0 if p0_active else NVML_PSTATE_2
    if dry_run:
        return {
            "status": "dry-run",
            "p0_active": p0_active,
            "gpu_ids": list(gpu_ids),
            "gpc_steps_mhz": gpc_steps,
            "mem_steps_mhz": mem_steps,
            "duration_per_step_s": duration_per_step,
            "estimated_total_s": round(len(gpu_ids) * (len(gpc_steps) + 1 + len(mem_steps)) * duration_per_step, 1),
        }

    if not is_root():
        raise PermissionError("`frieza tune` changes NVML offsets and requires root (sudo).")
    if read_xid_count() is None:
        raise RuntimeError(
            "Cannot read kernel Xid log via journalctl or dmesg (required for safe tuning). "
            "Verify systemd-journal/dmesg access before running `frieza tune`."
        )
    torch = _require_torch()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available in this Python environment.")

    # Fail closed before touching any clock or power limit.
    status_rows, _ = query_gpus(gpu_filter=set(gpu_ids), include_apps=True)
    ok_safe, reason = check_preapply_safety(
        status_rows,
        gpu_ids,
        (),
        build_profiles(p0_active)["balanced"],
        allow_non_3090=allow_non_3090,
    )
    if not ok_safe:
        raise RuntimeError(reason)
    if not allow_busy:
        busy_msgs = []
        for r in status_rows:
            apps = r.get("compute_apps") or []
            if apps:
                pids = ", ".join(f"{a.get('name', 'proc')}({a.get('pid', '?')})" for a in apps[:3])
                busy_msgs.append(f"GPU {r['index']}: {pids}")
        if busy_msgs:
            raise RuntimeError(
                "Target GPU(s) are busy; stop active workloads before running `frieza tune` "
                f"(or pass --allow-busy to override): {'; '.join(busy_msgs)}"
            )
    # Verify NVML indices match visible CUDA devices strictly by PCI BDF before modifying clocks.
    map_nvml_to_torch_devices(torch, gpu_ids)
    meta_by_idx = {r["index"]: r for r in status_rows}

    nvml = NVMLClient(gpu_ids)
    report: dict[str, Any] = {
        "schema_version": 2,
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "p0_active": p0_active,
        "gpus": {},
        "gpus_by_uuid": {},
    }
    orig_offsets: dict[int, tuple[int, int]] = {}
    try:
        for g in gpu_ids:
            go, mo, _ = nvml.read_offsets(g, pstate=target_pstate)
            orig_offsets[g] = (go or 0, mo or 0)
            best_gpc = 0
            best_mem = 0
            gpc_passed: list[int] = []
            mem_passed: list[int] = []
            history: list[dict[str, Any]] = []
            try:
                # Lock cap at 1950 before capturing stock compute golden and sweeping GPC offsets.
                subprocess.run(["nvidia-smi", "-i", str(g), "-lgc", "210,1950"], check=True, stdout=subprocess.DEVNULL)
                nvml.set_offsets(g, 0, 0, pstate=target_pstate)
                base_comp = run_stress((g,), mode="compute", duration=duration_per_step)
                base_comp_data = base_comp["gpus"].get(str(g)) or {}
                history.append({"stage": "gpc_base", "offset_mhz": 0, "ok": base_comp["ok"], "data": base_comp_data})
                if not base_comp["ok"]:
                    continue
                comp_golden: dict[str, dict[str, float]] = {}
                if "checksum" in base_comp_data:
                    g_entry = {"checksum": float(base_comp_data["checksum"])}
                    if "att_checksum" in base_comp_data:
                        g_entry["att_checksum"] = float(base_comp_data["att_checksum"])
                    comp_golden[str(g)] = g_entry
                for goff in gpc_steps:
                    nvml.set_offsets(g, goff, 0, pstate=target_pstate)
                    st = run_stress(
                        (g,),
                        mode="compute",
                        duration=duration_per_step,
                        golden_by_gpu=comp_golden or None,
                    )
                    ok = st["ok"]
                    history.append({"stage": "gpc", "offset_mhz": goff, "ok": ok, "data": st["gpus"].get(str(g))})
                    if ok:
                        best_gpc = goff
                        gpc_passed.append(goff)
                    else:
                        break
                nvml.set_offsets(g, best_gpc, 0, pstate=target_pstate)
                base_st = run_stress((g,), mode="memory", duration=duration_per_step)
                base_data = base_st["gpus"].get(str(g)) or {}
                base_bw = float(base_data.get("median_gb_s") or 0.0)
                base_spread = float(base_data.get("iqr_spread_pct") or 0.0)
                best_bw = base_bw
                mem_golden: dict[str, dict[str, float]] = {}
                if "checksum" in base_data:
                    m_entry = {"checksum": float(base_data["checksum"])}
                    if "gather_checksum" in base_data:
                        m_entry["gather_checksum"] = float(base_data["gather_checksum"])
                    mem_golden[str(g)] = m_entry
                history.append({"stage": "mem_base", "offset_mhz": 0, "ok": base_st["ok"], "data": base_data})
                if not base_st["ok"]:
                    continue
                for moff in mem_steps:
                    rep0 = nvml.read_pcie_replay_counter(g)
                    nvml.set_offsets(g, best_gpc, moff, pstate=target_pstate)
                    st = run_stress(
                        (g,),
                        mode="memory",
                        duration=duration_per_step,
                        golden_by_gpu=mem_golden or None,
                    )
                    rep1 = nvml.read_pcie_replay_counter(g)
                    rep_d = (rep1 - rep0) if (rep0 is not None and rep1 is not None) else None
                    gdata = st["gpus"].get(str(g)) or {}
                    ok = st["ok"]
                    reason = ""
                    if ok:
                        cur_bw = float(gdata.get("median_gb_s") or 0.0)
                        cur_spread = float(gdata.get("iqr_spread_pct") or 0.0)
                        ok, reason = check_memory_retry_plateau(
                            base_bw, base_spread, cur_bw, cur_spread, best_bw, replay_delta=rep_d
                        )
                        if ok and cur_bw > best_bw:
                            best_bw = cur_bw
                    entry: dict[str, Any] = {
                        "stage": "mem",
                        "offset_mhz": moff,
                        "ok": ok,
                        "pcie_replay_delta": rep_d,
                        "data": gdata,
                    }
                    if rep_d is not None and rep_d > 0:
                        entry["pcie_link_warning"] = (
                            f"PCIe replay counter increased by +{rep_d} during VRAM copy test (not treated as VRAM instability)."
                        )
                    if reason and not ok:
                        entry["reject_reason"] = reason
                    history.append(entry)
                    if ok:
                        best_mem = moff
                        mem_passed.append(moff)
                    else:
                        break
            finally:
                # Restore original offsets; keep 1950 MHz cap if prior GPC offset > 0 to avoid unsafe unlocked V/F.
                og, om = orig_offsets[g]
                try:
                    nvml.set_offsets(g, og, om, pstate=target_pstate)
                except Exception:
                    pass
                if og == 0:
                    subprocess.run(["nvidia-smi", "-i", str(g), "-rgc"], check=False, stdout=subprocess.DEVNULL)
            rmeta = meta_by_idx.get(g) or {}
            gpu_uuid = str(rmeta.get("uuid") or "").strip()
            rec_gpc = _step_backoff(gpc_passed)
            rec_mem = _step_backoff(mem_passed)
            gpu_entry = {
                "index": g,
                "uuid": gpu_uuid,
                "name": rmeta.get("name", ""),
                "pci_bus_id": rmeta.get("pci_bus_id", ""),
                "max_passed_gpc_mhz": best_gpc,
                "max_passed_mem_mhz": best_mem,
                "recommended_gpc_mhz": rec_gpc,
                "recommended_mem_mhz": rec_mem,
                "best_gpc_mhz": rec_gpc,
                "best_mem_mhz": rec_mem,
                "history": history,
            }
            report["gpus"][str(g)] = gpu_entry
            if gpu_uuid:
                report["gpus_by_uuid"][gpu_uuid] = dict(gpu_entry)
    finally:
        nvml.close()

    binning_path = resolve_user_home() / ".config/frieza/binning.json"
    binning_path.parent.mkdir(parents=True, exist_ok=True)
    binning_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    chown_to_invoking_user(binning_path)
    return report
