"""30-minute thermal soak certifier (live OpenAI endpoints OR standalone GPU stress).

Uses rootless NvAPI VRAM junction readings as primary sensor, falls back to
optional GA102 BAR0 helper if configured, and aborts immediately after 3
consecutive seconds at or above Core 80 C / VRAM 98 C or on any new kernel Xid.
"""
from __future__ import annotations

import csv
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import random
import re
import subprocess
import threading
import time
from typing import Any
import urllib.request
import uuid

from frieza.nvml import NVML_PSTATE_0, NVML_PSTATE_2, NVMLClient
from frieza.profiles import FanGuard, detect_p0_active
from frieza.stress import _diff_hw_counters, _snapshot_hw_counters, map_nvml_to_torch_devices
from frieza.thermals import MemoryChannels, chown_to_invoking_user, is_root, query_gpus, read_xid_count, resolve_user_home

VOCAB_CHUNK = (
    "distributed systems thermal equilibrium tensor parallel memory bandwidth kernel fusion "
    "speculative decoding rejection sampling cache locality prefetch scheduling telemetry clock "
    "frequency voltage curve power envelope steady state airflow radiator static pressure"
).split()


def make_prompt(target_words: int) -> str:
    nonce = uuid.uuid4().hex
    rng = random.Random(nonce)
    filler = " ".join(rng.choices(VOCAB_CHUNK, k=target_words))
    return (
        f"[soak-id:{nonce}] Analyze the following technical excerpt and write a structured "
        f"engineering breakdown covering architecture tradeoffs and memory bottlenecks:\n\n{filler}"
    )


def extract_sse_delta_text(delta: dict[str, Any] | None) -> str:
    """Extract streamed text from OpenAI/vLLM SSE delta across content, reasoning, and reasoning_content."""
    if not isinstance(delta, dict):
        return ""
    return (
        str(delta.get("content") or "")
        + str(delta.get("reasoning") or "")
        + str(delta.get("reasoning_content") or "")
    )


def parse_endpoint(spec: str) -> dict[str, Any]:
    parts = spec.split("=", 2)
    if len(parts) != 3:
        raise ValueError(f"Invalid --endpoint {spec!r}; expected name=url=model[:workers[:prefill_words]]")
    name, raw_url, tail = parts
    url = raw_url.rstrip("/")
    if url.endswith("/v1"):
        url = url[:-3].rstrip("/")
    segs = tail.split(":")
    workers = 2
    prefill_words = 4500
    if len(segs) >= 3 and segs[-1].isdigit() and segs[-2].isdigit():
        workers = int(segs[-2])
        prefill_words = int(segs[-1])
        model = ":".join(segs[:-2])
    elif len(segs) >= 2 and segs[-1].isdigit():
        workers = int(segs[-1])
        model = ":".join(segs[:-1])
    else:
        model = tail
    if not model:
        raise ValueError(f"Invalid --endpoint {spec!r}; model name cannot be empty.")
    return {"name": name, "url": url, "model": model, "workers": workers, "prefill_words": prefill_words}


def _wait_health(ep: dict[str, Any], api_key: str, timeout_s: int = 120) -> bool:
    t0 = time.time()
    url = f"{ep['url']}/health"
    while time.time() - t0 < timeout_s:
        try:
            req = urllib.request.Request(url)
            if api_key:
                req.add_header("Authorization", f"Bearer {api_key}")
            with urllib.request.urlopen(req, timeout=5) as r:
                if r.status == 200:
                    return True
        except Exception:
            pass
        time.sleep(2)
    return False


def _validate_standalone_cycle(
    torch_mod,
    a,
    b,
    gemm_out,
    gemm_ref,
    gather_out,
    bank,
    ref_idx,
    gather_ref,
    cycle: int,
) -> str | None:
    """Validate finiteness and bit-exact repeatability for a standalone soak stress cycle."""
    if not bool(torch_mod.equal(b, a)):
        return f"full-buffer copy mismatch at cycle {cycle}"
    if not bool(torch_mod.isfinite(gemm_out).all()):
        return f"non-finite GEMM output at cycle {cycle}"
    if not bool(torch_mod.equal(gemm_out, gemm_ref)):
        return f"GEMM silent data corruption at cycle {cycle}"
    if not bool(torch_mod.isfinite(gather_out).all()):
        return f"non-finite sparse-gather output at cycle {cycle}"
    if not bool(torch_mod.equal(bank[ref_idx.view(-1)], gather_ref)):
        return f"sparse-gather bank corruption at cycle {cycle}"
    return None


def _standalone_stress_loop(gpu_idx: int, stop_evt: threading.Event, err_box: list[str]) -> None:
    try:
        import torch  # type: ignore

        torch.cuda.set_device(gpu_idx)
        dev = torch.device(f"cuda:{gpu_idx}")
        numel = 64 * 1024 * 1024  # 256 MiB float32
        a = torch.arange(numel, device=dev, dtype=torch.float32) * 1e-7
        b = torch.empty_like(a)
        m1 = torch.randn((4096, 4096), device=dev, dtype=torch.bfloat16) * 0.02
        m2 = torch.randn((4096, 4096), device=dev, dtype=torch.bfloat16) * 0.02
        bank = torch.randn((256, 1024, 64), device=dev, dtype=torch.bfloat16) * 0.05
        idx = torch.randint(0, 256, (32, 8), device=dev)
        ref_idx = idx.clone()
        gemm_ref = (m1 @ m2).clone()
        gather_ref = bank[ref_idx.view(-1)].clone()
        if not bool(torch.isfinite(gemm_ref).all()) or not bool(torch.isfinite(gather_ref).all()):
            err_box.append(f"GPU {gpu_idx} stress error: non-finite initial golden reference")
            stop_evt.set()
            return
        golden_gemm_chk = float(gemm_ref.double().sum().item())
        golden_gather_chk = float(gather_ref.double().sum().item())
        if not (math.isfinite(golden_gemm_chk) and math.isfinite(golden_gather_chk)):
            err_box.append(f"GPU {gpu_idx} stress error: non-finite initial golden checksum")
            stop_evt.set()
            return
        cycle = 0
        gemm_out = None
        gather_out = None
        while not stop_evt.is_set():
            cycle += 1
            for _ in range(6):
                b.copy_(a)
            for _ in range(4):
                gemm_out = m1 @ m2
            for _ in range(6):
                idx = (idx * 37 + 13) % 256
                gather_out = bank[idx.view(-1)]
            sdc_err = _validate_standalone_cycle(
                torch, a, b, gemm_out, gemm_ref, gather_out, bank, ref_idx, gather_ref, cycle
            )
            if sdc_err is not None:
                err_box.append(f"GPU {gpu_idx} SDC detected: {sdc_err}")
                stop_evt.set()
                return
            if cycle % 16 == 0:
                cur_g_chk = float(gemm_out.double().sum().item())
                cur_k_chk = float(bank[ref_idx.view(-1)].double().sum().item())
                if not (
                    math.isfinite(cur_g_chk)
                    and math.isfinite(cur_k_chk)
                    and math.isclose(cur_g_chk, golden_gemm_chk, rel_tol=1e-5, abs_tol=1e-3)
                    and math.isclose(cur_k_chk, golden_gather_chk, rel_tol=1e-5, abs_tol=1e-3)
                ):
                    err_box.append(f"GPU {gpu_idx} SDC detected: golden checksum mismatch at cycle {cycle}")
                    stop_evt.set()
                    return
            torch.cuda.synchronize(dev)
    except Exception as ex:
        err_box.append(f"GPU {gpu_idx} stress error: {type(ex).__name__}: {ex}")
        stop_evt.set()


def _read_locked_cap_mhz(gpu_idx: int) -> int | None:
    """Read an active graphics clock cap (-lgc) from nvidia-smi when exposed; None if unavailable."""
    try:
        r = subprocess.run(
            ["nvidia-smi", "-q", "-d", "CLOCK", "-i", str(gpu_idx)],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if r.returncode != 0:
            return None
        in_locked = False
        for ln in r.stdout.splitlines():
            s = ln.strip()
            if s.startswith("Clock Policy") or s.startswith("Applications Clocks") or s.startswith("Max Customer Boost"):
                in_locked = "Applications Clocks" in s
                continue
            if "Locked" in s and "Clocks" in s:
                in_locked = True
                continue
            if in_locked and s.startswith("Graphics"):
                m = re.search(r"(\d+)\s*MHz", s)
                if m:
                    return int(m.group(1))
    except Exception:
        pass
    return None


def _compute_group_clock_skew(gpu_summary: dict[str, Any]) -> dict[str, Any] | None:
    """Summarize slowest GPU and intra-group busy median SM-clock skew."""
    items: list[tuple[str, float]] = []
    for gid, stats in gpu_summary.items():
        val = stats.get("busy_med_sm_mhz")
        if val is not None:
            items.append((str(gid), float(val)))
    if len(items) < 2:
        return None
    slow_id, slow_mhz = min(items, key=lambda kv: kv[1])
    fast_id, fast_mhz = max(items, key=lambda kv: kv[1])
    return {
        "slowest_gpu": slow_id,
        "slowest_sm_mhz": round(slow_mhz, 1),
        "fastest_gpu": fast_id,
        "fastest_sm_mhz": round(fast_mhz, 1),
        "skew_mhz": round(fast_mhz - slow_mhz, 1),
    }


def run_soak(
    gpu_ids: tuple[int, ...],
    duration_s: int = 1800,
    endpoints: list[dict[str, Any]] | None = None,
    standalone: bool = False,
    abort_core_c: float = 80.0,
    abort_junc_c: float = 98.0,
    gddr6x_bin: str = "",
    api_key_env: str = "",
    out_dir: str | Path = "./soak_logs",
    fan_guard: bool = False,
    stream: bool = True,
    allow_unverified_xids: bool = False,
    applied_caps: dict[int, int] | None = None,
    print_fn=print,
) -> dict[str, Any]:
    if duration_s <= 0:
        raise ValueError("duration_s must be > 0.")
    if not endpoints and not standalone:
        raise ValueError("Specify at least one --endpoint or pass --standalone.")
    if fan_guard and not is_root():
        raise PermissionError("--fan-guard requires root (sudo) to control NVML fan speeds.")
    if standalone:
        try:
            import torch  # type: ignore

            if not torch.cuda.is_available():
                raise RuntimeError("CUDA not available for --standalone soak.")
        except ImportError as ex:
            raise RuntimeError("PyTorch with CUDA is required for --standalone soak.") from ex

    xids_before = read_xid_count()
    if xids_before is None and not allow_unverified_xids:
        raise RuntimeError(
            "Cannot read kernel Xid log via journalctl or dmesg (required for 0-Xid soak certification). "
            "Re-run with sudo, add your user to the systemd-journal or adm group and re-login, "
            "or pass --allow-unverified-xids to run without Xid certification."
        )

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    chown_to_invoking_user(out_path)
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    csv_path = out_path / f"soak_{ts}.csv"
    summary_path = out_path / f"soak_{ts}_summary.json"

    api_key = os.environ.get(api_key_env, "") if api_key_env else ""
    ep_list = endpoints or []
    for ep in ep_list:
        if not _wait_health(ep, api_key):
            raise RuntimeError(f"Endpoint {ep['name']} ({ep['url']}) did not become healthy.")

    cnt_before = _snapshot_hw_counters(gpu_ids) if gpu_ids else {}
    stop_evt = threading.Event()
    stats_lock = threading.Lock()
    ep_stats = {
        ep["name"]: {
            "reqs_ok": 0,
            "reqs_err": 0,
            "prompt_toks": 0,
            "comp_toks": 0,
            "ttft_ms": [],
            "itl_ms": [],
            "dc_samples": [],
        }
        for ep in ep_list
    }
    stress_errs: list[str] = []

    def ep_worker(ep: dict[str, Any]) -> None:
        step = 0
        while not stop_evt.is_set():
            step += 1
            words = ep["prefill_words"] if (step % 2 == 1) else 250
            body_obj: dict[str, Any] = {
                "model": ep["model"],
                "messages": [{"role": "user", "content": make_prompt(words)}],
                "max_tokens": 1024,
                "temperature": 0.6,
            }
            if stream:
                body_obj["stream"] = True
                body_obj["stream_options"] = {"include_usage": True}
            payload = json.dumps(body_obj).encode("utf-8")
            headers = {"Content-Type": "application/json"}
            if api_key:
                headers["Authorization"] = f"Bearer {api_key}"
            req = urllib.request.Request(f"{ep['url']}/v1/chat/completions", data=payload, headers=headers)
            try:
                t0_req = time.perf_counter()
                with urllib.request.urlopen(req, timeout=180) as r:
                    if stream:
                        t_first = None
                        prev_t = None
                        itls: list[float] = []
                        usage: dict[str, Any] = {}
                        for raw in r:
                            line = raw.decode("utf-8", errors="replace").strip()
                            if not line or not line.startswith("data:"):
                                continue
                            chunk_s = line[5:].strip()
                            if not chunk_s:
                                continue
                            if chunk_s == "[DONE]":
                                break
                            obj = json.loads(chunk_s)
                            if obj.get("usage"):
                                usage = obj["usage"]
                            choices = obj.get("choices") or []
                            if choices:
                                delta = choices[0].get("delta") or {}
                                piece = extract_sse_delta_text(delta)
                                if piece:
                                    now = time.perf_counter()
                                    if t_first is None:
                                        t_first = now
                                    elif prev_t is not None:
                                        itls.append((now - prev_t) * 1000.0)
                                    prev_t = now
                        t_end = time.perf_counter()
                        pt = int(usage.get("prompt_tokens") or 0)
                        ct = int(usage.get("completion_tokens") or max(1, len(itls) + 1))
                        ttft_val = (t_first - t0_req) * 1000.0 if t_first is not None else (t_end - t0_req) * 1000.0
                        dec_s = max(1e-6, (t_end - t_first) if t_first is not None else (t_end - t0_req))
                        dc_tps = max(0, ct - 1) / dec_s
                        with stats_lock:
                            s = ep_stats[ep["name"]]
                            s["reqs_ok"] += 1
                            s["prompt_toks"] += pt
                            s["comp_toks"] += ct
                            s["ttft_ms"].append(ttft_val)
                            s["itl_ms"].extend(itls[-256:])
                            s["dc_samples"].append((time.time(), dc_tps))
                    else:
                        data = json.loads(r.read().decode("utf-8"))
                        usage = data.get("usage") or {}
                        with stats_lock:
                            s = ep_stats[ep["name"]]
                            s["reqs_ok"] += 1
                            s["prompt_toks"] += int(usage.get("prompt_tokens") or 0)
                            s["comp_toks"] += int(usage.get("completion_tokens") or 0)
            except Exception:
                with stats_lock:
                    ep_stats[ep["name"]]["reqs_err"] += 1
                if not stop_evt.is_set():
                    time.sleep(2)

    threads: list[threading.Thread] = []
    for ep in ep_list:
        for _ in range(ep["workers"]):
            t = threading.Thread(target=ep_worker, args=(ep,), daemon=True)
            t.start()
            threads.append(t)

    if standalone:
        import torch  # type: ignore

        pairs = map_nvml_to_torch_devices(torch, gpu_ids)
        for _nvml_idx, torch_idx in pairs:
            t = threading.Thread(target=_standalone_stress_loop, args=(torch_idx, stop_evt, stress_errs), daemon=True)
            t.start()
            threads.append(t)

    gpu_filter = set(gpu_ids) if gpu_ids else None
    channels = None
    try:
        channels = MemoryChannels()
    except Exception:
        channels = None

    t_start = time.time()
    aborted = False
    abort_reason: str | None = None
    core_streak: dict[int, int] = {}
    junc_streak: dict[int, int] = {}
    missing_streak = 0
    next_xid_check = 10.0
    samples: dict[int, list[tuple[float, dict[str, Any]]]] = {}
    total_power: list[float] = []

    fan_ctx = FanGuard(gpu_ids, gddr6x_bin=gddr6x_bin) if (fan_guard and gpu_ids) else None
    try:
        if fan_ctx is not None:
            fan_ctx.__enter__()
        with csv_path.open("w", newline="", encoding="utf-8") as cf:
            writer = csv.writer(cf)
            writer.writerow(
                [
                    "elapsed_s",
                    "gpu_idx",
                    "core_c",
                    "junc_c",
                    "junc_source",
                    "hotspot_c",
                    "fan_pct",
                    "power_w",
                    "power_limit_w",
                    "gr_mhz",
                    "mem_mhz",
                    "pstate",
                    "util_pct",
                    "pwr_cap_active",
                    "hw_therm_thr",
                    "sw_therm_thr",
                    "hw_pwr_brake",
                    "vram_used_mib",
                    "clocks_event_active",
                ]
            )
            next_print = min(60, duration_s)
            while True:
                elapsed = time.time() - t_start
                if elapsed >= duration_s or stop_evt.is_set():
                    break
                rows, _ = query_gpus(gpu_filter=gpu_filter, gddr6x_bin=gddr6x_bin, channels=channels)
                seen_ids = {r["index"] for r in rows}
                if not rows or (gpu_filter is not None and not gpu_filter.issubset(seen_ids)):
                    missing_streak += 1
                    if missing_streak >= 5:
                        aborted = True
                        abort_reason = "Telemetry lost target GPU(s) for 5 consecutive ticks."
                        break
                else:
                    missing_streak = 0
                ptot = 0.0
                for r in rows:
                    idx = r["index"]
                    pw = r["power_w"] or 0.0
                    ptot += pw
                    writer.writerow(
                        [
                            round(elapsed, 1),
                            idx,
                            r["core_c"],
                            "" if r["junc_c"] is None else r["junc_c"],
                            r["junc_source"] or "",
                            "" if r["hotspot_c"] is None else r["hotspot_c"],
                            r["fan_pct"],
                            r["power_w"],
                            r["power_limit_w"],
                            r["gr_mhz"],
                            r["mem_mhz"],
                            r["pstate"] or "",
                            r["util_pct"],
                            int(r["pwr_cap_active"]),
                            int(r["hw_therm_thr"]),
                            int(r["sw_therm_thr"]),
                            int(r.get("hw_pwr_brake", False)),
                            "" if r.get("vram_used_mib") is None else r["vram_used_mib"],
                            r.get("clocks_event_active") or "",
                        ]
                    )
                    samples.setdefault(idx, []).append((elapsed, r))
                    if r["core_c"] is not None and r["core_c"] >= abort_core_c:
                        core_streak[idx] = core_streak.get(idx, 0) + 1
                        if core_streak[idx] >= 3:
                            aborted = True
                            abort_reason = f"GPU {idx} core reached {r['core_c']} C (>= {abort_core_c} C for 3s)"
                    else:
                        core_streak[idx] = 0
                    if r["junc_c"] is not None and r["junc_c"] >= abort_junc_c:
                        junc_streak[idx] = junc_streak.get(idx, 0) + 1
                        if junc_streak[idx] >= 3:
                            aborted = True
                            abort_reason = f"GPU {idx} VRAM junction reached {r['junc_c']:.1f} C (>= {abort_junc_c} C for 3s)"
                    else:
                        junc_streak[idx] = 0
                total_power.append(ptot)
                cf.flush()

                if elapsed >= next_xid_check:
                    if xids_before is not None:
                        xids_now = read_xid_count()
                        if xids_now is not None and xids_now > xids_before:
                            aborted = True
                            abort_reason = f"New kernel Xid detected mid-soak ({xids_before} -> {xids_now})"
                            break
                    next_xid_check += 10.0

                if stress_errs:
                    aborted = True
                    abort_reason = stress_errs[0]
                if aborted:
                    break

                if elapsed >= next_print:
                    t_str = " ".join(
                        f"G{r['index']}:{r['core_c']}C"
                        + (f"(V{r['junc_c']:.0f}C)" if r["junc_c"] is not None else "")
                        + f"/{r['gr_mhz'] or 0}MHz/{(r['power_w'] or 0.0):.0f}W"
                        for r in rows
                    )
                    print_fn(f"[{int(elapsed):4d}s/{duration_s}s] {ptot:5.0f}W | {t_str}")
                    next_print += 60
                time.sleep(1.0)
    finally:
        stop_evt.set()
        if fan_ctx is not None:
            fan_ctx.__exit__(None, None, None)
        if channels is not None:
            channels.close()

    actual_s = time.time() - t_start
    for t in threads:
        t.join(timeout=5)

    xids_after = read_xid_count()
    cnt_after = _snapshot_hw_counters(gpu_ids) if gpu_ids else {}
    counters_delta = _diff_hw_counters(cnt_before, cnt_after) if gpu_ids else {}
    xid_verified = xids_before is not None and xids_after is not None
    new_xids: int | None = (xids_after - xids_before) if xid_verified else None
    fail_reasons: list[str] = []
    if aborted and abort_reason:
        fail_reasons.append(abort_reason)
    if not xid_verified:
        fail_reasons.append("Kernel Xid counter unreadable (journalctl restricted or empty).")
    elif new_xids is not None and new_xids > 0:
        fail_reasons.append(f"Detected {new_xids} new kernel Xid event(s).")
    if stress_errs and not aborted:
        fail_reasons.append(stress_errs[0])
    if not samples:
        fail_reasons.append("No GPU telemetry samples collected.")
    for ep_name, st in ep_stats.items():
        tot_reqs = st["reqs_ok"] + st["reqs_err"]
        if st["reqs_ok"] == 0:
            fail_reasons.append(f"Endpoint '{ep_name}' completed 0 successful requests.")
        elif tot_reqs > 0 and (st["reqs_err"] / tot_reqs) >= 0.05:
            fail_reasons.append(f"Endpoint '{ep_name}' error rate {100.0 * st['reqs_err'] / tot_reqs:.1f}% >= 5.0%.")
    any_fail = bool(fail_reasons)

    gpu_summary: dict[str, Any] = {}
    for idx in sorted(samples.keys()):
        arr = samples[idx]
        cores = [r["core_c"] for _, r in arr if r["core_c"] is not None]
        juncs = [r["junc_c"] for _, r in arr if r["junc_c"] is not None]
        pwrs = [r["power_w"] for _, r in arr if r["power_w"] is not None]
        busy = [r for _, r in arr if (r["util_pct"] or 0) >= 50]
        busy_sm = sum(r["gr_mhz"] or 0 for r in busy) / len(busy) if busy else 0.0
        therm_thr = sum(1 for _, r in arr if r["hw_therm_thr"] or r["sw_therm_thr"])
        pwr_brake_n = sum(1 for _, r in arr if r.get("hw_pwr_brake", False))
        pwr_thr_pct = 100.0 * sum(1 for _, r in arr if r["pwr_cap_active"]) / max(1, len(arr))

        w_mid = [r["core_c"] for e, r in arr if actual_s - 900 <= e < actual_s - 600 and r["core_c"] is not None]
        w_end = [r["core_c"] for e, r in arr if e >= actual_s - 300 and r["core_c"] is not None]
        peak_core = max(cores) if cores else None
        mid_avg = sum(w_mid) / len(w_mid) if w_mid else (peak_core or 0.0)
        end_avg = sum(w_end) / len(w_end) if w_end else (peak_core or 0.0)
        drift = end_avg - mid_avg if (w_mid and w_end) else 0.0
        if therm_thr > 0:
            any_fail = True
            fail_reasons.append(f"GPU {idx} experienced {therm_thr} thermal-throttle sample(s).")
        if duration_s >= 1200 and drift >= 1.5:
            any_fail = True
            fail_reasons.append(f"GPU {idx} core temperature drifted {drift:+.2f} C in the last 10 min (>= 1.5 C ceiling).")

        j_end = [r["junc_c"] for e, r in arr if e >= actual_s - 300 and r["junc_c"] is not None]
        vram_used_vals = [r["vram_used_mib"] for _, r in arr if r.get("vram_used_mib") is not None]
        ignored_ev = {"", "None", "[N/A]", "0x0000000000000000", "0x0000000000000001"}
        throttle_events = sorted(
            {
                str(r.get("clocks_event_active") or "").strip()
                for _, r in arr
                if str(r.get("clocks_event_active") or "").strip() not in ignored_ev
            }
        )
        busy_active = [r for _, r in arr if (r.get("util_pct") or 0) >= 5 or r.get("pstate") in ("P0", "P1", "P2")]

        def _med_opt(vals: list[float]) -> float | None:
            if not vals:
                return None
            sv = sorted(vals)
            n = len(sv)
            return round(sv[n // 2] if n % 2 else (sv[n // 2 - 1] + sv[n // 2]) / 2.0, 1)

        gpu_summary[str(idx)] = {
            "last_5m_core_c": round(end_avg, 1) if cores else None,
            "peak_core_c": peak_core,
            "drift_last_10m_c": round(drift, 2),
            "last_5m_junc_c": round(sum(j_end) / len(j_end), 1) if j_end else (round(max(juncs), 1) if juncs else None),
            "peak_junc_c": round(max(juncs), 1) if juncs else None,
            "avg_power_w": round(sum(pwrs) / len(pwrs), 1) if pwrs else 0.0,
            "peak_power_w": round(max(pwrs), 1) if pwrs else 0.0,
            "busy_sm_mhz": round(busy_sm, 0),
            "busy_med_sm_mhz": _med_opt([float(r["gr_mhz"]) for r in busy_active if r.get("gr_mhz") is not None]),
            "busy_med_mem_mhz": _med_opt([float(r["mem_mhz"]) for r in busy_active if r.get("mem_mhz") is not None]),
            "busy_med_power_w": _med_opt([float(r["power_w"]) for r in busy_active if r.get("power_w") is not None]),
            "peak_vram_used_mib": max(vram_used_vals) if vram_used_vals else None,
            "throttle_events": throttle_events,
            "sw_pwr_cap_pct": round(pwr_thr_pct, 1),
            "hw_pwr_brake_samples": pwr_brake_n,
            "thermal_throttle_samples": therm_thr,
        }

    ep_summary: dict[str, Any] = {}
    for ep_name, st in ep_stats.items():
        ttfts = sorted(st["ttft_ms"])
        itls = sorted(st["itl_ms"])
        dc_samps = st["dc_samples"]
        drift_pct = None
        if len(dc_samps) >= 2:
            t_cut_first = t_start + min(600.0, actual_s * 0.5)
            t_cut_last = (t_start + actual_s) - min(600.0, actual_s * 0.5)
            first_vals = [v for ts_v, v in dc_samps if ts_v <= t_cut_first]
            last_vals = [v for ts_v, v in dc_samps if ts_v >= t_cut_last]
            if first_vals and last_vals:
                f_med = sorted(first_vals)[len(first_vals) // 2]
                l_med = sorted(last_vals)[len(last_vals) // 2]
                if f_med > 0:
                    drift_pct = round(100.0 * (l_med - f_med) / f_med, 2)
        ep_summary[ep_name] = {
            "reqs_ok": st["reqs_ok"],
            "reqs_err": st["reqs_err"],
            "prompt_toks": st["prompt_toks"],
            "comp_toks": st["comp_toks"],
            "ttft_med_ms": round(ttfts[len(ttfts) // 2], 1) if ttfts else None,
            "itl_med_ms": round(itls[len(itls) // 2], 2) if itls else None,
            "itl_p99_ms": round(itls[min(len(itls) - 1, int(0.99 * len(itls)))], 2) if itls else None,
            "itl_metric": "sse_chunk_gap_ms",
            "tok_s_drift_pct": drift_pct,
        }

    p0_active = detect_p0_active()
    read_pstate = NVML_PSTATE_0 if p0_active else NVML_PSTATE_2
    target_list = sorted(gpu_ids) if gpu_ids else sorted(samples.keys())
    idx_to_uuid: dict[int, str] = {}
    for idx in target_list:
        arr = samples.get(idx) or []
        for _, row in arr:
            u = str(row.get("uuid") or "").strip()
            if u:
                idx_to_uuid[idx] = u
                break
    target_gpu_uuids = [idx_to_uuid[idx] for idx in target_list if idx in idx_to_uuid]
    applied_offsets: dict[str, dict[str, Any]] = {}
    applied_offsets_by_uuid: dict[str, dict[str, Any]] = {}
    if target_list:
        try:
            with NVMLClient(tuple(target_list)) as nvml_off:
                for idx in target_list:
                    og, om, opl = nvml_off.read_offsets(idx, pstate=read_pstate)
                    cap_val = int(applied_caps[idx]) if (applied_caps and idx in applied_caps) else _read_locked_cap_mhz(idx)
                    entry_off: dict[str, Any] = {
                        "gpc_mhz": og,
                        "mem_mhz": om,
                        "pl_w": opl,
                        "cap_mhz": cap_val,
                    }
                    if idx in idx_to_uuid:
                        entry_off["uuid"] = idx_to_uuid[idx]
                        applied_offsets_by_uuid[idx_to_uuid[idx]] = dict(entry_off, index=idx)
                    applied_offsets[str(idx)] = entry_off
        except Exception:
            pass
    group_clock_skew = _compute_group_clock_skew(gpu_summary)
    summary = {
        "schema_version": 2,
        "timestamp_utc": ts,
        "duration_s": round(actual_s, 1),
        "standalone": standalone,
        "target_gpus": target_list,
        "target_gpu_uuids": target_gpu_uuids,
        "p0_active": p0_active,
        "applied_offsets": applied_offsets,
        "applied_offsets_by_uuid": applied_offsets_by_uuid,
        "aborted": aborted,
        "abort_reason": abort_reason,
        "fail_reasons": fail_reasons,
        "xid_verified": xid_verified,
        "new_xids": new_xids,
        "passed": not any_fail,
        "combined_power_w": {
            "avg": round(sum(total_power) / max(1, len(total_power)), 1),
            "peak": round(max(total_power, default=0.0), 1),
        },
        "group_clock_skew": group_clock_skew,
        "endpoints": ep_summary,
        "counters_delta": counters_delta,
        "gpus": gpu_summary,
        "csv_path": str(csv_path),
        "summary_path": str(summary_path),
    }
    chown_to_invoking_user(csv_path)
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    chown_to_invoking_user(summary_path)

    if summary["passed"] and actual_s >= 1800:
        receipt_path = resolve_user_home() / ".config/frieza/soak_pass.json"
        receipt_path.parent.mkdir(parents=True, exist_ok=True)
        receipt_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        chown_to_invoking_user(receipt_path)

    return summary
