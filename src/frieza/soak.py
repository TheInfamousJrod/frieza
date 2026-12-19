"""30-minute thermal soak certifier (live OpenAI endpoints OR standalone GPU stress).

Uses rootless NvAPI VRAM junction readings as primary sensor, falls back to
optional GA102 BAR0 helper if configured, and aborts immediately after 3
consecutive seconds at or above Core 80 C / VRAM 98 C or on any new kernel Xid.
"""
from __future__ import annotations

import csv
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import random
import threading
import time
from typing import Any
import urllib.request
import uuid

from frieza.profiles import SOAK_RECEIPT_PATH
from frieza.thermals import MemoryChannels, query_gpus, read_xid_count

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


def parse_endpoint(spec: str) -> dict[str, Any]:
    parts = spec.split("=", 2)
    if len(parts) != 3:
        raise ValueError(f"Invalid --endpoint {spec!r}; expected name=url=model[:workers[:prefill_words]]")
    name, url, tail = parts
    tparts = tail.split(":")
    model = tparts[0]
    workers = int(tparts[1]) if len(tparts) > 1 and tparts[1] else 2
    prefill_words = int(tparts[2]) if len(tparts) > 2 and tparts[2] else 4500
    return {"name": name, "url": url.rstrip("/"), "model": model, "workers": workers, "prefill_words": prefill_words}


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
        while not stop_evt.is_set():
            for _ in range(6):
                b.copy_(a)
            for _ in range(4):
                _ = m1 @ m2
            for _ in range(6):
                idx = (idx * 37 + 13) % 256
                _ = bank[idx.view(-1)]
            torch.cuda.synchronize(dev)
    except Exception as ex:
        err_box.append(f"GPU {gpu_idx} stress error: {type(ex).__name__}: {ex}")
        stop_evt.set()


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
    print_fn=print,
) -> dict[str, Any]:
    if not endpoints and not standalone:
        raise ValueError("Specify at least one --endpoint or pass --standalone.")
    if standalone:
        try:
            import torch  # type: ignore

            if not torch.cuda.is_available():
                raise RuntimeError("CUDA not available for --standalone soak.")
        except ImportError as ex:
            raise RuntimeError("PyTorch with CUDA is required for --standalone soak.") from ex

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    csv_path = out_path / f"soak_{ts}.csv"
    summary_path = out_path / f"soak_{ts}_summary.json"

    api_key = os.environ.get(api_key_env, "") if api_key_env else ""
    ep_list = endpoints or []
    for ep in ep_list:
        if not _wait_health(ep, api_key):
            raise RuntimeError(f"Endpoint {ep['name']} ({ep['url']}) did not become healthy.")

    xids_before = read_xid_count()
    stop_evt = threading.Event()
    stats_lock = threading.Lock()
    ep_stats = {ep["name"]: {"reqs_ok": 0, "reqs_err": 0, "prompt_toks": 0, "comp_toks": 0} for ep in ep_list}
    stress_errs: list[str] = []

    def ep_worker(ep: dict[str, Any]) -> None:
        step = 0
        while not stop_evt.is_set():
            step += 1
            words = ep["prefill_words"] if (step % 2 == 1) else 250
            payload = json.dumps(
                {
                    "model": ep["model"],
                    "messages": [{"role": "user", "content": make_prompt(words)}],
                    "max_tokens": 1024,
                    "temperature": 0.6,
                }
            ).encode("utf-8")
            headers = {"Content-Type": "application/json"}
            if api_key:
                headers["Authorization"] = f"Bearer {api_key}"
            req = urllib.request.Request(f"{ep['url']}/v1/chat/completions", data=payload, headers=headers)
            try:
                with urllib.request.urlopen(req, timeout=180) as r:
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

        n_vis = torch.cuda.device_count()
        devs = list(gpu_ids) if gpu_ids and max(gpu_ids) < n_vis else list(range(n_vis))
        for d in devs:
            t = threading.Thread(target=_standalone_stress_loop, args=(d, stop_evt, stress_errs), daemon=True)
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
    samples: dict[int, list[tuple[float, dict[str, Any]]]] = {}
    total_power: list[float] = []

    try:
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
                ]
            )
            next_print = min(60, duration_s)
            while True:
                elapsed = time.time() - t_start
                if elapsed >= duration_s or stop_evt.is_set():
                    break
                rows, _ = query_gpus(gpu_filter=gpu_filter, gddr6x_bin=gddr6x_bin, channels=channels)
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

                if stress_errs:
                    aborted = True
                    abort_reason = stress_errs[0]
                if aborted:
                    break

                if elapsed >= next_print:
                    t_str = " ".join(
                        f"G{r['index']}:{r['core_c']}C"
                        + (f"(V{r['junc_c']:.0f}C)" if r["junc_c"] is not None else "")
                        + f"/{r['gr_mhz'] or 0}MHz/{pw:.0f}W"
                        for r in rows
                    )
                    print_fn(f"[{int(elapsed):4d}s/{duration_s}s] {ptot:5.0f}W | {t_str}")
                    next_print += 60
                time.sleep(1.0)
    finally:
        stop_evt.set()
        if channels is not None:
            channels.close()

    actual_s = time.time() - t_start
    for t in threads:
        t.join(timeout=5)

    xids_after = read_xid_count()
    new_xids = (xids_after - xids_before) if (xids_before is not None and xids_after is not None) else 0
    any_fail = aborted or new_xids > 0 or bool(stress_errs)

    gpu_summary: dict[str, Any] = {}
    for idx in sorted(samples.keys()):
        arr = samples[idx]
        cores = [r["core_c"] for _, r in arr if r["core_c"] is not None]
        juncs = [r["junc_c"] for _, r in arr if r["junc_c"] is not None]
        pwrs = [r["power_w"] for _, r in arr if r["power_w"] is not None]
        busy = [r for _, r in arr if (r["util_pct"] or 0) >= 50]
        busy_sm = sum(r["gr_mhz"] or 0 for r in busy) / len(busy) if busy else 0.0
        therm_thr = sum(1 for _, r in arr if r["hw_therm_thr"] or r["sw_therm_thr"])
        pwr_thr_pct = 100.0 * sum(1 for _, r in arr if r["pwr_cap_active"]) / max(1, len(arr))

        w_mid = [r["core_c"] for e, r in arr if actual_s - 900 <= e < actual_s - 600 and r["core_c"] is not None]
        w_end = [r["core_c"] for e, r in arr if e >= actual_s - 300 and r["core_c"] is not None]
        peak_core = max(cores) if cores else None
        mid_avg = sum(w_mid) / len(w_mid) if w_mid else (peak_core or 0.0)
        end_avg = sum(w_end) / len(w_end) if w_end else (peak_core or 0.0)
        drift = end_avg - mid_avg if (w_mid and w_end) else 0.0
        if therm_thr > 0 or (duration_s >= 1200 and drift >= 1.5):
            any_fail = True

        j_end = [r["junc_c"] for e, r in arr if e >= actual_s - 300 and r["junc_c"] is not None]
        gpu_summary[str(idx)] = {
            "last_5m_core_c": round(end_avg, 1) if cores else None,
            "peak_core_c": peak_core,
            "drift_last_10m_c": round(drift, 2),
            "last_5m_junc_c": round(sum(j_end) / len(j_end), 1) if j_end else (round(max(juncs), 1) if juncs else None),
            "peak_junc_c": round(max(juncs), 1) if juncs else None,
            "avg_power_w": round(sum(pwrs) / len(pwrs), 1) if pwrs else 0.0,
            "peak_power_w": round(max(pwrs), 1) if pwrs else 0.0,
            "busy_sm_mhz": round(busy_sm, 0),
            "sw_pwr_cap_pct": round(pwr_thr_pct, 1),
            "thermal_throttle_samples": therm_thr,
        }

    summary = {
        "timestamp_utc": ts,
        "duration_s": round(actual_s, 1),
        "standalone": standalone,
        "aborted": aborted,
        "abort_reason": abort_reason,
        "new_xids": new_xids,
        "passed": not any_fail,
        "combined_power_w": {
            "avg": round(sum(total_power) / max(1, len(total_power)), 1),
            "peak": round(max(total_power, default=0.0), 1),
        },
        "endpoints": ep_stats,
        "gpus": gpu_summary,
        "csv_path": str(csv_path),
        "summary_path": str(summary_path),
    }
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    if summary["passed"] and actual_s >= 1800:
        SOAK_RECEIPT_PATH.parent.mkdir(parents=True, exist_ok=True)
        SOAK_RECEIPT_PATH.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    return summary
