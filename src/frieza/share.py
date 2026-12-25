"""Privacy-sanitized snapshots and shareable before/after SVG/PNG results cards."""
from __future__ import annotations

from datetime import datetime, timezone
from html import escape
import json
from pathlib import Path
import shutil
import subprocess
from typing import Any

from frieza import __version__
from frieza.thermals import chown_to_invoking_user, is_root, is_rtx_3090, resolve_user_home

REPO_URL = "https://github.com/TheInfamousJrod/frieza"
REPO_DISPLAY = "github.com/TheInfamousJrod/frieza"
SNAPSHOT_DIR = Path.home() / ".config/frieza/snapshots"


def snapshot_dir() -> Path:
    return resolve_user_home() / ".config/frieza/snapshots"

OPT_LABELS = {
    "tensor_unlock": "Tensor Core Unlock",
    "rebar": "32 GiB Resizable BAR1",
    "p0_unlock": "CUDA P0 Memory Lock",
    "p2p_driver": "BAR1 PCIe P2P + NVLink4",
    "cpu_governor": "CPU Performance Governor",
    "kernel_flags": "iommu=pt / pcie_aspm.policy=performance",
    "vf_profile": "V/F Undervolt + Clamp",
    "soak_certified": "30-Min Thermal Soak",
    "comm_patch": "Multi-GPU Comm Patch",
    "nccl_tune": "NCCL Tree AllReduce Graph",
}


def _avg(values: list[float | int | None]) -> float | None:
    clean = [float(v) for v in values if v is not None]
    return round(sum(clean) / len(clean), 1) if clean else None


def _max(values: list[float | int | None]) -> float | None:
    clean = [float(v) for v in values if v is not None]
    return round(max(clean), 1) if clean else None


def _min(values: list[float | int | None]) -> float | None:
    clean = [float(v) for v in values if v is not None]
    return round(min(clean), 1) if clean else None


def capture_snapshot(
    probe_data: dict[str, Any],
    bench_data: dict[str, Any] | None = None,
    label: str = "after",
    soak_data: dict[str, Any] | None = None,
    tok_s: float | None = None,
    tok_s_label: str = "",
) -> dict[str, Any]:
    """Build a strictly anonymized hardware snapshot (zero hostnames, IPs, usernames, or paths)."""
    gpus_3090 = [g for g in probe_data.get("gpus", []) if g.get("is_3090")]
    if not gpus_3090:
        gpus_3090 = probe_data.get("gpus", [])

    active_ids = [
        item["id"]
        for item in probe_data.get("optimizations", [])
        if item.get("status") == "ALREADY_ACTIVE"
    ]
    if soak_data:
        sx = soak_data.get("new_xids")
        if (
            soak_data.get("passed") is True
            and not soak_data.get("aborted")
            and sx == 0
            and not isinstance(sx, bool)
            and soak_data.get("xid_verified", True) is not False
            and float(soak_data.get("duration_s", 0)) >= 1800
            and "soak_certified" not in active_ids
        ):
            active_ids.append("soak_certified")

    bf16_tflops = None
    mem_bw_gbs = None
    if bench_data:
        has_3090_flag = any(g.get("is_3090") for g in probe_data.get("gpus", []))
        idx_3090 = {str(g["index"]) for g in gpus_3090}
        b_gpus = bench_data.get("gpus", {})
        if has_3090_flag and idx_3090:
            filtered = [v for k, v in b_gpus.items() if str(k) in idx_3090]
            vals_src = filtered or list(b_gpus.values())
        else:
            vals_src = list(b_gpus.values())
        bf16_tflops = _avg([v.get("bf16_tflops") for v in vals_src])
        mem_bw_gbs = _avg([v.get("d2d_gb_s") for v in vals_src])

    topo = probe_data.get("topology", {})
    bar1_mib = _min([g.get("bar1_mib") for g in gpus_3090])
    vram_peak_c = _max([g.get("junc_c") for g in gpus_3090])
    core_peak_c = _max([g.get("core_c") for g in gpus_3090])
    pstates = [g.get("pstate") for g in gpus_3090 if g.get("pstate")]
    mem_mhz_avg = _avg([g.get("mem_mhz") for g in gpus_3090])

    if soak_data and soak_data.get("gpus"):
        sk_vram = _max([g.get("peak_junc_c") for g in soak_data["gpus"].values()])
        sk_core = _max([g.get("peak_core_c") for g in soak_data["gpus"].values()])
        if sk_vram is not None:
            vram_peak_c = sk_vram
        if sk_core is not None:
            core_peak_c = sk_core

    xid_raw = probe_data.get("xid_count")
    if soak_data is not None:
        xid_raw = soak_data.get("new_xids") if soak_data.get("xid_verified", True) is not False else None
    elif bench_data is not None and "new_xids" in bench_data:
        xid_raw = bench_data.get("new_xids")
    xid_count: int | None = int(xid_raw) if (xid_raw is not None and not isinstance(xid_raw, bool)) else None

    has_3090 = any(g.get("is_3090") for g in probe_data.get("gpus", []))
    if has_3090:
        gpu_model = "RTX 3090"
    elif gpus_3090:
        gpu_model = str(gpus_3090[0].get("name", "GPU")).replace("NVIDIA GeForce ", "")
    else:
        gpu_model = "GPU"

    return {
        "schema_version": 1,
        "label": str(label)[:40],
        "captured_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d"),
        "gpu_count": len(gpus_3090),
        "gpu_model": gpu_model,
        "nvlink_pairs": int(topo.get("nvlink_pairs_count", 0)),
        "p2p_ok_pairs": int(topo.get("p2p_ok_3090_pairs", 0)),
        "p2p_total_pairs": int(topo.get("p2p_total_3090_pairs", 0)),
        "bar1_mib": int(bar1_mib) if bar1_mib is not None else None,
        "bf16_tflops": bf16_tflops,
        "mem_bw_gbs": mem_bw_gbs,
        "mem_pstate": "P0" if "p0_unlock" in active_ids else (pstates[0] if pstates else "P2"),
        "mem_mhz": int(round(mem_mhz_avg)) if mem_mhz_avg is not None else None,
        "core_peak_c": core_peak_c,
        "vram_peak_c": vram_peak_c,
        "power_limit_avg_w": _avg([g.get("power_limit_w") for g in gpus_3090]),
        "driver_version": str(probe_data.get("driver", {}).get("version") or "unknown"),
        "distro_family": str(probe_data.get("distro", {}).get("family") or "linux"),
        "xid_count": xid_count,
        "active_optimizations": sorted(set(active_ids)),
        "tok_s": round(float(tok_s), 1) if tok_s is not None else None,
        "tok_s_label": str(tok_s_label)[:40],
        "reference_baseline": False,
        "frieza_version": __version__,
        "repo_url": REPO_URL,
        "generator": {"tool": "frieza", "version": __version__, "repo_url": REPO_URL},
    }


def stock_reference_baseline(after: dict[str, Any]) -> dict[str, Any]:
    """Return a clean stock RTX 3090 baseline clearly marked as reference defaults."""
    n = max(1, int(after.get("gpu_count", 1)))
    p2p_total = int(after.get("p2p_total_pairs") or (n * (n - 1)))
    nvlink_pairs = int(after.get("nvlink_pairs", 0))
    is_3090 = is_rtx_3090(name=str(after.get("gpu_model", "RTX 3090")))
    return {
        "schema_version": 1,
        "label": "Stock 3090 Reference" if is_3090 else "Reference Baseline",
        "captured_utc": after.get("captured_utc", ""),
        "gpu_count": n,
        "gpu_model": after.get("gpu_model", "RTX 3090"),
        "nvlink_pairs": nvlink_pairs,
        "p2p_ok_pairs": nvlink_pairs * 2,
        "p2p_total_pairs": p2p_total,
        "bar1_mib": 256 if is_3090 else None,
        "bf16_tflops": (71.0 if (is_3090 and after.get("bf16_tflops") is not None) else None),
        "mem_bw_gbs": (845.0 if (is_3090 and after.get("mem_bw_gbs") is not None) else None),
        "mem_pstate": "P2" if is_3090 else after.get("mem_pstate", "P2"),
        "mem_mhz": 9501 if is_3090 else None,
        "core_peak_c": None,
        "vram_peak_c": None,
        "power_limit_avg_w": 350.0 if is_3090 else None,
        "driver_version": after.get("driver_version", ""),
        "distro_family": after.get("distro_family", "linux"),
        "xid_count": 0,
        "active_optimizations": [],
        "tok_s": None,
        "tok_s_label": "",
        "reference_baseline": True,
        "frieza_version": __version__,
        "repo_url": REPO_URL,
        "generator": {"tool": "frieza", "version": __version__, "repo_url": REPO_URL},
    }


def save_snapshot(snap: dict[str, Any], path: str | Path | None = None) -> Path:
    if path is None:
        sdir = snapshot_dir()
        sdir.mkdir(parents=True, exist_ok=True)
        safe = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in snap.get("label", "snap"))
        out = sdir / f"{safe}.json"
    else:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(snap, indent=2) + "\n", encoding="utf-8")
    chown_to_invoking_user(out)
    return out


def load_snapshot(path: str | Path) -> dict[str, Any]:
    p = Path(path).expanduser()
    if not p.exists() and not p.is_absolute() and p.parent == Path("."):
        cand = snapshot_dir() / p.name
        if cand.is_file():
            p = cand
    return json.loads(p.read_text(encoding="utf-8"))


def _fmt_bar1(mib: int | None) -> str:
    if mib is None:
        return "n/a"
    if mib >= 1024 and mib % 1024 == 0:
        return f"{mib // 1024} GiB"
    return f"{mib} MiB"


def compute_diff(before: dict[str, Any], after: dict[str, Any]) -> dict[str, Any]:
    metrics: list[dict[str, Any]] = []

    if before.get("bf16_tflops") and after.get("bf16_tflops"):
        b, a = float(before["bf16_tflops"]), float(after["bf16_tflops"])
        ratio = a / b if b > 0 else 1.0
        metrics.append(
            {
                "label": "BF16 Tensor Throughput",
                "before": f"{b:.1f} TFLOPS",
                "after": f"{a:.1f} TFLOPS",
                "delta": f"{ratio:.2f}x",
                "before_ratio": min(1.0, b / max(a, b, 1.0)),
                "after_ratio": min(1.0, a / max(a, b, 1.0)),
                "improved": a > b * 1.01,
                "regressed": a < b * 0.99,
            }
        )
    elif after.get("bf16_tflops"):
        a = float(after["bf16_tflops"])
        metrics.append(
            {
                "label": "BF16 Tensor Throughput",
                "before": "n/a",
                "after": f"{a:.1f} TFLOPS",
                "delta": "Measured",
                "before_ratio": 0.0,
                "after_ratio": 1.0,
                "improved": False,
                "regressed": False,
            }
        )

    if before.get("mem_bw_gbs") and after.get("mem_bw_gbs"):
        b, a = float(before["mem_bw_gbs"]), float(after["mem_bw_gbs"])
        pct = ((a - b) / b) * 100.0 if b > 0 else 0.0
        metrics.append(
            {
                "label": "GDDR6X D2D Bandwidth",
                "before": f"{b:.1f} GB/s",
                "after": f"{a:.1f} GB/s",
                "delta": f"{pct:+.1f}%",
                "before_ratio": min(1.0, b / max(a, b, 1.0)),
                "after_ratio": min(1.0, a / max(a, b, 1.0)),
                "improved": a > b * 1.005,
                "regressed": a < b * 0.995,
            }
        )
    elif after.get("mem_bw_gbs"):
        a = float(after["mem_bw_gbs"])
        metrics.append(
            {
                "label": "GDDR6X D2D Bandwidth",
                "before": "n/a",
                "after": f"{a:.1f} GB/s",
                "delta": "Measured",
                "before_ratio": 0.0,
                "after_ratio": 1.0,
                "improved": False,
                "regressed": False,
            }
        )

    if before.get("bar1_mib") and after.get("bar1_mib"):
        b, a = int(before["bar1_mib"]), int(after["bar1_mib"])
        if a == b:
            delta = "Unchanged"
        elif b > 0 and a >= b * 2:
            delta = f"{a // b}x"
        elif a >= 16384:
            delta = "Active"
        else:
            delta = f"{a - b:+} MiB"
        metrics.append(
            {
                "label": "PCIe BAR1 Aperture / GPU",
                "before": _fmt_bar1(b),
                "after": _fmt_bar1(a),
                "delta": delta,
                "before_ratio": min(1.0, max(0.06, b / max(a, b, 1))),
                "after_ratio": min(1.0, max(0.06, a / max(a, b, 1))),
                "improved": a > b,
                "regressed": a < b,
            }
        )

    if after.get("p2p_total_pairs", 0) > 0:
        tot = int(after["p2p_total_pairs"])
        bp = int(before.get("p2p_ok_pairs", 0))
        ap = int(after.get("p2p_ok_pairs", 0))
        metrics.append(
            {
                "label": "Directed GPU P2P Matrix",
                "before": f"{bp}/{tot} OK",
                "after": f"{ap}/{tot} OK",
                "delta": "Full P2P" if ap == tot else f"{ap - bp:+d} pairs",
                "before_ratio": bp / tot if tot else 0.0,
                "after_ratio": ap / tot if tot else 0.0,
                "improved": ap > bp,
                "regressed": ap < bp,
            }
        )

    if before.get("vram_peak_c") is not None and after.get("vram_peak_c") is not None:
        b, a = float(before["vram_peak_c"]), float(after["vram_peak_c"])
        diff_c = a - b
        metrics.append(
            {
                "label": "Peak VRAM Junction Temp",
                "before": f"{b:.0f} C",
                "after": f"{a:.0f} C",
                "delta": f"{diff_c:+.0f} C",
                "before_ratio": min(1.0, b / 100.0),
                "after_ratio": min(1.0, a / 100.0),
                "improved": a < b,
                "regressed": a > b,
            }
        )

    if before.get("tok_s") and after.get("tok_s"):
        b, a = float(before["tok_s"]), float(after["tok_s"])
        pct = ((a - b) / b) * 100.0 if b > 0 else 0.0
        lbl = f"Decode Speed ({after['tok_s_label']})" if after.get("tok_s_label") else "Decode Speed"
        metrics.append(
            {
                "label": lbl,
                "before": f"{b:.1f} tok/s",
                "after": f"{a:.1f} tok/s",
                "delta": f"{pct:+.1f}%",
                "before_ratio": min(1.0, b / max(a, b, 1.0)),
                "after_ratio": min(1.0, a / max(a, b, 1.0)),
                "improved": a > b,
                "regressed": a < b,
            }
        )
    elif after.get("tok_s"):
        a = float(after["tok_s"])
        lbl = f"Decode Speed ({after['tok_s_label']})" if after.get("tok_s_label") else "Decode Speed"
        metrics.append(
            {
                "label": lbl,
                "before": "n/a",
                "after": f"{a:.1f} tok/s",
                "delta": "Measured",
                "before_ratio": 0.0,
                "after_ratio": 1.0,
                "improved": False,
                "regressed": False,
            }
        )

    before_opts = set(before.get("active_optimizations", []))
    after_opts = set(after.get("active_optimizations", []))
    unlocked = sorted(after_opts - before_opts)
    all_active = sorted(after_opts)

    gpu_n = int(after.get("gpu_count", 1))
    nvl = int(after.get("nvlink_pairs", 0))
    if gpu_n <= 1:
        topo_summary = "Single GPU"
    elif nvl > 0:
        topo_summary = f"{nvl} NVLink4 pair{'s' if nvl != 1 else ''}"
    else:
        topo_summary = "Bridgeless PCIe"

    xid_val = after.get("xid_count")
    xid_out: int | None = int(xid_val) if (xid_val is not None and not isinstance(xid_val, bool)) else None
    return {
        "hardware_summary": f"{gpu_n}x {after.get('gpu_model', 'RTX 3090')} | {topo_summary}",
        "before_label": before.get("label", "Before"),
        "after_label": after.get("label", "After"),
        "reference_baseline": bool(before.get("reference_baseline", False)),
        "captured_utc": after.get("captured_utc", ""),
        "xid_count": xid_out,
        "metrics": metrics,
        "newly_unlocked": unlocked,
        "active_optimizations": all_active,
        "repo_url": REPO_URL,
    }


def render_svg_card(diff: dict[str, Any], title: str = "RTX 3090 Optimization Results") -> str:
    """Render a self-contained 1200x675 dark-slate SVG telemetry card with zero external assets."""
    W, H = 1200, 675
    metrics = diff.get("metrics", [])[:6]
    hw = escape(str(diff.get("hardware_summary", "RTX 3090")))
    b_lbl = escape(str(diff.get("before_label", "Before")))
    a_lbl = escape(str(diff.get("after_label", "After")))
    raw_title = str(title)
    if len(raw_title) > 46:
        raw_title = raw_title[:43].rstrip() + "..."
    ref_tag = " (reference)" if diff.get("reference_baseline") else ""
    raw_sub = f"{diff.get('hardware_summary', 'RTX 3090')}  |  {diff.get('before_label', 'Before')}{ref_tag} -> {diff.get('after_label', 'After')}"
    if len(raw_sub) > 88:
        raw_sub = raw_sub[:85].rstrip() + "..."
    xids = diff.get("xid_count")
    date_s = escape(str(diff.get("captured_utc", "")))
    if xids is None:
        xid_color, xid_bg, xid_txt = "#94a3b8", "#1e293b", "Xid n/a"
    elif int(xids) == 0:
        xid_color, xid_bg, xid_txt = "#22c55e", "#104024", "0 Xids"
    else:
        xid_color, xid_bg, xid_txt = "#f87171", "#4c1818", f"{int(xids)} Xids"

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
        "  <defs>",
        '    <linearGradient id="bg" x1="0" y1="0" x2="1" y2="1">',
        '      <stop offset="0%" stop-color="#0b1120"/>',
        '      <stop offset="100%" stop-color="#0f172a"/>',
        "    </linearGradient>",
        '    <linearGradient id="barAfter" x1="0" y1="0" x2="1" y2="0">',
        '      <stop offset="0%" stop-color="#16a34a"/>',
        '      <stop offset="100%" stop-color="#22c55e"/>',
        "    </linearGradient>",
        "  </defs>",
        f'  <rect width="{W}" height="{H}" fill="url(#bg)"/>',
        f'  <rect x="28" y="24" width="{W - 56}" height="{H - 48}" rx="18" fill="#111827" stroke="#1e293b" stroke-width="2"/>',
        # Top accent stripe
        f'  <rect x="28" y="24" width="{W - 56}" height="5" rx="2.5" fill="#38bdf8"/>',
        # Header
        '  <text x="64" y="82" fill="#38bdf8" font-family="ui-monospace, SFMono-Regular, Menlo, Consolas, monospace" font-size="16" font-weight="700" letter-spacing="2">FRIEZA</text>',
        f'  <text x="64" y="122" fill="#f1f5f9" font-family="Inter, system-ui, -apple-system, Segoe UI, sans-serif" font-size="34" font-weight="700">{escape(raw_title)}</text>',
        f'  <text x="64" y="152" fill="#94a3b8" font-family="ui-monospace, SFMono-Regular, Menlo, Consolas, monospace" font-size="15">{escape(raw_sub)}</text>',
        # Xid status pill
        f'  <rect x="980" y="68" width="152" height="36" rx="18" fill="{xid_bg}" stroke="{xid_color}" stroke-width="1.5"/>',
        f'  <text x="1056" y="92" text-anchor="middle" fill="{xid_color}" font-family="ui-monospace, SFMono-Regular, Menlo, Consolas, monospace" font-size="15" font-weight="700">{xid_txt}</text>',
        # Divider
        '  <line x1="64" y1="176" x2="1136" y2="176" stroke="#1e293b" stroke-width="1.5"/>',
    ]

    # Left column: metric comparison bars (x=64..770, supports up to 6 rows cleanly)
    if metrics:
        row_y = 202
        row_h = 62
        for m in metrics:
            raw_lbl = str(m["label"])
            if len(raw_lbl) > 30:
                raw_lbl = raw_lbl[:27].rstrip() + "..."
            lbl = escape(raw_lbl)
            bv = escape(str(m["before"]))
            av = escape(str(m["after"]))
            dv = escape(str(m["delta"]))
            br = max(0.03, min(1.0, float(m.get("before_ratio", 0.5))))
            ar = max(0.03, min(1.0, float(m.get("after_ratio", 1.0))))
            improved = bool(m.get("improved", False))
            regressed = bool(m.get("regressed", False))
            if improved:
                dc, db, bar_fill = "#22c55e", "#104024", "url(#barAfter)"
            elif regressed:
                dc, db, bar_fill = "#f59e0b", "#442f0e", "#f59e0b"
            else:
                dc, db, bar_fill = "#38bdf8", "#0c354e", "#38bdf8"
            bar_x = 64
            bar_w = 500
            parts.extend(
                [
                    f'  <text x="{bar_x}" y="{row_y}" fill="#e2e8f0" font-family="Inter, system-ui, sans-serif" font-size="15" font-weight="600">{lbl}</text>',
                    f'  <text x="{bar_x + bar_w}" y="{row_y}" text-anchor="end" fill="#94a3b8" font-family="ui-monospace, Menlo, Consolas, monospace" font-size="13.5">{bv} -&gt; <tspan fill="#f8fafc" font-weight="700">{av}</tspan></text>',
                    f'  <rect x="{bar_x}" y="{row_y + 10}" width="{bar_w}" height="9" rx="4.5" fill="#1e293b"/>',
                    f'  <rect x="{bar_x}" y="{row_y + 10}" width="{bar_w * br:.1f}" height="9" rx="4.5" fill="#64748b"/>',
                    f'  <rect x="{bar_x}" y="{row_y + 23}" width="{bar_w}" height="11" rx="5.5" fill="#1e293b"/>',
                    f'  <rect x="{bar_x}" y="{row_y + 23}" width="{bar_w * ar:.1f}" height="11" rx="5.5" fill="{bar_fill}"/>',
                    f'  <rect x="596" y="{row_y + 3}" width="130" height="32" rx="8" fill="{db}" stroke="{dc}" stroke-width="1.2"/>',
                    f'  <text x="661" y="{row_y + 24}" text-anchor="middle" fill="{dc}" font-family="ui-monospace, Menlo, Consolas, monospace" font-size="14" font-weight="700">{dv}</text>',
                ]
            )
            row_y += row_h
    else:
        parts.append(
            '  <text x="64" y="290" fill="#94a3b8" font-family="Inter, system-ui, sans-serif" font-size="20">Run frieza bench to include TFLOPS and bandwidth comparisons.</text>'
        )

    # Right column: Active optimizations checklist card
    parts.extend(
        [
            '  <rect x="764" y="198" width="372" height="378" rx="14" fill="#0f172a" stroke="#1e293b" stroke-width="1.5"/>',
            '  <text x="792" y="236" fill="#38bdf8" font-family="ui-monospace, Menlo, Consolas, monospace" font-size="14" font-weight="700" letter-spacing="1.2">ACTIVE OPTIMIZATIONS</text>',
        ]
    )
    active = diff.get("active_optimizations", [])
    newly = set(diff.get("newly_unlocked", []))
    opt_y = 274
    if active:
        for oid in active[:8]:
            name = escape(OPT_LABELS.get(oid, oid))
            is_new = oid in newly
            tag = "  NEW" if is_new and not diff.get("reference_baseline") else ""
            parts.append(
                f'  <circle cx="802" cy="{opt_y - 5}" r="10" fill="#104024" stroke="#22c55e" stroke-width="1.5"/>'
            )
            parts.append(
                f'  <path d="M 797 {opt_y - 5} L 800.5 {opt_y - 1.5} L 807 {opt_y - 9}" fill="none" stroke="#4ade80" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/>'
            )
            parts.append(
                f'  <text x="824" y="{opt_y}" fill="#e2e8f0" font-family="Inter, system-ui, sans-serif" font-size="16">{name}<tspan fill="#4ade80" font-size="12" font-weight="700">{tag}</tspan></text>'
            )
            opt_y += 37
    else:
        parts.append(
            '  <text x="792" y="280" fill="#94a3b8" font-family="Inter, system-ui, sans-serif" font-size="15">Stock baseline snapshot</text>'
        )

    # Footer
    parts.extend(
        [
            '  <line x1="64" y1="598" x2="1136" y2="598" stroke="#1e293b" stroke-width="1.5"/>',
            f'  <text x="64" y="628" fill="#38bdf8" font-family="ui-monospace, Menlo, Consolas, monospace" font-size="15" font-weight="600">{escape(REPO_DISPLAY)}</text>',
            f'  <text x="1136" y="628" text-anchor="end" fill="#64748b" font-family="ui-monospace, Menlo, Consolas, monospace" font-size="13">Frieza v{escape(__version__)}  |  Apache-2.0  |  {date_s}</text>',
            "</svg>",
        ]
    )
    return "\n".join(parts) + "\n"


def export_png(svg_path: str | Path, png_path: str | Path) -> tuple[bool, str]:
    """Best-effort local SVG -> PNG conversion without external required dependencies."""
    svg_p = Path(svg_path).resolve()
    png_p = Path(png_path).resolve()

    if shutil.which("rsvg-convert"):
        try:
            r = subprocess.run(
                ["rsvg-convert", "-w", "1200", "-h", "675", str(svg_p), "-o", str(png_p)],
                capture_output=True,
                text=True,
                timeout=30,
                check=False,
            )
            if r.returncode == 0 and png_p.exists():
                return True, "rsvg-convert"
        except (subprocess.SubprocessError, OSError):
            pass

    if shutil.which("inkscape"):
        try:
            r = subprocess.run(
                ["inkscape", str(svg_p), "--export-type=png", f"--export-filename={png_p}", "-w", "1200"],
                capture_output=True,
                text=True,
                timeout=30,
                check=False,
            )
            if r.returncode == 0 and png_p.exists():
                return True, "inkscape"
        except (subprocess.SubprocessError, OSError):
            pass

    try:
        import cairosvg  # type: ignore

        cairosvg.svg2png(url=str(svg_p), write_to=str(png_p), output_width=1200, output_height=675)
        if png_p.exists():
            return True, "cairosvg"
    except Exception:
        pass

    for browser in ("google-chrome", "chromium", "chromium-browser"):
        if shutil.which(browser):
            cmd = [
                browser,
                "--headless=new",
                "--disable-gpu",
                "--hide-scrollbars",
                "--force-device-scale-factor=1",
                "--window-size=1200,675",
                f"--screenshot={png_p}",
                svg_p.as_uri(),
            ]
            if is_root():
                cmd.insert(1, "--no-sandbox")
            try:
                r = subprocess.run(
                    cmd,
                    capture_output=True,
                    text=True,
                    timeout=30,
                    check=False,
                )
                if r.returncode == 0 and png_p.exists():
                    return True, browser
            except (subprocess.SubprocessError, OSError):
                continue

    return False, "No local SVG renderer found (rsvg-convert, inkscape, cairosvg, or chromium); SVG saved cleanly."


def format_share_text(diff: dict[str, Any]) -> str:
    b_lbl = diff.get("before_label", "Before")
    a_lbl = diff.get("after_label", "After")
    lines = [f"RTX 3090 optimization results ({diff.get('hardware_summary', 'RTX 3090')} | {b_lbl} -> {a_lbl}):"]
    if diff.get("reference_baseline"):
        lines.append("- Baseline: stock RTX 3090 reference defaults (not measured on this rig)")
    for m in diff.get("metrics", []):
        lines.append(f"- {m['label']}: {m['before']} -> {m['after']} ({m['delta']})")
    active = diff.get("active_optimizations") or []
    if active:
        names = ", ".join(OPT_LABELS.get(oid, oid) for oid in active)
        lines.append(f"- Active optimizations ({len(active)}): {names}")
    xids = diff.get("xid_count")
    xid_s = "Xid n/a" if xids is None else f"{xids} Xids"
    lines.append(f"- Stability: {xid_s}")
    lines.append("")
    lines.append(f"Scanned and tuned with Frieza v{__version__} (Apache-2.0): {REPO_URL}")
    return "\n".join(lines)
