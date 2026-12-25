"""Frieza CLI: Linux RTX 3090 LLM Optimization Suite."""
from __future__ import annotations

import argparse
from dataclasses import asdict, replace
import json
from pathlib import Path
import subprocess
import sys
from typing import Any
import urllib.error
import urllib.request

from frieza import __version__
from frieza.comm.patch_sglang import patch_sglang
from frieza.comm.patch_vllm import patch_vllm
from frieza.guard import run_guard
from frieza.nccl_tune import (
    CONTAINER_NCCL_GRAPH_PATH,
    DEFAULT_MIN_GAIN_PCT,
    default_nccl_graph_path,
    inspect_nccl_graph_xml,
    run_tune_nccl,
)
from frieza.nvml import NVMLClient
from frieza.probe import detect_humming_version, run_probe
from frieza.profiles import (
    MAX_MEM_OFFSET_P0,
    MAX_MEM_OFFSET_P2,
    SYSTEMD_SERVICE_PATH,
    apply_group,
    auto_detect_3090_indices,
    build_profiles,
    check_preapply_safety,
    collect_profile_status,
    detect_p0_active,
    generate_systemd_unit,
    has_valid_soak_receipt,
    install_systemd_unit,
    load_binning_specs,
    load_binning_specs_checked,
    parse_gpu_list,
    remove_systemd_unit,
    resolve_specs,
    validate_spec,
    validate_systemd_binary,
)
from frieza.share import (
    REPO_URL,
    capture_snapshot,
    compute_diff,
    export_png,
    format_share_text,
    load_snapshot,
    render_svg_card,
    save_snapshot,
    snapshot_dir,
    stock_reference_baseline,
)
from frieza.soak import parse_endpoint, run_soak
from frieza.stress import run_bench, run_tune
from frieza.thermals import chown_to_invoking_user, resolve_user_home
from frieza.ui import UI, visible_len as visible_len_safe
from frieza.unlocks import (
    apply_cpu_governor,
    apply_host_shm_memlock,
    apply_p0_unlock,
    apply_pcie_acs_disable,
    apply_pcie_relaxed_ordering,
    apply_persistence_mode,
    apply_rebar_modprobe,
    build_vbios_guide,
    plan_or_apply_kernel_flags,
    plan_p2p_driver,
    plan_tensor_unlock,
)

_RELEASE_API = "https://api.github.com/repos/TheInfamousJrod/frieza/releases/latest"


def _check_update(as_json: bool = False) -> int:
    """Opt-in network check against GitHub Releases latest tag (never runs automatically)."""
    req = urllib.request.Request(
        _RELEASE_API,
        headers={"Accept": "application/vnd.github+json", "User-Agent": f"frieza/{__version__}"},
    )
    try:
        with urllib.request.urlopen(req, timeout=5) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except (urllib.error.URLError, OSError, ValueError) as exc:
        msg = f"Update check failed: {exc}"
        if as_json:
            print(json.dumps({"error": msg}, indent=2))
        else:
            print(msg, file=sys.stderr)
        return 1
    latest = str(data.get("tag_name") or "").lstrip("v")
    url = str(data.get("html_url") or f"{REPO_URL}/releases")
    if not latest:
        msg = f"frieza v{__version__} (could not parse latest release tag)"
        if as_json:
            print(json.dumps({"current": __version__, "error": msg}, indent=2))
        else:
            print(msg)
        return 1

    def _ver_tuple(s: str) -> tuple[int, ...]:
        out: list[int] = []
        for p in s.split("."):
            digits = ""
            for ch in p:
                if ch.isdigit():
                    digits += ch
                else:
                    break
            out.append(int(digits) if digits else 0)
        return tuple(out)

    newer = _ver_tuple(latest) > _ver_tuple(__version__)
    if as_json:
        print(
            json.dumps(
                {
                    "current": __version__,
                    "latest": latest,
                    "update_available": newer,
                    "release_url": url,
                    "apt_command": "sudo apt update && sudo apt install --only-upgrade frieza",
                },
                indent=2,
            )
        )
    elif newer:
        print(f"Update available: v{__version__} -> v{latest}")
        print("Ubuntu/Debian APT: sudo apt update && sudo apt install --only-upgrade frieza")
        print(f"Release page: {url}")
    else:
        print(f"frieza v{__version__} is up to date (latest: v{latest}).")
    return 0


def _fmt_bar1(mib: int | None) -> str:
    if mib is None:
        return "n/a"
    if mib >= 1024 and mib % 1024 == 0:
        return f"{mib // 1024} GiB"
    return f"{mib} MiB"


def _render_doctor(ui: UI, data: dict[str, Any]) -> str:
    out: list[str] = []
    distro = data["distro"]
    boot = data["boot"]
    cpu = data["cpu"]
    drv = data["driver"]
    topo = data["topology"]
    g3090 = [g for g in data["gpus"] if g.get("is_3090")]
    opts = data["optimizations"]
    scored_opts = [o for o in opts if o["status"] not in ("OPTIONAL_ENGINE", "UNSUPPORTED_DRIVER", "NOT_APPLICABLE")]
    done = sum(1 for o in scored_opts if o["status"] == "ALREADY_ACTIVE")
    total_scored = max(1, len(scored_opts))

    omarchy_tag = " (Omarchy)" if distro["is_omarchy"] else ""
    meta = f"v{__version__} {ui.g.dot} Driver {drv['version'] or 'n/a'} {ui.g.dot} {'root' if data['is_root'] else 'user'}"
    out.append(ui.hero("RTX 3090 Optimization Suite", f"{distro['name']}{omarchy_tag}", meta_right=meta))
    out.append("")
    if not g3090:
        out.append(
            ui.card(
                "NO RTX 3090 DETECTED",
                ["Frieza targets Linux RTX 3090 (SM86) rigs. Host-level checks still ran; 3090-specific items are marked N/A."],
                accent="amber",
            )
        )
        out.append("")

    # Score & System overview card
    xid_n = data["xid_count"]
    xid_pill = (
        ui.pill(f"{ui.g.check} 0 Xids", "green")
        if xid_n == 0
        else (ui.pill(f"{xid_n} Xids", "red") if xid_n is not None else ui.pill("Xid n/a", "muted"))
    )
    sb_s = data["secure_boot"]
    ram_s = f"{cpu['ram_gib']} GiB" if cpu["ram_gib"] else "n/a"
    if cpu.get("dmi_ram"):
        dr = cpu["dmi_ram"]
        ram_s += f" ({dr['dimms']}x {dr['type']} @ {dr['configured_speed']})"
    nvl_pairs = topo["nvlink_pairs_count"]
    if len(g3090) == 1:
        nvl_s = "Single GPU"
    elif nvl_pairs:
        nvl_s = f"{nvl_pairs} NVLink4 pair{'s' if nvl_pairs != 1 else ''} {topo['nvlink_pairs']}"
    else:
        nvl_s = "None (bridgeless PCIe)"
    p2p_s = (
        f"{topo['p2p_ok_3090_pairs']}/{topo['p2p_total_3090_pairs']} OK"
        if (len(g3090) >= 2 and topo["p2p_total_3090_pairs"])
        else "n/a"
    )
    board_s = f"{cpu['board_vendor']} {cpu['board_name']}".strip()
    if cpu.get("bios_version"):
        board_s += f" (BIOS {cpu['bios_version']})"

    overview = [
        f"{ui.c('muted', 'Score')}       {ui.progress_bar(done, total_scored, bar_width=28)}   {xid_pill}",
        "",
        f"{ui.c('muted', 'Platform')}    {board_s or 'unknown'}",
        f"{ui.c('muted', 'RAM / CPU')}   {ram_s}  {ui.g.dot}  gov: {cpu['governor']}  {ui.g.dot}  EPP: {cpu['epp']}",
        f"{ui.c('muted', 'Boot')}        {boot['kind']}  {ui.g.dot}  initramfs: {distro['initramfs']}  {ui.g.dot}  SecureBoot: {sb_s}",
        f"{ui.c('muted', 'Topology')}    {len(g3090)}x RTX 3090  {ui.g.dot}  NVLink: {nvl_s}  {ui.g.dot}  P2P: {p2p_s}",
    ]
    if boot.get("has_btrfs_snapshots"):
        overview.append(f"{ui.c('muted', 'Snapshots')}   Snapper/Btrfs detected")
    if sb_s == "enabled":
        overview.append(f"{ui.c('muted', 'SecureBoot')}  Enabled (out-of-tree DKMS/P2P modules require MOK enrollment)")
    bg = data.get("boot_guard")
    if isinstance(bg, dict) and bg.get("status"):
        bg_st = str(bg["status"])
        bg_pill = (
            ui.pill("! BOOT RISK", "red")
            if bg_st == "DANGER_NEXT_BOOT_REGRESSION"
            else (ui.pill("OK", "green") if bg_st == "OK" else ui.pill(bg_st, "amber"))
        )
        overview.append(
            f"{ui.c('muted', 'Boot Guard')}  {bg_pill}  running {bg.get('running_kernel', '?')} -> next {bg.get('next_kernel', 'unknown')}"
        )
    overview.append(f"{ui.c('muted', 'Notes')}       VRAM = backside GDDR6X junction (98 C ceiling)  {ui.g.dot}  Xid = kernel GPU fault log (0 = clean)")
    out.append(ui.card("SYSTEM OVERVIEW", overview, accent="green" if done == total_scored else "border"))
    out.append("")

    # GPU table card (compact column set on narrow <= 95-col terminals)
    compact = ui.width < 96
    if compact:
        headers = ["GPU", "MODEL", "BAR1", "PCIE", "CORE", "VRAM", "PWR"]
        aligns = ["r", "l", "r", "l", "r", "r", "r"]
    else:
        headers = ["GPU", "MODEL", "BUS", "BAR1", "PCIE", "VBIOS", "CORE", "VRAM", "PWR"]
        aligns = ["r", "l", "l", "r", "l", "l", "r", "r", "r"]
    trows = []
    for g in data["gpus"]:
        core_s = f"{g['core_c']}C" if g["core_c"] is not None else "n/a"
        vram_val = f"{g['junc_c']:.0f}C" if g["junc_c"] is not None else "n/a"
        if g["junc_c"] is not None and g["junc_c"] >= 92:
            vram_val = ui.c("red", vram_val)
        elif g["junc_c"] is not None and g["junc_c"] >= 82:
            vram_val = ui.c("amber", vram_val)
        elif g["junc_c"] is not None:
            vram_val = ui.c("green", vram_val)
        pwr_s = f"{g['power_w']:.0f}/{g['power_limit_w'] or '?'}W" if g["power_w"] is not None else "n/a"
        bar1_s = _fmt_bar1(g["bar1_mib"])
        if g["is_3090"] and g["bar1_mib"] and g["bar1_mib"] >= 16384:
            bar1_s = ui.c("green", bar1_s)
        short_name = g["name"].replace("NVIDIA GeForce ", "")
        if compact:
            g_cur = str(g["pcie_gen"]).split("/", 1)[0]
            w_cur = str(g["pcie_width"]).split("/", 1)[0]
            trows.append([str(g["index"]), short_name, bar1_s, f"G{g_cur} {w_cur}", core_s, vram_val, pwr_s])
        else:
            trows.append(
                [
                    str(g["index"]),
                    short_name,
                    g["pci_bus_id"],
                    bar1_s,
                    f"G{g['pcie_gen']} {g['pcie_width']}",
                    g["vbios"],
                    core_s,
                    vram_val,
                    pwr_s,
                ]
            )
    out.append(
        ui.card(
            "DETECTED GPUS",
            ui.table(headers, trows, aligns=aligns),
            subtitle=f"{len(data['gpus'])} total {ui.g.dot} VRAM via rootless NvAPI",
        )
    )
    out.append("")

    # Optimization Eligibility Matrix (clean two-column layout, dynamic pill alignment)
    pill_col = max((visible_len_safe(ui.status_pill(o["status"])) for o in opts), default=13) + 2
    sum_pad = " " * pill_col
    opt_lines: list[str] = []
    for o in opts:
        pill = ui.status_pill(o["status"])
        pad = " " * max(1, pill_col - visible_len_safe(pill))
        opt_lines.append(f"{pill}{pad}{ui.bold(o['title'])}")
        opt_lines.append(f"{sum_pad}{ui.c('muted', o['summary'])}")
    out.append(ui.card("OPTIMIZATION MATRIX", opt_lines, accent="cyan"))
    ha = data.get("host_audit") or {}
    ha_warns = ha.get("warnings") or []
    if ha_warns:
        out.append("")
        wlines = [f"{ui.pill('! WARN', 'amber')} {w}" for w in ha_warns]
        out.append(ui.card("HOST & ENV WARNINGS", wlines, accent="amber"))
    ha_notes = ha.get("notes") or []
    if ha_notes:
        out.append("")
        nlines = [f"{ui.pill('INFO', 'cyan')} {n}" for n in ha_notes]
        out.append(ui.card("HOST NOTES", nlines, accent="cyan"))
    out.append("")
    from frieza.ui import wrap_ansi

    foot1 = (
        f"Next: ./frieza wizard (guided setup)  {ui.g.dot}  ./frieza plan (tiers)  {ui.g.dot}  ./frieza share (card)"
    )
    foot2 = "Monitor live with RigTop: https://github.com/TheInfamousJrod/rigtop"
    for fl in (foot1, foot2):
        for wln in wrap_ansi(fl, max(40, ui.width - 4)):
            out.append(f"  {ui.c('muted', wln)}")
    return "\n".join(out)


def _render_plan(ui: UI, data: dict[str, Any]) -> str:
    groups = [
        ("WARNING_NEXT_BOOT_REGRESSION", "WARNING: ACTION REQUIRED", "red"),
        ("WARNING_SMALL_BAR1_HANG_RISK", "WARNING: ACTION REQUIRED", "amber"),
        ("ELIGIBLE_NO_SUDO", "STEP 1: NO SUDO REQUIRED", "cyan"),
        ("OPTIONAL_ENGINE", "OPTIONAL: ENGINE COMMUNICATORS", "cyan"),
        ("ELIGIBLE_RUNTIME_SUDO", "STEP 2: RUNTIME SUDO (NO REBOOT)", "border"),
        ("ELIGIBLE_REBOOT_REQUIRED", "STEP 3: REBOOT REQUIRED", "border"),
        ("MANUAL_BIOS_OR_VBIOS", "STEP 4: MANUAL BIOS / VBIOS", "border"),
    ]
    out = [ui.hero("Action Plan", "Dry-run preview ordered by safety and privilege tier")]
    for status, title, acc in groups:
        items = [o for o in data["optimizations"] if o["status"] == status]
        if not items:
            continue
        lines: list[str] = []
        for o in items:
            lines.append(f"{ui.status_pill(status)}  {ui.bold(o['title'])}")
            lines.append(f"   {ui.c('muted', o['summary'])}")
            lines.append(f"   {ui.c('cyan', ui.g.arrow)} {o['command']}")
            lines.append("")
        out.append("")
        out.append(ui.card(title, lines[:-1], accent=acc))
    active = [o for o in data["optimizations"] if o["status"] == "ALREADY_ACTIVE"]
    if active:
        out.append("")
        out.append(ui.banner_unlocked(f"{len(active)} Optimization(s) Already Active", [o["title"] for o in active], badge="ACTIVE"))
    return "\n".join(out)


def _render_profile_status(ui: UI, st: dict[str, Any]) -> str:
    mode = "P0 unlocked" if st["p0_active"] else "P2 legacy"
    has_secondary = any(g.get("role") == "worker" for g in st["gpus"])
    rows = []
    for g in st["gpus"]:
        role_disp = "secondary" if g.get("role") == "worker" else "primary"
        if g["needs_reset"]:
            if has_secondary:
                rows.append([str(g["index"]), role_disp, "ERR", "-", "-", "-", "[GPU requires reset]"])
            else:
                rows.append([str(g["index"]), "ERR", "-", "-", "-", "[GPU requires reset]"])
            continue
        vram = f"{g['junc_c']:.0f}C" if g["junc_c"] is not None else "n/a"
        pwr = f"{g['power_w']:.0f}/{g['power_limit_w'] or '?'}W" if g["power_w"] is not None else "n/a"
        go = f"{g['gpc_offset_mhz']:+d}" if g["gpc_offset_mhz"] is not None else "n/a"
        mo = f"{g['mem_offset_mhz']:+d}" if g["mem_offset_mhz"] is not None else "n/a"
        clk = f"{g['gr_mhz'] or 0}/{g['mem_mhz'] or 0} ({go}/{mo})"
        if has_secondary:
            rows.append(
                [
                    str(g["index"]),
                    role_disp,
                    g["pstate"] or "-",
                    f"{g['core_c']}C" if g["core_c"] is not None else "n/a",
                    vram,
                    pwr,
                    clk,
                ]
            )
        else:
            rows.append(
                [
                    str(g["index"]),
                    g["pstate"] or "-",
                    f"{g['core_c']}C" if g["core_c"] is not None else "n/a",
                    vram,
                    pwr,
                    clk,
                ]
            )
    if has_secondary:
        lines = ui.table(
            ["GPU", "TIER", "PST", "CORE", "VRAM", "POWER", "GR/MEM MHz (GPC/MEM OFF)"],
            rows,
            aligns=["r", "l", "c", "r", "r", "r", "l"],
        )
        subtitle = f"{mode} {ui.g.dot} Primary {st['main_total_w']:.0f}W {ui.g.dot} Secondary {st['worker_total_w']:.0f}W"
    else:
        lines = ui.table(
            ["GPU", "PST", "CORE", "VRAM", "POWER", "GR/MEM MHz (GPC/MEM OFF)"],
            rows,
            aligns=["r", "c", "r", "r", "r", "l"],
        )
        subtitle = f"{mode} {ui.g.dot} Total {st['total_w']:.0f}W"
    if st["advisories"]:
        lines.append("")
        for a in st["advisories"]:
            lines.append(f"{ui.pill('TIP', 'amber')} {a}")
    return ui.card("GPU PROFILE STATUS", lines, subtitle=subtitle)


def _render_upstream_guide(ui: UI, target: str, res: dict[str, Any]) -> str:
    lines = [f"{ui.c('cyan', ui.g.arrow)} {cmd}" for cmd in res["commands"]]
    if res.get("initramfs_content"):
        lines.extend(["", ui.c("muted", f"Generated {res.get('initramfs_config', '')}:"), *str(res["initramfs_content"]).splitlines()])
    lines.append("")
    lines.extend(ui.c("muted", n) for n in res["notes"])
    return ui.card(f"UPSTREAM GUIDE: {target.upper()}", lines, accent="cyan")


def _render_apply_result(ui: UI, target: str, res: dict[str, Any], dry: bool, needs_root: bool = False) -> str:
    if res.get("status") == "unlocked":
        return ui.banner_unlocked(target, [f"Target: {res.get('target', 'system')}"] + res.get("notes", []))
    lines = [f"Status : {res.get('status')}", f"Target : {res.get('target', '')}"]
    if res.get("preview"):
        lines.extend(["", *str(res["preview"]).splitlines()])
    if res.get("notes"):
        lines.extend(["", *(ui.c("muted", n) for n in res["notes"])])
    if res.get("status") in ("preview", "manual"):
        lines.extend(["", ui.c("amber", "Not auto-applied on this bootloader; run the command above manually.")])
    elif dry:
        cmd_hint = f"sudo ./frieza apply {target} --yes" if needs_root else f"./frieza apply {target} --yes"
        lines.extend(["", ui.c("amber", f"Dry-run preview. Run `{cmd_hint}` to apply.")])
    return ui.card(f"APPLY {target.upper()}", lines, accent="cyan")


def _render_bench_result(ui: UI, res: dict[str, Any]) -> str:
    new_xids = res.get("new_xids")
    xids_bad = new_xids is not None and new_xids > 0
    rows = []
    for k, v in res["gpus"].items():
        rows.append(
            [
                k,
                f"{v['bf16_tflops']:.1f}",
                f"{v['fp16_tflops']:.1f}",
                f"{v['d2d_gb_s']:.1f} GB/s",
                f"{v['mid_pstate'] or '-'} @ {v['mid_mem_mhz'] or 0}",
                f"{v['junc_c']:.0f}C" if v["junc_c"] is not None else "n/a",
            ]
        )
    lines = ui.table(["GPU", "BF16 TF", "FP16 TF", "D2D BW", "MID-LOAD MEM", "VRAM"], rows)
    dma = res.get("pcie_dma", {})
    xid_s = "n/a" if new_xids is None else str(new_xids)
    if dma:
        lines.append("")
        fg = next(iter(res["gpus"]), "0")
        bidir_s = f"  {ui.g.dot}  BiDir {dma.get('bidir_gb_s', 0):.1f} GB/s" if "bidir_gb_s" in dma else ""
        lines.append(f"PCIe DMA (G{fg}): H2D {dma.get('h2d_gb_s', 0):.1f} GB/s  {ui.g.dot}  D2H {dma.get('d2h_gb_s', 0):.1f} GB/s{bidir_s}  {ui.g.dot}  New Xids: {xid_s}")
    p2p_pairs = res.get("p2p_pairs")
    if isinstance(p2p_pairs, list) and p2p_pairs:
        ok_n = sum(1 for p in p2p_pairs if isinstance(p, dict) and p.get("can_access_peer"))
        bws = [float(p["bw_gb_s"]) for p in p2p_pairs if isinstance(p, dict) and isinstance(p.get("bw_gb_s"), (int, float))]
        if bws:
            lines.append(f"P2P matrix ({ok_n}/{len(p2p_pairs)} OK): {min(bws):.1f}-{max(bws):.1f} GB/s")
        else:
            lines.append(f"P2P matrix ({ok_n}/{len(p2p_pairs)} OK): PCIe P2P disabled by stock driver")
    elif isinstance(p2p_pairs, dict) and p2p_pairs:
        bws = [float(v) for v in p2p_pairs.values() if isinstance(v, (int, float))]
        if bws:
            lines.append(f"P2P matrix ({len(bws)} directed pair(s)): {min(bws):.1f}-{max(bws):.1f} GB/s")
    cd = res.get("counters_delta") or {}
    if cd:
        pr_tot = sum(v["pcie_replay_delta"] for v in cd.values() if v.get("pcie_replay_delta") is not None)
        nl_tot = sum(v["nvlink_err_delta"] for v in cd.values() if v.get("nvlink_err_delta") is not None)
        lines.append(f"Error deltas: PCIe replays +{pr_tot}  {ui.g.dot}  NVLink CRC/replay +{nl_tot}")
    if new_xids is None:
        lines.append(
            ui.c(
                "amber",
                "Note: Xid count unavailable (user lacks journalctl/dmesg read access or running inside Docker); benchmark metrics above are valid.",
            )
        )
    if xids_bad:
        return ui.card("BENCH WARNING: NEW XIDS DETECTED", lines, accent="red")
    return ui.banner_unlocked("Hardware Benchmark Complete", lines, badge="BENCH", raw_lines=True)


def _render_tune_result(ui: UI, res: dict[str, Any]) -> str:
    if res.get("status") == "dry-run":
        lines = [
            f"GPUs          : {res.get('gpu_ids')}",
            f"Memory mode   : {'P0 unlocked' if res.get('p0_active') else 'P2 legacy'}",
            f"GPC steps MHz : {res.get('gpc_steps_mhz')}",
            f"MEM steps MHz : {res.get('mem_steps_mhz')}",
            f"Step duration : {res.get('duration_per_step_s')}s (est. total ~{res.get('estimated_total_s')}s)",
        ]
        return ui.card("TUNE DRY-RUN", lines, accent="cyan")
    rows = []
    for k, v in (res.get("gpus") or {}).items():
        hist = v.get("history") or []
        rej = next((h.get("reject_reason", "") for h in hist if h.get("reject_reason")), "")
        rows.append([str(k), f"+{v.get('best_gpc_mhz', 0)} MHz", f"+{v.get('best_mem_mhz', 0)} MHz", rej or "clean"])
    lines = ui.table(["GPU", "BEST GPC", "BEST MEM", "NOTES"], rows, aligns=["r", "r", "r", "l"])
    lines.append("")
    lines.append("Saved: ~/.config/frieza/binning.json")
    lines.append("Next: apply with `sudo ./frieza profile balanced --from-binning` (then verify with a 30-min soak).")
    return ui.banner_unlocked("Per-Card Binning Complete", lines, badge="TUNED", raw_lines=True)


def _render_tune_nccl_result(ui: UI, res: dict[str, Any]) -> str:
    status = res.get("status")
    if status == "dry-run":
        sz_s = ", ".join(s["size_name"] for s in (res.get("sizes") or []))
        lines = [
            f"GPUs          : {res.get('gpus')} (TP={res.get('tp')})",
            f"Dtype         : {res.get('dtype')}",
            f"Payload sizes : {sz_s}",
            f"Gate size     : {res.get('gate_size')} (min gain +{res.get('min_gain_pct')}%)",
            f"Output path   : {res.get('out_path')}",
            "",
            *(res.get("phases") or []),
        ]
        return ui.card("TUNE-NCCL DRY-RUN", lines, accent="cyan")

    if status in ("reverted", "not_found"):
        return ui.card("TUNE-NCCL REVERT", [str(res.get("message") or "")], accent="cyan")

    rows: list[list[str]] = []
    for r in res.get("rows") or []:
        def_s = f"{r['default_us']:.1f} us" if r.get("default_us") is not None else "n/a"
        tr_s = f"{r['tree_us']:.1f} us" if r.get("tree_us") is not None else "n/a"
        gr_s = f"{r['graph_us']:.1f} us" if r.get("graph_us") is not None else "n/a"
        gain_s = f"{r['graph_gain_pct']:+.1f}%" if r.get("graph_gain_pct") is not None else (
            f"{r['tree_gain_pct']:+.1f}% (tree)" if r.get("tree_gain_pct") is not None else "n/a"
        )
        bw_val = r.get("graph_busbw_gbs") if r.get("graph_busbw_gbs") is not None else r.get("default_busbw_gbs")
        bw_s = f"{bw_val:.1f} GB/s" if bw_val is not None else "n/a"
        rows.append([str(r.get("size_name", "")), def_s, tr_s, gr_s, gain_s, bw_s])

    lines: list[str] = []
    if rows:
        lines.extend(
            ui.table(
                ["SIZE", "DEFAULT", "FORCED TREE", "GRAPH FILE", "GAIN", "BUSBW"],
                rows,
                aligns=["l", "r", "r", "r", "r", "r"],
            )
        )
        lines.append("")

    gs = res.get("graph_summary") or {}
    if gs:
        lines.append(
            f"Ring rewrite  : speedintra {gs.get('ring_speedintra_before'):g} -> {gs.get('ring_speedintra_after'):g}, "
            f"speedinter {gs.get('ring_speedinter_before'):g} -> {gs.get('ring_speedinter_after'):g} "
            f"(Tree {gs.get('tree_speedintra'):g}/{gs.get('tree_speedinter'):g} untouched)"
        )
    if res.get("default_us") is not None and res.get("graph_us") is not None and res.get("gain_pct") is not None:
        lines.append(
            f"Gate ({res.get('gate_size')}) : {res['default_us']:.1f} -> {res['graph_us']:.1f} us "
            f"({res['gain_pct']:+.2f}%, {res.get('speedup_x', 1.0):.2f}x, threshold +{res.get('min_gain_pct')}%)"
        )
    xid_s = "n/a" if res.get("new_xids") is None else str(res.get("new_xids"))
    ag_s = "PASS" if res.get("int8_allgather_ok") else "FAIL"
    bc_s = "PASS" if res.get("broadcast_ok") else "FAIL"
    pr_s = "PASS" if res.get("parity_ok") else "FAIL"
    lines.append(f"Validation    : int8 AllGather {ag_s}  {ui.g.dot}  Broadcast {bc_s}  {ui.g.dot}  BF16/FP16 Parity {pr_s}  {ui.g.dot}  New Xids: {xid_s}")

    for reason in res.get("reasons") or []:
        lines.append(ui.c("amber", f"Reason: {reason}"))
    for note in res.get("notes") or []:
        lines.append(ui.c("muted", str(note)))

    if res.get("enabled"):
        return ui.banner_unlocked("NCCL Tree AllReduce Graph Enabled", lines, badge="TUNED", raw_lines=True)
    new_xids = res.get("new_xids")
    accent = "red" if (new_xids is not None and new_xids > 0) else "amber"
    return ui.card("TUNE-NCCL: STOCK NCCL REMAINS ACTIVE", lines, accent=accent)


def _render_guard_result(ui: UI, res: dict[str, Any]) -> str:
    st = str(res.get("status") or "UNKNOWN")
    lines = [
        f"Bootloader     : {res.get('bootloader', 'unknown')}",
        f"Running kernel : {res.get('running_kernel', 'unknown')}",
        f"Next kernel    : {res.get('next_kernel', 'unknown')} ({res.get('next_kernel_source', '')})",
        f"Reboot pending : {'yes' if res.get('reboot_required') else 'no'}"
        + (f" ({', '.join(res.get('reboot_required_pkgs') or [])})" if res.get("reboot_required_pkgs") else ""),
        f"APT holds      : {', '.join(res.get('apt_holds') or []) or 'none'}",
        "",
    ]
    rmods = res.get("running_modules") or {}
    nmods = res.get("next_modules") or {}
    rows = []
    for mod in ("nvidia", "nvidia-uvm", "gpu_unlock"):
        rk = (rmods.get(mod) or {}).get("kind", "missing")
        nk = (nmods.get(mod) or {}).get("kind", "unknown")
        rp = (rmods.get(mod) or {}).get("path") or "-"
        np = (nmods.get(mod) or {}).get("path") or "-"
        rows.append([mod, rk, nk, Path(rp).parent.name if rp != "-" else "-", Path(np).parent.name if np != "-" else "-"])
    lines.extend(ui.table(["MODULE", "RUNNING", "NEXT BOOT", "RUN DIR", "NEXT DIR"], rows, aligns=["l", "l", "l", "l", "l"]))

    if res.get("dkms"):
        lines.append("")
        d_str = ", ".join(f"{d['module']}/{d['version']}@{d['kernel']}({d['state']})" for d in res["dkms"][:6])
        lines.append(f"DKMS           : {d_str}")

    if res.get("regressions"):
        lines.append("")
        for reg in res["regressions"]:
            lines.append(ui.c("red", f"! {reg}"))
    if res.get("warnings"):
        lines.append("")
        for w in res["warnings"]:
            lines.append(ui.c("amber", f"! {w}"))
    if res.get("remediations"):
        lines.append("")
        for rem in res["remediations"]:
            lines.append(ui.c("cyan", f"{ui.g.arrow} {rem}"))

    if st == "DANGER_NEXT_BOOT_REGRESSION":
        return ui.card("BOOT GUARD: NEXT-BOOT REGRESSION DETECTED", lines, accent="red")
    if st == "OK":
        return ui.banner_unlocked("Next-Boot Kernel & GPU Modules Verified", lines, badge="GUARD", raw_lines=True)
    return ui.card(f"BOOT GUARD ({st})", lines, accent="amber")


def _render_soak_result(ui: UI, res: dict[str, Any]) -> str:
    xid_s = "n/a" if res.get("new_xids") is None else str(res["new_xids"])
    lines = [f"Duration: {res['duration_s']}s  {ui.g.dot}  Avg/Peak: {res['combined_power_w']['avg']:.0f}/{res['combined_power_w']['peak']:.0f}W  {ui.g.dot}  New Xids: {xid_s}"]
    for idx, gs in res["gpus"].items():
        j_s = f"VRAM {gs['last_5m_junc_c']:.0f}/{gs['peak_junc_c']:.0f}C" if gs["peak_junc_c"] is not None else "VRAM n/a"
        brk_s = f"  {ui.g.dot}  PwrBrake {gs['hw_pwr_brake_samples']}" if gs.get("hw_pwr_brake_samples") else ""
        lines.append(f"GPU {idx}: Core pk {gs['peak_core_c']}C (drift {gs['drift_last_10m_c']:+.2f}C)  {ui.g.dot}  {j_s}  {ui.g.dot}  {gs['busy_sm_mhz']:.0f} MHz{brk_s}")
    for ep_n, es in (res.get("endpoints") or {}).items():
        if es.get("ttft_med_ms") is not None:
            lines.append(
                f"EP {ep_n}: ok={es['reqs_ok']} err={es['reqs_err']}  {ui.g.dot}  TTFT {es['ttft_med_ms']}ms  "
                f"{ui.g.dot}  SSE chunk gap {es['itl_med_ms']}/{es['itl_p99_ms']}ms (med/p99)  {ui.g.dot}  drift {es['tok_s_drift_pct']}%"
            )
    if res.get("summary_path"):
        lines.append(f"Summary JSON: {res['summary_path']}")
    for reason in res.get("fail_reasons", []):
        lines.append(ui.c("red", f"Reason: {reason}"))
    return ui.banner_unlocked("Thermal Soak Passed", lines, badge="PASS") if res["passed"] else ui.card("THERMAL SOAK FAILED", lines, accent="red")


def _render_env_profile(ui: UI, info: dict[str, Any]) -> str:
    lines = [f"export {k}={v}" for k, v in info["env"].items()]
    lines.extend(f"unset {k}" for k in info["unset"])
    if info["notes"]:
        lines.append("")
        lines.extend(ui.c("muted", n) for n in info["notes"])
    return ui.card(f"ENV PROFILE: {info['engine'].upper()} (TP={info['tp']})", lines, accent="cyan")


def _render_docker_args(ui: UI, info: dict[str, Any]) -> str:
    lines = list(info["flags"])
    if info["notes"]:
        lines.append("")
        lines.extend(ui.c("muted", n) for n in info["notes"])
    return ui.card(f"DOCKER ARGS (TP={info['tp']})", lines, accent="cyan")


def _render_sudo_policy(ui: UI) -> str:
    lines = [
        f"{ui.pill('prompt', 'amber')}  Default: runs zero-sudo actions directly and asks before invoking sudo with a preview.",
        f"{ui.pill('none', 'green')}    Zero-sudo only: never invokes sudo; prints copy-paste commands for root actions.",
        "",
        ui.c("muted", "Note: NOPASSWD sudoers rules on a Python CLI with path flags are equivalent to unrestricted root and were removed."),
        ui.c("muted", "All mutating commands support --dry-run and create timestamped backups before editing."),
    ]
    return ui.card("SUDO POLICY", lines, accent="cyan")


def _render_comm_info(ui: UI) -> str:
    lines = [
        ui.bold("Works for both NVLink4 pairs and bridgeless PCIe-only RTX 3090 rigs."),
        "",
        f"{ui.pill('BEST', 'green')}  NVLink4 pairs: TP2_NVLINK, TP4_HIERAR (BAR1-P2P), and TP6/TP8_PAIR_HIER.",
        f"{ui.pill('GOOD', 'cyan')}  Bridgeless PCIe: PCIE_COMM uses pinned /dev/shm + Copy-Engine DMA (zero bridges, zero P2P).",
        "",
        f"  vLLM   : frieza comm install --engine vllm   --target-dir /path/to/vllm",
        f"  SGLang : frieza comm install --engine sglang --target-dir /path/to/sglang",
        f"  Revert : frieza comm revert  --engine <vllm|sglang> --target-dir <path>",
    ]
    return ui.card("MULTI-GPU COMMUNICATOR", lines, accent="cyan")


def _order_nvlink_adjacent(selected: list[int], nvlink_pairs: list[Any]) -> list[int]:
    """Place complete NVLink pairs adjacent before any remaining unpaired GPUs."""
    sel_set = set(selected)
    ordered: list[int] = []
    used: set[int] = set()
    for pair in nvlink_pairs:
        if not isinstance(pair, (list, tuple)) or len(pair) != 2:
            continue
        a, b = int(pair[0]), int(pair[1])
        if a in sel_set and b in sel_set and a not in used and b not in used:
            ordered.extend([a, b])
            used.update((a, b))
    for g in selected:
        if g not in used:
            ordered.append(g)
    return ordered


def build_env_profile(
    engine: str,
    probe: dict[str, Any],
    tp: int | None = None,
    gpus: tuple[int, ...] = (),
    nccl_graph_path: Path | None = None,
) -> dict[str, Any]:
    """Generate zero-sudo recommended environment variables for an inference engine."""
    g3090 = [g for g in probe.get("gpus", []) if g.get("is_3090")]
    topo = probe.get("topology") or {}
    if gpus:
        selected = list(gpus)
    else:
        raw_sel = [g["index"] for g in g3090]
        selected = _order_nvlink_adjacent(raw_sel, topo.get("nvlink_pairs") or [])
    if tp is not None and tp > 0:
        world = tp
    else:
        n_sel = len(selected)
        if n_sel >= 8:
            world = 8
        elif n_sel >= 6:
            world = 6
        elif n_sel >= 4:
            world = 4
        elif n_sel >= 2:
            world = 2
        else:
            world = 1
    p2p_ok = int(topo.get("p2p_ok_3090_pairs") or 0)
    p2p_tot = int(topo.get("p2p_total_3090_pairs") or 0)
    has_full_p2p = p2p_tot > 0 and p2p_ok == p2p_tot
    active_sel = set(selected[:world])
    raw_pairs = topo.get("nvlink_pairs") or []
    sel_nvl_pairs = [
        (int(p[0]), int(p[1]))
        for p in raw_pairs
        if isinstance(p, (list, tuple)) and len(p) == 2 and int(p[0]) in active_sel and int(p[1]) in active_sel
    ]
    nvl_pairs = len(sel_nvl_pairs)

    env: dict[str, str] = {"CUDA_DEVICE_ORDER": "PCI_BUS_ID"}
    unset: list[str] = []
    notes: list[str] = []
    if selected:
        env["CUDA_VISIBLE_DEVICES"] = ",".join(str(i) for i in selected[:world])
    if world >= 2:
        env["NCCL_IB_DISABLE"] = "1"
        if engine == "sglang":
            unset.append("PYTORCH_CUDA_ALLOC_CONF")
            notes.append("Avoid expandable_segments:True on SGLang TP >= 2 so PyTorch-allocator CUDA IPC/graphs stay intact.")
        elif engine == "vllm":
            notes.append(
                "expandable_segments:True is safe on vLLM long-context with Frieza's raw cudaMalloc communicators "
                "(unset only for SGLang or PyTorch-allocator custom IPC)."
            )
        else:
            unset.append("PYTORCH_CUDA_ALLOC_CONF")
            notes.append("Avoid expandable_segments:True when an engine relies on PyTorch-allocator CUDA IPC.")
        if has_full_p2p:
            env["NCCL_P2P_LEVEL"] = "SYS"
        graph_file = nccl_graph_path if nccl_graph_path is not None else default_nccl_graph_path()
        if graph_file.is_file():
            g_info = inspect_nccl_graph_xml(graph_file)
            if g_info is None:
                notes.append(
                    f"Ignored invalid NCCL graph file at {graph_file} (re-run `frieza tune-nccl` or `frieza tune-nccl --revert`)."
                )
            else:
                graph_devs = set(g_info["devs"])
                graph_uuids = [u.lower() for u in (g_info.get("gpu_uuids") or []) if u]
                probe_uuid_by_idx = {
                    int(g["index"]): str(g.get("uuid") or "").strip().lower()
                    for g in (probe.get("gpus") or [])
                    if isinstance(g.get("index"), int) and str(g.get("uuid") or "").strip()
                }
                sel_uuids = [probe_uuid_by_idx[i] for i in selected[:world] if i in probe_uuid_by_idx]
                uuid_mismatch = (
                    bool(graph_uuids)
                    and len(sel_uuids) == len(selected[:world])
                    and len(sel_uuids) > 0
                    and set(graph_uuids) != set(sel_uuids)
                )
                if uuid_mismatch:
                    notes.append(
                        f"Tuned NCCL graph ({graph_file}) GPU UUIDs do not match selected GPUs "
                        f"({','.join(str(i) for i in selected[:world])}); skipping (re-run `frieza tune-nccl`)."
                    )
                elif g_info["world_size"] == world and (not active_sel or graph_devs == active_sel):
                    env["NCCL_GRAPH_FILE"] = str(graph_file)
                    if "NCCL_ALGO" not in unset:
                        unset.append("NCCL_ALGO")
                    notes.append(
                        f"Tuned NCCL Tree-AR graph active ({graph_file}; Ring kept legal for int8 AllGather/Broadcast; keep NCCL_ALGO unset)."
                    )
                    if g_info.get("legacy_no_uuid"):
                        notes.append(
                            f"Legacy NCCL graph ({graph_file}) lacks GPU UUID metadata; re-run `frieza tune-nccl` to bind by GPU UUID."
                        )
                else:
                    g_csv = ",".join(str(d) for d in g_info["devs"])
                    s_csv = ",".join(str(i) for i in selected[:world])
                    notes.append(
                        f"Tuned NCCL graph ({graph_file}) is for TP={g_info['world_size']} (GPUs {g_csv}); "
                        f"skipping for TP={world}" + (f" (GPUs {s_csv})" if s_csv else "") + "."
                    )
        if engine == "vllm":
            if world == 2 and nvl_pairs >= 1:
                env["VLLM_TP2_NVLINK"] = "1"
            elif world == 4 and nvl_pairs >= 2:
                env["VLLM_TP4_HIERAR"] = "1"
                notes.append("Pass --disable-custom-all-reduce to vLLM when disabling stock CustomAR (upstream vLLM has no VLLM_FORCE_CUSTOM_ALL_REDUCE env var).")
            elif world in (6, 8) and nvl_pairs >= (world // 2) and has_full_p2p:
                env[f"VLLM_TP{world}_HIERAR"] = "1"
                notes.append("Pass --disable-custom-all-reduce to vLLM when disabling stock CustomAR (upstream vLLM has no VLLM_FORCE_CUSTOM_ALL_REDUCE env var).")
            elif not has_full_p2p:
                env["VLLM_PCIE_COMM"] = "1"
            else:
                notes.append("Full P2P active without matching NVLink pairs: leaving VLLM_PCIE_COMM unset so native CustomAR/NCCL P2P stays active.")
            notes.append("Note: VLLM_TP*/VLLM_PCIE_COMM flags take effect only after running `frieza comm install --engine vllm`.")
            h_info = (probe.get("host_audit") or {}).get("humming") or {}
            if h_info.get("needs_upgrade"):
                notes.append(
                    f"Upgrade humming-kernels {h_info.get('version')} -> >= {h_info.get('min_recommended', '0.1.21.post1')} "
                    "to remove per-launch overhead (+1-4% SM86 decode, -35% prefill TTFT)."
                )
        elif engine == "sglang":
            if world == 2 and nvl_pairs >= 1:
                notes.append("For 2x NVLink SGLang, leave SGLANG_TP2_NVLINK unset (stock CustomAR is faster); set SGLANG_TP2_NVLINK=1 only as an opt-in experiment.")
            elif world == 4 and nvl_pairs >= 2:
                env["SGLANG_TP4_HIERAR"] = "1"
            elif world in (6, 8) and nvl_pairs >= (world // 2) and has_full_p2p:
                env[f"SGLANG_TP{world}_HIERAR"] = "1"
            elif not has_full_p2p:
                env["SGLANG_PCIE_COMM"] = "1"
            else:
                notes.append("Full P2P active without matching NVLink pairs: leaving SGLANG_PCIE_COMM unset so native CustomAR/NCCL P2P stays active.")
            notes.append("Note: SGLANG_TP*/SGLANG_PCIE_COMM flags take effect only after running `frieza comm install --engine sglang`.")
        elif engine == "llama.cpp":
            notes.append("For NVLink4/BAR1-P2P rigs, try --split-mode layer or row and benchmark against host.")
        elif engine == "exllamav3":
            notes.append("Set CUDA_DEVICE_ORDER=PCI_BUS_ID to align physical NVLink pairs.")
    if engine in ("vllm", "sglang") and not has_full_p2p and world >= 2:
        notes.append("Do not set CUDA_DEVICE_MAX_CONNECTIONS=1 when using Copy-Engine DMA overlap.")
    if (probe.get("p0_profile") or {}).get("active"):
        notes.append("P0 active: keep RTX 3090 memory offsets <= +1700 MHz (500 MHz below legacy P2).")
    return {"engine": engine, "tp": world, "env": env, "unset": unset, "notes": notes}


def build_docker_args(
    probe: dict[str, Any],
    tp: int | None = None,
    gpus: tuple[int, ...] = (),
    engine: str = "vllm",
    nccl_graph_path: Path | None = None,
) -> dict[str, Any]:
    """Generate zero-sudo recommended docker run flags for Frieza-tuned RTX 3090 containers."""
    env_info = build_env_profile(engine, probe, tp=tp, gpus=gpus, nccl_graph_path=nccl_graph_path)
    args: list[str] = [
        "--ipc=host",
        "--ulimit memlock=-1:-1",
        "-e CUDA_DEVICE_ORDER=PCI_BUS_ID",
    ]
    if "NCCL_P2P_LEVEL" in env_info["env"]:
        args.append(f"-e NCCL_P2P_LEVEL={env_info['env']['NCCL_P2P_LEVEL']}")
    if "NCCL_IB_DISABLE" in env_info["env"]:
        args.append("-e NCCL_IB_DISABLE=1")
    if "NCCL_GRAPH_FILE" in env_info["env"]:
        host_graph = env_info["env"]["NCCL_GRAPH_FILE"]
        args.append(f"-v {host_graph}:{CONTAINER_NCCL_GRAPH_PATH}:ro")
        args.append(f"-e NCCL_GRAPH_FILE={CONTAINER_NCCL_GRAPH_PATH}")
    for k, v in env_info["env"].items():
        if k.startswith(("VLLM_", "SGLANG_")):
            args.append(f"-e {k}={v}")
    if Path("/etc/nvidia/nvidia-application-profiles-rc").exists() or (probe.get("p0_profile") or {}).get("system_active"):
        args.append("-v /etc/nvidia/nvidia-application-profiles-rc:/etc/nvidia/nvidia-application-profiles-rc:ro")
    dev_csv = env_info["env"].get("CUDA_VISIBLE_DEVICES", "0")
    notes: list[str] = []
    if "NCCL_GRAPH_FILE" in env_info["env"]:
        notes.append(
            f"Mounted tuned NCCL graph read-only at {CONTAINER_NCCL_GRAPH_PATH} (keep NCCL_ALGO unset; "
            "if --gpus remaps container GPU indices, re-run `frieza tune-nccl` inside the container)."
        )
    if env_info["tp"] >= 2:
        if engine == "sglang":
            notes.append("SGLang TP >= 2: omit PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True so PyTorch-allocator IPC stays intact.")
        elif engine == "vllm":
            notes.append("vLLM long-context may keep expandable_segments:True when using Frieza's raw cudaMalloc communicators.")
        notes.append(f"Restrict GPU exposure with --gpus '\"device={dev_csv}\"' matching PCI_BUS_ID order (NVLink pairs adjacent).")
    else:
        notes.append(f"Restrict GPU exposure with --gpus '\"device={dev_csv}\"'.")
    if engine == "vllm":
        h_info = (probe.get("host_audit") or {}).get("humming") or {}
        if h_info.get("needs_upgrade"):
            notes.append(
                f"Optional for W4A16 Humming users: bind-mount humming-kernels >= {h_info.get('min_recommended', '0.1.21.post1')} read-only (:ro)."
            )
    return {"tp": env_info["tp"], "engine": engine, "flags": args, "notes": notes}


def _render_vbios(ui: UI, info: dict[str, Any]) -> str:
    rows = []
    for c in info["cards"]:
        b_s = _fmt_bar1(c["bar1_mib"])
        rz = str(c.get("resource1_resize") or "").strip()
        if not rz:
            rz_s = "n/a"
        elif rz in ("0x0", "0", "0000"):
            rz_s = "none"
        else:
            rz_s = f"yes ({rz})"
        flag = ui.pill(f"{ui.g.check} REBAR", "green") if not c["needs_rebar_vbios"] else ui.pill("CHECK", "amber")
        rows.append([str(c["index"]), c["pci_bus_id"], c["subsystem_id"] or "n/a", c["vbios"], b_s, rz_s, flag])
    lines = ui.table(["GPU", "BUS", "SUBSYSTEM ID", "VBIOS", "BAR1", "REBAR CAP", "STATUS"], rows, aligns=["r", "l", "l", "l", "r", "l", "c"])
    lines.append("")
    lines.extend(ui.c("muted", s) for s in info["steps"])
    return ui.card("VBIOS & BIOS CHECKLIST (READ-ONLY)", lines)


def build_parser() -> argparse.ArgumentParser:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--json", action="store_true", default=argparse.SUPPRESS, help="Emit JSON output.")
    common.add_argument("--no-color", action="store_true", default=argparse.SUPPRESS, help="Disable ANSI colors.")
    common.add_argument("--ascii", action="store_true", default=argparse.SUPPRESS, help="Use ASCII-only box drawing and icons.")
    common.add_argument("--dry-run", action="store_true", default=argparse.SUPPRESS, help="Preview changes without modifying the system.")
    common.add_argument("--sudo-mode", choices=["none", "prompt", "scoped"], default=argparse.SUPPRESS, help="Sudo policy: prompt (ask) or none (print-only). Legacy 'scoped' maps to 'prompt'.")
    common.add_argument("--gddr6x-bin", default=argparse.SUPPRESS, help="Optional root-only GA102 BAR0 helper path (rarely needed; rootless NvAPI is default).")

    ap = argparse.ArgumentParser(prog="frieza", description="Frieza: Linux RTX 3090 LLM Optimization Suite")
    ap.add_argument("-V", "--version", action="version", version=f"frieza {__version__}")
    ap.add_argument("--check-update", action="store_true", help="Explicitly query GitHub Releases for a newer version and exit.")
    ap.add_argument("--json", action="store_true", help="Emit JSON output.")
    ap.add_argument("--no-color", action="store_true", help="Disable ANSI colors.")
    ap.add_argument("--ascii", action="store_true", help="Use ASCII-only box drawing and icons.")
    ap.add_argument("--dry-run", action="store_true", help="Preview changes without modifying the system.")
    ap.add_argument("--sudo-mode", choices=["none", "prompt", "scoped"], default="prompt", help="Interactive wizard sudo policy: prompt (ask) or none (print-only).")
    ap.add_argument("--gddr6x-bin", default="", help="Optional root-only GA102 BAR0 helper path (rarely needed; rootless NvAPI is default).")

    sub = ap.add_subparsers(dest="cmd")

    sub.add_parser("doctor", parents=[common], help="Read-only system, GPU, topology, and eligibility scan.")
    p_guard = sub.add_parser("guard", parents=[common], help="Read-only next-boot kernel, P2P module, and DKMS safety audit.")
    p_guard.add_argument("--kernel", default="", help="Optional installed kernel version to audit instead of auto-detecting next boot.")
    sub.add_parser("wizard", parents=[common], help="Launch the interactive guided optimization wizard.")
    sub.add_parser("plan", parents=[common], help="Show prioritized optimization plan by privilege tier.")
    p_sudo = sub.add_parser("sudo-policy", parents=[common], help="Explain prompt / none sudo modes (interactive wizard).")
    p_sudo.add_argument("--print-scoped", action="store_true", help="(Deprecated) Print security notice explaining removal of NOPASSWD sudoers generation.")
    sub.add_parser("vbios-guide", parents=[common], help="Read-only Subsystem ID, VBIOS, and BAR1 checklist.")

    p_apply = sub.add_parser("apply", parents=[common], help="Apply or preview an optimization (defaults to dry-run preview unless --yes).")
    p_apply.add_argument(
        "target",
        choices=[
            "p0-unlock",
            "rebar-modprobe",
            "cpu-governor",
            "kernel-flags",
            "tensor-unlock",
            "p2p-driver",
            "persistence-mode",
            "shm-hugepages",
            "pcie-acs",
            "pcie-relaxed-ordering",
        ],
    )
    p_apply.add_argument("--system", action="store_true", help="Apply P0 profile system-wide (/etc/nvidia) instead of ~/.nv.")
    p_apply.add_argument("--persist", action="store_true", help="Install systemd unit where supported.")
    p_apply.add_argument("--revert", action="store_true", help="Revert the selected optimization.")
    p_apply.add_argument("--yes", action="store_true", help="Actually write changes instead of dry-run preview.")
    p_apply.add_argument("--pci-realloc", action="store_true", help="Force pci=realloc=on for kernel-flags.")

    p_prof = sub.add_parser("profile", parents=[common], help="Inspect or apply SM86 V/F + power profiles.")
    p_prof.add_argument("action", choices=["status", "list", "stock", "eco", "balanced", "max", "sprint", "remove-systemd"])
    p_prof.add_argument("--gpus", default="", help="Comma-separated GPU indices (auto-detects RTX 3090s).")
    p_prof.add_argument("--main-gpus", default="", help="Primary GPU indices (used when splitting into two power tiers).")
    p_prof.add_argument("--worker-gpus", default="", help="Optional secondary lower-power GPU indices.")
    p_prof.add_argument("--mem", type=int, default=None, help="Override GDDR6X memory offset (MHz) for all target GPUs (default: safe unbinned +1000 P0 / +1500 P2).")
    p_prof.add_argument("--main-mem", type=int, default=None, help="Override primary GPU GDDR6X memory offset (MHz).")
    p_prof.add_argument("--worker-mem", type=int, default=None, help="Override secondary GPU GDDR6X memory offset (MHz).")
    p_prof.add_argument("--pl", type=int, default=None, help="Override primary GPU power limit (W), validated against hardware constraints.")
    p_prof.add_argument("--keep-pl", action="store_true", help="Keep each GPU's current power limit unchanged (good for wall-power-capped rigs).")
    p_prof.add_argument("--factory-pl", action="store_true", help="Reset power limit to each card's NVML factory default.")
    p_prof.add_argument("--from-binning", action="store_true", help="Load per-GPU GPC/MEM offsets from binning.json.")
    p_prof.add_argument("--binning-path", default="", help="Explicit path to binning.json (used automatically by systemd units).")
    p_prof.add_argument("--cap", "--main-cap", dest="main_cap", type=int, default=None, help="Override primary GPU clock cap (MHz).")
    p_prof.add_argument("--worker-cap", type=int, default=None, help="Override secondary GPU clock cap (MHz).")
    p_prof.add_argument("--allow-low-power", action="store_true", help="Allow power limits below the 260 W efficiency floor.")
    p_prof.add_argument("--allow-non-3090", action="store_true", help="Allow applying profiles to non-RTX-3090 GPUs.")
    p_prof.add_argument("--force-mem", action="store_true", help="Allow P0 memory offsets above +1700 MHz.")
    p_prof.add_argument("--force-unlocked-vf", action="store_true", help="Allow GPC V/F offset with unlocked core clock.")
    p_prof.add_argument("--install-systemd", action="store_true", help="Install a boot-persistent systemd unit (requires 30-min soak receipt).")
    p_prof.add_argument("--remove-systemd", action="store_true", help="Disable and remove the systemd boot unit.")
    p_prof.add_argument("--force-without-soak", action="store_true", help="Skip the 30-min soak receipt gate for --install-systemd.")

    p_bench = sub.add_parser("bench", parents=[common], help="Measure BF16/FP16 TFLOPS, GDDR6X bandwidth, and P2P access (requires PyTorch).")
    p_bench.add_argument("--gpus", default="", help="Comma-separated GPU indices to benchmark (blank = auto).")

    p_tune = sub.add_parser("tune", parents=[common], help="Per-GPU V/F and GDDR6X binning sweep (requires root + PyTorch).")
    p_tune.add_argument("--gpus", default="", help="Comma-separated GPU indices to sweep (blank = detected RTX 3090s).")
    p_tune.add_argument("--duration-per-step", type=float, default=8.0, help="Stress duration in seconds per offset step (default 8).")
    p_tune.add_argument("--allow-non-3090", action="store_true", help="Allow sweeping non-RTX-3090 GPUs.")
    p_tune.add_argument("--allow-busy", action="store_true", help="Allow sweeping GPUs with active compute processes (not recommended).")

    p_nccl = sub.add_parser(
        "tune-nccl",
        parents=[common],
        help="Non-root Ring-vs-Tree AllReduce tuner generating a safe NCCL_GRAPH_FILE (requires PyTorch).",
    )
    p_nccl.add_argument("--gpus", default="", help="Comma-separated GPU indices supporting TP=2, 4, 6, or 8 (blank = auto).")
    p_nccl.add_argument("--out", default="", help="Output path for tuned NCCL graph XML (default: ~/.config/frieza/nccl_graph.xml).")
    p_nccl.add_argument("--sizes", default="", help="Comma-separated payload sizes in MB (default: 4,8,12,16,24,33).")
    p_nccl.add_argument(
        "--min-gain-pct",
        type=float,
        default=DEFAULT_MIN_GAIN_PCT,
        help=f"Minimum %% speedup at gate size to enable NCCL_GRAPH_FILE (default: {DEFAULT_MIN_GAIN_PCT}).",
    )
    p_nccl.add_argument("--dtype", choices=["bf16", "fp16"], default="bf16", help="Timed sweep dtype (parity checks both bf16 and fp16).")
    p_nccl.add_argument("--iters", type=int, default=25, help="Timed AllReduce iterations per size (default: 25).")
    p_nccl.add_argument("--warmup", type=int, default=8, help="Warmup AllReduce iterations per size (default: 8).")
    p_nccl.add_argument("--revert", action="store_true", help="Remove tuned NCCL graph file and return to stock NCCL.")
    p_nccl.add_argument("--allow-busy", action="store_true", help="Allow probing GPUs with active compute processes.")

    p_soak = sub.add_parser("soak", parents=[common], help="Thermal equilibrium soak certifier (endpoints or --standalone).")
    p_soak.add_argument("--endpoint", action="append", default=[], help="Live OpenAI API target: name=http://host:port=model_id[:workers[:prefill_words]].")
    p_soak.add_argument("--standalone", action="store_true", help="Generate synthetic PyTorch GPU load without an inference server.")
    p_soak.add_argument("--gpus", default="", help="Comma-separated GPU indices to monitor/stress.")
    p_soak.add_argument("--duration", type=int, default=1800, help="Duration in seconds (1800 = 30-min receipt for boot persistence).")
    p_soak.add_argument("--abort-core-c", type=float, default=80.0, help="Abort after 3s at or above this core temp (C).")
    p_soak.add_argument("--abort-junc-c", type=float, default=98.0, help="Abort after 3s at or above this VRAM junction temp (C).")
    p_soak.add_argument("--out-dir", default="./soak_logs", help="Directory for soak CSV and JSON summary.")
    p_soak.add_argument("--api-key-env", default="", help="Env var holding Bearer API key for endpoint soak.")
    p_soak.add_argument("--fan-guard", action="store_true", help="Apply progressive NVML fan curve during soak and restore defaults on exit (requires sudo).")
    p_soak.add_argument("--allow-unverified-xids", action="store_true", help="Allow running without journalctl/dmesg Xid access (will not certify 0-Xid pass).")

    p_env = sub.add_parser("env", parents=[common], help="Print zero-sudo recommended engine environment variables.")
    p_env.add_argument("--engine", choices=["vllm", "sglang", "llama.cpp", "exllamav3"], default="vllm", help="Target inference engine.")
    p_env.add_argument("--tp", type=int, default=None, help="Tensor-parallel world size (blank = largest valid size for detected GPUs).")
    p_env.add_argument("--gpus", default="", help="Comma-separated GPU indices.")

    p_dk = sub.add_parser("docker-args", parents=[common], help="Print zero-sudo recommended docker run flags for tuned GPUs.")
    p_dk.add_argument("--engine", choices=["vllm", "sglang", "llama.cpp", "exllamav3"], default="vllm", help="Target inference engine.")
    p_dk.add_argument("--tp", type=int, default=None, help="Tensor-parallel world size.")
    p_dk.add_argument("--gpus", default="", help="Comma-separated GPU indices.")

    p_comm = sub.add_parser("comm", parents=[common], help="Install, revert, or inspect vLLM / SGLang multi-GPU communicators.")
    p_comm.add_argument("action", choices=["info", "install", "revert"])
    p_comm.add_argument("--engine", choices=["vllm", "sglang"], default="vllm", help="Target inference engine.")
    p_comm.add_argument("--target-dir", default="", help="Path to installed vllm or sglang package directory.")

    p_snap = sub.add_parser("snapshot", parents=[common], help="Capture a privacy-sanitized before/after snapshot.")
    p_snap.add_argument("--label", default="after", help="Snapshot label (e.g. before or after).")
    p_snap.add_argument("--out", default="", help="Output JSON file path.")
    p_snap.add_argument("--bench-json", default="", help="Attach JSON output from `frieza bench --json`.")
    p_snap.add_argument("--soak-json", default="", help="Attach summary JSON from `frieza soak`.")
    p_snap.add_argument("--tok-s", type=float, default=None, help="Optional measured LLM decode tok/s.")
    p_snap.add_argument("--tok-s-label", default="", help="Label for --tok-s (e.g. model name).")

    p_share = sub.add_parser("share", parents=[common], help="Generate a shareable 16:9 SVG/PNG/TXT/JSON before/after bundle.")
    p_share.add_argument("--before", default="", help="Path to before snapshot JSON (blank = stock 3090 reference).")
    p_share.add_argument("--after", default="", help="Path to after snapshot JSON (blank = live capture).")
    p_share.add_argument("--no-latest-bench", action="store_true", help="Do not attach cached latest_bench.json when --after is omitted.")
    p_share.add_argument("--title", default="RTX 3090 Optimization Results", help="Card headline.")
    p_share.add_argument("--out", default="./frieza-results", help="Output base path (writes .svg, .png, .txt, _diff.json).")

    return ap


def _scoped_removed_notice() -> str:
    return (
        "Automatic NOPASSWD sudoers generation was removed for security: a Python CLI accepting "
        "file-path flags (--gddr6x-bin, --target-dir) under NOPASSWD is equivalent to unrestricted root.\n"
        "Use --sudo-mode prompt (default, asks before running sudo) or --sudo-mode none (print commands only)."
    )


def _emit_error(ui: UI, msg: str, as_json: bool, code: int = 2) -> int:
    if as_json:
        print(json.dumps({"error": msg}, indent=2))
    else:
        print(ui.card("ERROR", [ui.c("red", msg)], accent="red"), file=sys.stderr)
    return code


def main(argv: list[str] | None = None) -> int:
    ap = build_parser()
    args = ap.parse_args(argv)
    ui = UI(color=False if (args.no_color or args.json) else None, ascii_only=args.ascii)
    try:
        return _dispatch(args, ap, ui)
    except (ValueError, PermissionError) as ex:
        return _emit_error(ui, str(ex), args.json, code=2)
    except (RuntimeError, FileNotFoundError, subprocess.SubprocessError, OSError) as ex:
        return _emit_error(ui, str(ex), args.json, code=1)


def _dispatch(args: argparse.Namespace, ap: argparse.ArgumentParser, ui: UI) -> int:
    if getattr(args, "check_update", False):
        return _check_update(as_json=args.json)
    gddr6x_bin = getattr(args, "gddr6x_bin", "")

    if args.cmd is None:
        if sys.stdin.isatty() and not args.json:
            from frieza.wizard import run_interactive_menu

            return run_interactive_menu(
                ui,
                sudo_mode=args.sudo_mode,
                gddr6x_bin=gddr6x_bin,
                no_color=args.no_color,
                ascii_only=args.ascii,
            )
        data = run_probe(gddr6x_bin=gddr6x_bin)
        print(json.dumps(data, indent=2) if args.json else _render_doctor(ui, data))
        return 0

    if args.cmd == "wizard":
        from frieza.wizard import build_wizard_items, run_guided_wizard

        if args.json:
            probe = run_probe(gddr6x_bin=gddr6x_bin)
            actionable, active = build_wizard_items(probe)
            print(json.dumps({"actionable": [asdict(i) for i in actionable], "active": active}, indent=2))
            return 0
        return run_guided_wizard(
            ui,
            sudo_mode=args.sudo_mode,
            gddr6x_bin=gddr6x_bin,
            no_color=args.no_color,
            ascii_only=args.ascii,
        )

    if args.cmd == "doctor":
        data = run_probe(gddr6x_bin=gddr6x_bin)
        print(json.dumps(data, indent=2) if args.json else _render_doctor(ui, data))
        return 0

    if args.cmd == "guard":
        res = run_guard(target_kernel=args.kernel)
        print(json.dumps(res, indent=2) if args.json else _render_guard_result(ui, res))
        return 1 if res.get("status") == "DANGER_NEXT_BOOT_REGRESSION" else 0

    if args.cmd == "plan":
        data = run_probe(gddr6x_bin=gddr6x_bin)
        print(json.dumps(data["optimizations"], indent=2) if args.json else _render_plan(ui, data))
        return 0

    if args.cmd == "sudo-policy":
        if args.print_scoped:
            msg = _scoped_removed_notice()
            print(json.dumps({"removed": True, "message": msg}) if args.json else msg)
        else:
            print(json.dumps({"modes": ["none", "prompt"]}) if args.json else _render_sudo_policy(ui))
        return 0

    if args.cmd == "vbios-guide":
        info = build_vbios_guide(run_probe(gddr6x_bin=gddr6x_bin))
        print(json.dumps(info, indent=2) if args.json else _render_vbios(ui, info))
        return 0

    if args.cmd == "apply":
        dry = args.dry_run or (not args.yes)
        if args.target in ("tensor-unlock", "p2p-driver"):
            if args.revert:
                return _emit_error(
                    ui,
                    f"`--revert` is not automated for {args.target}; remove the upstream DKMS/module override manually.",
                    args.json,
                    code=2,
                )
            res = plan_tensor_unlock(run_probe(gddr6x_bin=gddr6x_bin)) if args.target == "tensor-unlock" else plan_p2p_driver(run_probe(gddr6x_bin=gddr6x_bin))
            if args.json:
                print(json.dumps(res, indent=2))
            else:
                print(_render_upstream_guide(ui, args.target, res))
            return 0
        needs_root = args.target in (
            "rebar-modprobe",
            "cpu-governor",
            "kernel-flags",
            "persistence-mode",
            "shm-hugepages",
            "pcie-acs",
            "pcie-relaxed-ordering",
        ) or (args.target == "p0-unlock" and args.system)
        if needs_root and not dry and args.sudo_mode == "none":
            return _emit_error(
                ui,
                f"Refused under --sudo-mode none: `apply {args.target}` requires root privileges (use --dry-run to preview).",
                args.json,
                code=2,
            )
        if args.target == "p0-unlock":
            res = apply_p0_unlock(system=args.system, dry_run=dry, revert=args.revert)
        elif args.target == "rebar-modprobe":
            res = apply_rebar_modprobe(dry_run=dry, revert=args.revert)
        elif args.target == "cpu-governor":
            res = apply_cpu_governor(dry_run=dry, persist=args.persist, revert=args.revert)
        elif args.target == "persistence-mode":
            res = apply_persistence_mode(dry_run=dry, persist=args.persist, revert=args.revert)
        elif args.target == "shm-hugepages":
            res = apply_host_shm_memlock(dry_run=dry, persist=args.persist, revert=args.revert)
        elif args.target == "pcie-acs":
            res = apply_pcie_acs_disable(dry_run=dry, revert=args.revert)
        elif args.target == "pcie-relaxed-ordering":
            res = apply_pcie_relaxed_ordering(dry_run=dry, revert=args.revert)
        else:
            res = plan_or_apply_kernel_flags(
                dry_run=dry,
                include_pci_realloc=True if args.pci_realloc else None,
                revert=args.revert,
            )
        if args.json:
            print(json.dumps(res, indent=2))
        else:
            print(_render_apply_result(ui, args.target, res, dry, needs_root=needs_root))
        return 0

    if args.cmd == "profile":
        p0 = detect_p0_active()
        profs = build_profiles(p0)
        if args.action == "list":
            if args.json:
                print(json.dumps({k: v.description for k, v in profs.items()}, indent=2))
            else:
                lines = [f"{ui.bold(k)}{' ' * max(2, 10 - len(k))}{v.description}" for k, v in profs.items()]
                print(ui.card("AVAILABLE PROFILES", lines, subtitle="P0 mode" if p0 else "P2 legacy"))
            return 0

        if args.action == "remove-systemd" or args.remove_systemd:
            if not args.dry_run and args.sudo_mode == "none":
                return _emit_error(ui, "Refused under --sudo-mode none: removing systemd unit requires root.", args.json, code=2)
            res = remove_systemd_unit(dry_run=args.dry_run)
            print(json.dumps(res, indent=2) if args.json else ui.card("SYSTEMD UNIT", [f"{res['status']}: {res['target']}"], accent="cyan"))
            return 0

        worker_gpus = parse_gpu_list(args.worker_gpus)
        if args.main_gpus:
            main_gpus = parse_gpu_list(args.main_gpus)
        elif args.gpus:
            main_gpus = parse_gpu_list(args.gpus)
        else:
            auto = auto_detect_3090_indices()
            main_gpus = tuple(g for g in auto if g not in set(worker_gpus))
        if not main_gpus:
            return _emit_error(ui, "No RTX 3090 GPUs detected. Pass --gpus explicitly.", args.json, code=1)
        overlap = sorted(set(main_gpus) & set(worker_gpus))
        if overlap:
            return _emit_error(ui, f"--main-gpus and --worker-gpus must be disjoint; overlap on GPU(s) {overlap}.", args.json, code=2)

        st = collect_profile_status(main_gpus, worker_gpus, gddr6x_bin=gddr6x_bin)
        if args.action == "status":
            print(json.dumps(st, indent=2) if args.json else _render_profile_status(ui, st))
            return 0

        if not args.dry_run and args.sudo_mode == "none":
            return _emit_error(
                ui,
                f"Refused under --sudo-mode none: `profile {args.action}` modifies GPU clocks/power (use --dry-run to preview).",
                args.json,
                code=2,
            )

        prof = profs[args.action]
        m_spec, w_spec = resolve_specs(
            prof,
            mem=args.mem,
            main_mem=args.main_mem,
            worker_mem=args.worker_mem,
            main_cap=args.main_cap,
            worker_cap=args.worker_cap,
        )
        if args.pl is not None:
            if not prof.is_oc:
                return _emit_error(ui, "--pl override cannot be combined with 'stock'.", args.json, code=2)
            m_spec = replace(m_spec, pl_w=args.pl)
        per_gpu_main: dict[int, Any] | None = None
        per_gpu_worker: dict[int, Any] | None = None
        bin_path_used = ""
        bin_warns: list[str] = []
        if args.from_binning:
            bp = Path(args.binning_path).expanduser() if args.binning_path else (resolve_user_home() / ".config/frieza/binning.json")
            bin_path_used = str(bp)
            bin_map, bin_warns = load_binning_specs_checked(bp, live_gpus=st["gpus"])
            if prof.is_oc:
                per_gpu_main = {
                    g: replace(m_spec, gpc_mhz=bin_map[g][0], mem_mhz=bin_map[g][1])
                    for g in main_gpus
                    if g in bin_map
                }
                if w_spec and worker_gpus:
                    per_gpu_worker = {
                        g: replace(w_spec, gpc_mhz=bin_map[g][0], mem_mhz=bin_map[g][1])
                        for g in worker_gpus
                        if g in bin_map
                    }
        is_single = len(main_gpus) == 1 and not worker_gpus
        warns = list(bin_warns) + validate_spec(
            "main", m_spec, prof.name == "sprint", p0,
            args.allow_low_power, args.force_mem, args.force_unlocked_vf, single_gpu=is_single,
        )
        if per_gpu_main:
            for g, gs in per_gpu_main.items():
                warns += validate_spec(
                    f"main(G{g})", gs, prof.name == "sprint", p0,
                    args.allow_low_power, args.force_mem, args.force_unlocked_vf, single_gpu=is_single,
                )
        if w_spec and worker_gpus:
            warns += validate_spec(
                "worker", w_spec, False, p0,
                args.allow_low_power, args.force_mem, args.force_unlocked_vf,
            )
            if per_gpu_worker:
                for g, gs in per_gpu_worker.items():
                    warns += validate_spec(
                        f"worker(G{g})", gs, False, p0,
                        args.allow_low_power, args.force_mem, args.force_unlocked_vf,
                    )
        ok, msg = check_preapply_safety(st["gpus"], main_gpus, worker_gpus, prof, allow_non_3090=args.allow_non_3090)
        if not ok:
            return _emit_error(ui, msg, args.json, code=2)

        all_g = tuple(sorted(set(main_gpus + worker_gpus)))
        expected_offsets: dict[int, tuple[int, int]] = {}
        expected_pls: dict[int, int] = {}
        expected_caps: dict[int, int] = {}
        if prof.is_oc:
            for g in main_gpus:
                gs = (per_gpu_main or {}).get(g, m_spec)
                expected_offsets[g] = (gs.gpc_mhz, gs.mem_mhz)
                if not args.keep_pl and not args.factory_pl:
                    expected_pls[g] = gs.pl_w
                expected_caps[g] = gs.cap_mhz
            if w_spec and worker_gpus:
                for g in worker_gpus:
                    gs = (per_gpu_worker or {}).get(g, w_spec)
                    expected_offsets[g] = (gs.gpc_mhz, gs.mem_mhz)
                    if not args.keep_pl and not args.factory_pl:
                        expected_pls[g] = gs.pl_w
                    expected_caps[g] = gs.cap_mhz
        systemd_res: dict[str, Any] | None = None
        eff_factory_pl = bool(args.factory_pl or (not prof.is_oc and not args.keep_pl and args.pl is None))
        live_uuid_map = {
            int(r["index"]): str(r.get("uuid") or "").strip()
            for r in (st.get("gpus") or [])
            if isinstance(r.get("index"), int) and str(r.get("uuid") or "").strip()
        }
        if args.install_systemd:
            s_ok, s_msg = has_valid_soak_receipt(
                target_gpus=all_g,
                p0_active=p0,
                expected_offsets=expected_offsets or None,
                expected_pls=expected_pls or None,
                expected_caps=expected_caps or None,
                target_uuids=live_uuid_map or None,
            )
            if not s_ok and not args.force_without_soak:
                return _emit_error(ui, s_msg, args.json, code=2)
            bin_path = str(validate_systemd_binary(sys.argv[0]))
            main_uuids = tuple(live_uuid_map[g] for g in main_gpus if g in live_uuid_map)
            worker_uuids = tuple(live_uuid_map[g] for g in worker_gpus if g in live_uuid_map)
            unit = generate_systemd_unit(
                bin_path,
                prof.name,
                main_gpus,
                worker_gpus,
                main_mem=m_spec.mem_mhz if prof.is_oc else None,
                worker_mem=w_spec.mem_mhz if (prof.is_oc and w_spec and worker_gpus) else None,
                main_cap=m_spec.cap_mhz if prof.is_oc else None,
                worker_cap=w_spec.cap_mhz if (prof.is_oc and w_spec and worker_gpus) else None,
                main_pl=args.pl if prof.is_oc else None,
                from_binning=args.from_binning,
                binning_path=bin_path_used,
                keep_pl=args.keep_pl,
                factory_pl=eff_factory_pl,
                force_mem=args.force_mem,
                allow_low_power=args.allow_low_power,
                force_unlocked_vf=args.force_unlocked_vf,
                allow_non_3090=args.allow_non_3090,
                main_uuids=main_uuids if len(main_uuids) == len(main_gpus) else (),
                worker_uuids=worker_uuids if len(worker_uuids) == len(worker_gpus) else (),
            )
            systemd_res = install_systemd_unit(unit, dry_run=args.dry_run)
            if args.dry_run:
                print(json.dumps(systemd_res, indent=2) if args.json else ui.card("SYSTEMD UNIT PREVIEW", unit.splitlines(), accent="cyan"))
                return 0

        main_default_mem = prof.is_oc and not args.from_binning and args.mem is None and args.main_mem is None
        worker_default_mem = (
            prof.is_oc and bool(worker_gpus) and not args.from_binning and args.mem is None and args.worker_mem is None
        )
        default_mem_note = ""
        if main_default_mem or worker_default_mem:
            safe_off = m_spec.mem_mhz if main_default_mem else (w_spec.mem_mhz if w_spec else m_spec.mem_mhz)
            max_off = MAX_MEM_OFFSET_P0 if p0 else MAX_MEM_OFFSET_P2
            default_mem_note = (
                f"Using safe unbinned memory offset +{safe_off} MHz "
                f"(run `frieza tune` + `--from-binning` or pass `--mem <offset>` up to +{max_off} MHz to step higher)."
            )
        if args.dry_run:
            notes = apply_group(
                None, main_gpus, m_spec, dry_run=True, per_gpu_specs=per_gpu_main,
                p0_active=p0, keep_pl=args.keep_pl, factory_pl=eff_factory_pl,
            )
            if w_spec and worker_gpus:
                notes += apply_group(
                    None, worker_gpus, w_spec, dry_run=True, per_gpu_specs=per_gpu_worker,
                    p0_active=p0, keep_pl=args.keep_pl, factory_pl=eff_factory_pl,
                )
            if default_mem_note:
                notes.append(default_mem_note)
            print(
                json.dumps({"dry_run": True, "profile": prof.name, "notes": notes, "warnings": warns}, indent=2)
                if args.json
                else ui.card(f"PROFILE DRY-RUN: {prof.name.upper()}", notes + warns, accent="cyan")
            )
            return 0
        with NVMLClient(all_g) as nvml:
            notes = apply_group(
                nvml, main_gpus, m_spec, dry_run=False, also_pstate2=not prof.is_oc,
                per_gpu_specs=per_gpu_main, p0_active=p0, keep_pl=args.keep_pl, factory_pl=eff_factory_pl,
            )
            if w_spec and worker_gpus:
                notes += apply_group(
                    nvml, worker_gpus, w_spec, dry_run=False, also_pstate2=not prof.is_oc,
                    per_gpu_specs=per_gpu_worker, p0_active=p0, keep_pl=args.keep_pl, factory_pl=eff_factory_pl,
                )
        if default_mem_note:
            notes.append(default_mem_note)
        if systemd_res is not None:
            notes.append(f"Systemd unit {systemd_res.get('status')}: {systemd_res.get('target')}")
        payload_p: dict[str, Any] = {"profile": prof.name, "notes": notes, "warnings": warns}
        if systemd_res is not None:
            payload_p["systemd"] = systemd_res
        print(
            json.dumps(payload_p, indent=2)
            if args.json
            else ui.banner_unlocked(f"Profile '{prof.name}' Applied", notes + warns, badge="APPLIED")
        )
        return 0

    if args.cmd == "bench":
        gpus = parse_gpu_list(args.gpus) or auto_detect_3090_indices()
        res = run_bench(gpus)
        try:
            bp = resolve_user_home() / ".config/frieza/latest_bench.json"
            bp.parent.mkdir(parents=True, exist_ok=True)
            bp.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
            chown_to_invoking_user(bp)
        except OSError:
            pass
        new_xids = res.get("new_xids")
        xids_bad = new_xids is not None and new_xids > 0
        if args.json:
            print(json.dumps(res, indent=2))
        else:
            print(_render_bench_result(ui, res))
        return 1 if xids_bad else 0

    if args.cmd == "tune":
        gpus = parse_gpu_list(args.gpus) or auto_detect_3090_indices()
        if not args.dry_run and args.sudo_mode == "none":
            return _emit_error(ui, "Refused under --sudo-mode none: `frieza tune` requires root (use --dry-run to preview).", args.json, code=2)
        res = run_tune(
            gpus,
            detect_p0_active(),
            duration_per_step=args.duration_per_step,
            dry_run=args.dry_run,
            allow_non_3090=args.allow_non_3090,
            allow_busy=args.allow_busy,
        )
        print(json.dumps(res, indent=2) if args.json else _render_tune_result(ui, res))
        return 0

    if args.cmd == "tune-nccl":
        res = run_tune_nccl(
            gpus_raw=args.gpus,
            out_path=args.out or None,
            sizes_raw=args.sizes,
            min_gain_pct=args.min_gain_pct,
            dtype=args.dtype,
            iters=args.iters,
            warmup=args.warmup,
            dry_run=args.dry_run,
            revert=args.revert,
            allow_busy=args.allow_busy,
        )
        print(json.dumps(res, indent=2) if args.json else _render_tune_nccl_result(ui, res))
        new_xids = res.get("new_xids")
        if new_xids is not None and new_xids > 0:
            return 1
        if res.get("status") == "fallback_stock" and res.get("default_us") is None:
            return 1
        return 0

    if args.cmd == "soak":
        eps = [parse_endpoint(s) for s in args.endpoint]
        gpus = parse_gpu_list(args.gpus) or auto_detect_3090_indices()
        if args.duration <= 0:
            return _emit_error(ui, "--duration must be > 0.", args.json, code=2)
        if args.dry_run:
            preview = {
                "status": "dry-run",
                "gpus": list(gpus),
                "duration_s": args.duration,
                "standalone": args.standalone,
                "fan_guard": args.fan_guard,
                "endpoints": [e["name"] for e in eps],
                "out_dir": args.out_dir,
            }
            if args.json:
                print(json.dumps(preview, indent=2))
            else:
                plines = [
                    f"GPUs       : {list(gpus)}",
                    f"Duration   : {args.duration}s" + (" (boot-persistence eligible)" if args.duration >= 1800 else " (no boot receipt < 1800s)"),
                    f"Mode       : {'standalone PyTorch' if args.standalone else 'live OpenAI API'}",
                    f"Fan guard  : {args.fan_guard}",
                    f"Endpoints  : {', '.join(e['name'] for e in eps) or 'none'}",
                    f"Output dir : {args.out_dir}",
                ]
                print(ui.card("SOAK DRY-RUN", plines, accent="cyan"))
            return 0
        res = run_soak(
            gpu_ids=gpus,
            duration_s=args.duration,
            endpoints=eps,
            standalone=args.standalone,
            abort_core_c=args.abort_core_c,
            abort_junc_c=args.abort_junc_c,
            gddr6x_bin=gddr6x_bin,
            api_key_env=args.api_key_env,
            out_dir=args.out_dir,
            fan_guard=args.fan_guard,
            allow_unverified_xids=args.allow_unverified_xids,
        )
        if args.json:
            print(json.dumps(res, indent=2))
        else:
            print(_render_soak_result(ui, res))
        return 0 if res["passed"] else 1

    if args.cmd == "env":
        info = build_env_profile(args.engine, run_probe(gddr6x_bin=gddr6x_bin), tp=args.tp, gpus=parse_gpu_list(args.gpus))
        print(json.dumps(info, indent=2) if args.json else _render_env_profile(ui, info))
        return 0

    if args.cmd == "docker-args":
        info = build_docker_args(run_probe(gddr6x_bin=gddr6x_bin), tp=args.tp, gpus=parse_gpu_list(args.gpus), engine=args.engine)
        print(json.dumps(info, indent=2) if args.json else _render_docker_args(ui, info))
        return 0

    if args.cmd == "comm":
        if args.action == "info":
            print(json.dumps({"engines": ["vllm", "sglang"], "modes": ["tp2_nvlink", "tp4_hierar", "tp6_pair_hier", "tp8_pair_hier", "pcie_ce"]}) if args.json else _render_comm_info(ui))
            return 0
        if not args.target_dir:
            return _emit_error(ui, "--target-dir is required for install/revert.", args.json, code=1)
        fn = patch_vllm if args.engine == "vllm" else patch_sglang
        res = fn(Path(args.target_dir), revert=(args.action == "revert"), dry_run=args.dry_run)
        h_adv = ""
        if args.engine == "vllm" and args.action == "install":
            h_info = detect_humming_version(Path(args.target_dir))
            if h_info.get("needs_upgrade"):
                h_adv = (
                    f"humming-kernels {h_info.get('version')} detected (< {h_info.get('min_recommended')}); "
                    "consider upgrading to >= 0.1.21.post1 (+1-4% SM86 decode, -35% prefill TTFT)."
                )
                res["humming_advisory"] = h_adv
        if args.json:
            print(json.dumps(res, indent=2))
        elif res["status"] == "patched":
            lines = [f"Target: {res['target']}", f"Backup: {res['backup']}", "Largest gains on NVLink4 pairs; bridgeless PCIe mode also included."]
            if h_adv:
                lines.append(h_adv)
            print(ui.banner_unlocked(f"{args.engine.upper()} Communicator Installed", lines))
        elif res["status"].startswith("would_"):
            lines = [f"Target: {res['target']}", f"Backup: {res['backup']}"]
            if h_adv:
                lines.append(h_adv)
            print(ui.card(f"COMMUNICATOR DRY-RUN ({res['status']})", lines, accent="cyan"))
        else:
            print(ui.card("COMMUNICATOR REVERTED", [f"Restored {res['target']}"], accent="cyan"))
        return 0

    if args.cmd == "snapshot":
        probe = run_probe(gddr6x_bin=gddr6x_bin)
        bench = json.loads(Path(args.bench_json).read_text(encoding="utf-8")) if args.bench_json else None
        soak = json.loads(Path(args.soak_json).read_text(encoding="utf-8")) if args.soak_json else None
        snap = capture_snapshot(probe, bench_data=bench, label=args.label, soak_data=soak, tok_s=args.tok_s, tok_s_label=args.tok_s_label)
        if args.dry_run:
            print(json.dumps({"dry_run": True, "snapshot": snap}, indent=2))
            return 0
        path = save_snapshot(snap, Path(args.out) if args.out else None)
        if args.json:
            print(json.dumps({"path": str(path), "snapshot": snap}, indent=2))
        else:
            print(ui.banner_unlocked("Privacy-Sanitized Snapshot Saved", [f"File: {path}", "Contains zero hostnames, IPs, usernames, or local paths."], badge="SAVED"))
        return 0

    if args.cmd == "share":
        if args.after:
            after = load_snapshot(args.after)
        else:
            latest_bench = None
            if not args.no_latest_bench:
                bp = resolve_user_home() / ".config/frieza/latest_bench.json"
                if bp.is_file():
                    try:
                        latest_bench = json.loads(bp.read_text(encoding="utf-8"))
                    except Exception:
                        latest_bench = None
            after = capture_snapshot(run_probe(gddr6x_bin=gddr6x_bin), bench_data=latest_bench, label="after")
            if latest_bench and not args.json and latest_bench.get("timestamp_utc"):
                print(ui.c("muted", f"Attached latest_bench.json ({latest_bench['timestamp_utc']}); pass --no-latest-bench to omit."))
        before = load_snapshot(args.before) if args.before else stock_reference_baseline(after)
        diff = compute_diff(before, after)
        text_summary = format_share_text(diff)
        if args.dry_run:
            print(json.dumps({"dry_run": True, "diff": diff, "summary": text_summary}, indent=2) if args.json else ui.card("SHARE DRY-RUN", text_summary.splitlines(), accent="cyan"))
            return 0
        out_base = Path(args.out)
        if out_base.suffix.lower() in (".svg", ".png", ".txt", ".json"):
            out_base = out_base.with_suffix("")
        out_base.parent.mkdir(parents=True, exist_ok=True)
        svg_path = out_base.with_suffix(".svg")
        png_path = out_base.with_suffix(".png")
        txt_path = out_base.with_suffix(".txt")
        diff_path = out_base.with_name(f"{out_base.name}_diff.json")
        svg_path.write_text(render_svg_card(diff, title=args.title), encoding="utf-8")
        txt_path.write_text(text_summary + "\n", encoding="utf-8")
        diff_path.write_text(json.dumps(diff, indent=2) + "\n", encoding="utf-8")
        png_ok, png_msg = export_png(svg_path, png_path)
        if args.json:
            print(
                json.dumps(
                    {
                        "svg": str(svg_path),
                        "png": str(png_path) if png_ok else None,
                        "png_note": png_msg,
                        "txt": str(txt_path),
                        "diff_json": str(diff_path),
                        "summary": text_summary,
                    },
                    indent=2,
                )
            )
        else:
            lines = [
                f"SVG card  : {svg_path}",
                f"PNG card  : {png_path if png_ok else png_msg}",
                f"Text post : {txt_path}",
                f"Diff JSON : {diff_path}",
                f"GitHub    : {REPO_URL}",
                "",
                *text_summary.splitlines(),
            ]
            print(ui.banner_unlocked("Shareable Results Bundle Ready", lines, badge="SHARE"))
        return 0

    ap.print_help()
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
