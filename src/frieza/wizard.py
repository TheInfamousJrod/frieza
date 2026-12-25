"""Interactive menu and guided optimization wizard for Frieza."""
from __future__ import annotations

from dataclasses import dataclass, replace
import importlib.util
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
from typing import Any, Callable

from frieza import __version__
from frieza.comm.patch_sglang import patch_sglang
from frieza.comm.patch_vllm import patch_vllm
from frieza.nccl_tune import DEFAULT_MIN_GAIN_PCT, default_nccl_graph_path, inspect_nccl_graph_xml, run_tune_nccl
from frieza.nvml import NVMLClient
from frieza.probe import detect_humming_version, detect_inference_engines, run_probe
from frieza.profiles import (
    DEFAULT_P0_MEM_OFFSET,
    DEFAULT_P2_MEM_OFFSET,
    SAFE_P0_MEM_OFFSET,
    SAFE_P2_MEM_OFFSET,
    apply_group,
    auto_detect_3090_indices,
    build_profiles,
    check_preapply_safety,
    collect_profile_status,
    detect_p0_active,
    load_binning_specs,
    load_binning_specs_checked,
    parse_gpu_list,
    resolve_specs,
    validate_spec,
)
from frieza.thermals import chown_to_invoking_user, is_root, resolve_user_home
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
from frieza.ui import UI, visible_len
from frieza.unlocks import (
    apply_cpu_governor,
    apply_host_shm_memlock,
    apply_p0_unlock,
    apply_pcie_acs_disable,
    apply_persistence_mode,
    apply_rebar_modprobe,
    build_vbios_guide,
    plan_or_apply_kernel_flags,
    plan_p2p_driver,
    plan_tensor_unlock,
)


@dataclass(frozen=True)
class WizardItem:
    item_id: str
    title: str
    status: str
    tier: str
    group: str
    summary: str
    command_hint: str
    what: str
    impact: str


_GROUP_HEADERS: tuple[tuple[str, str], ...] = (
    ("no_sudo", "NO SUDO (runs directly, no root required)"),
    ("core_sudo", "CORE OPTIMIZATIONS (requires sudo)"),
    ("host_advisory", "HOST ADVISORIES (detected OS settings, optional sudo fixes)"),
    ("optional_sudo", "OPTIONAL / DOCKER (requires sudo)"),
    ("upstream_manual", "UPSTREAM & MANUAL GUIDES (print-only, never auto-executed)"),
    ("optional", "OPTIONAL ENGINE HOOKS (no sudo, requires vLLM or SGLang path)"),
)

_SYSTEM_SECURE_PATHS = {"/usr/local/sbin", "/usr/local/bin", "/usr/sbin", "/usr/bin", "/sbin", "/bin"}


def _has_torch() -> bool:
    try:
        return importlib.util.find_spec("torch") is not None
    except Exception:
        return False


def _format_item_ranges(nums: list[int]) -> str:
    """Format sorted or unsorted 1-based item numbers into compact ranges (e.g. '1-3, 5-6')."""
    if not nums:
        return ""
    s = sorted(set(nums))
    parts: list[str] = []
    start = end = s[0]
    for n in s[1:]:
        if n == end + 1:
            end = n
        else:
            parts.append(str(start) if start == end else f"{start}-{end}")
            start = end = n
    parts.append(str(start) if start == end else f"{start}-{end}")
    return ", ".join(parts)


def _sudo_mode_desc(mode: str) -> str:
    if mode == "none":
        return "never runs sudo, prints commands only"
    return "asks before running sudo"


def resolve_frieza_invocation(argv0: str | None = None, for_sudo: bool = False) -> tuple[list[str], str]:
    """Return (exec_argv, display_cmd) for invoking this Frieza installation."""
    raw = argv0 if argv0 is not None else (sys.argv[0] if sys.argv else "")
    if raw:
        p = Path(raw)
        if p.exists() and p.is_file():
            resolved = p.resolve()
            if resolved.name != "cli.py" and not resolved.name.startswith("unittest"):
                is_exec = os.name != "nt" and os.access(resolved, os.X_OK)
                exec_argv = [str(resolved)] if is_exec else [sys.executable, str(resolved)]
                try:
                    cwd_cand = (Path.cwd() / resolved.name).resolve()
                except OSError:
                    cwd_cand = None
                if not is_exec:
                    display_cmd = f"{sys.executable} {resolved}"
                elif is_exec and cwd_cand == resolved and not for_sudo:
                    display_cmd = f"./{resolved.name}"
                elif is_exec and cwd_cand == resolved and for_sudo:
                    display_cmd = f"./{resolved.name}"
                else:
                    found = shutil.which(resolved.name)
                    in_secure = str(resolved.parent) in _SYSTEM_SECURE_PATHS
                    if found and Path(found).resolve() == resolved and (not for_sudo or in_secure):
                        display_cmd = resolved.name
                    else:
                        display_cmd = str(resolved)
                return exec_argv, display_cmd
    return [sys.executable, "-m", "frieza.cli"], "frieza"


def _describe_item(opt_id: str, status: str, summary: str, acs_count: int = 0, gpu_count: int = 1) -> tuple[str, str]:
    s_clean = summary.rstrip(".")
    multi = gpu_count >= 2
    if opt_id == "p0_unlock":
        return (
            "Writes a user-level ~/.nv rule (0x166c5e=0) so CUDA stays at P0 (9,751 MHz) instead of dropping to P2 (9,501 MHz).",
            "~+2-3% GDDR6X bandwidth (+20-25 GB/s per card) at stock memory clocks. Does not stack with OC: P0 +1700 hits the same clock as P2 +2200.",
        )
    if opt_id == "p0_unlock_system":
        return (
            "Writes the same P0 memory lock to /etc/nvidia/nvidia-application-profiles-rc so Docker containers can bind-mount it (:ro).",
            "Brings CUDA P0 (+250 MHz real / +500 MHz effective base) into containerized vLLM and SGLang workloads.",
        )
    if opt_id == "cpu_governor":
        return (
            f"Sets Linux CPU frequency governor and EPP (Energy Performance Preference) to performance ({s_clean}).",
            "Cuts host kernel-launch jitter and lowers small-batch token latency (TTFT/ITL), especially during speculative decoding.",
        )
    if opt_id == "vf_profile":
        return (
            "Applies a clock-capped V/F undervolt (+core offset + ceiling = lower voltage at same MHz), memory offset, and power cap (or keeps current PL).",
            "Improves bandwidth with binned offsets while cutting power draw and VRAM junction heat (run tune for your card's safe limit).",
        )
    if opt_id == "kernel_flags":
        imp = (
            "Removes IOMMU translation overhead and PCIe link-sleep stalls (trades slightly higher idle watts; note VFIO/VM passthrough caveat)."
            if not multi
            else "Removes IOMMU translation overhead and PCIe link-sleep stalls for DMA/multi-GPU BAR1 stability (note VFIO/VM caveat and idle watts)."
        )
        return (
            f"Updates bootloader kernel flags with iommu=pt and pcie_aspm.policy=performance (+ pci=realloc=on on 4+ GPUs). ({s_clean})",
            imp,
        )
    if opt_id == "rebar" and status == "ELIGIBLE_REBOOT_REQUIRED":
        imp = (
            "Exposes full 32 GiB PCIe BAR1 aperture (does not increase 24 GiB VRAM); helps large host-GPU transfers."
            if not multi
            else "Required for hang-free BAR1 PCIe P2P across RTX 3090s (does not increase 24 GiB VRAM)."
        )
        return (
            "Writes NVreg_EnableResizableBar=1 to /etc/modprobe.d/ so Linux exposes full Resizable BAR1 after reboot.",
            imp,
        )
    if opt_id == "rebar":
        return (
            "Checks GPU Subsystem IDs, VBIOS versions, and resource1_resize for OEM ReBAR support (requires BIOS Above 4G + Re-Size BAR).",
            "Expands BAR1 from 256 MiB to 32 GiB per card (read-only checklist; vendor ReBAR ROM only, matching Subsystem ID).",
        )
    if opt_id == "persistence_mode":
        return (
            f"Enables NVIDIA persistence mode (-pm 1 + optional systemd drop-in) so the driver stays loaded when idle ({s_clean}).",
            "Prevents clock offsets, power limits, and fan settings from resetting between runs and removes cold-start driver init delay.",
        )
    if opt_id == "shm_hugepages":
        return (
            f"Remounts /dev/shm with 2 MiB transparent hugepages (huge=within_size) and sets RLIMIT_MEMLOCK to unlimited ({s_clean}).",
            "Cuts TLB misses on pinned host/UVA buffers and prevents memory-lock failures (add huge=within_size to /etc/fstab to persist).",
        )
    if opt_id == "pcie_acs":
        return (
            f"Live runtime setpci tweak disabling ACS redirect bits on {acs_count} bridge port(s) (resets on reboot; leave enabled for VM/VFIO passthrough).",
            "Avoids CPU root-complex hairpinning during GPU-to-GPU transfers, improving multi-GPU PCIe P2P bandwidth and latency.",
        )
    if opt_id == "tensor_unlock":
        return (
            "Prints the upstream Zagitta/gpu-unlock DKMS build guide to lift Ampere's FP32-accumulated BF16/FP16 Tensor Core cap.",
            "Up to ~2x BF16/FP16-acc32 compute (71 -> ~142 TFLOPS per 3090), speeding up prompt prefill (TTFT) and batched compute (batch=1 decode is mostly memory-BW bound).",
        )
    if opt_id == "p2p_driver" and status == "WARNING_SMALL_BAR1_HANG_RISK":
        return (
            f"Shows read-only VBIOS/BIOS steps to resolve small BAR1 (< 24 GiB) while P2P is active ({s_clean}).",
            "Prevents BAR1 exhaustion hangs and GPU lockups under multi-GPU P2P inference workloads.",
        )
    if opt_id == "p2p_driver":
        return (
            f"Prints the upstream patched open-gpu-kernel-modules build guide for BAR1 PCIe P2P + NVLink4 coexistence ({s_clean}).",
            "Unlocks ~26 GB/s uni / ~40-46 GB/s bi-directional GPU-to-GPU BAR1-P2P, cutting 4x/6x tensor-parallel AllReduce overhead.",
        )
    if opt_id == "bios_checklist":
        return (
            "Displays a read-only checklist for Native UEFI, Above 4G Decoding, Re-Size BAR, ACS Disabled, and OEM ReBAR VBIOS.",
            "Establishes the firmware baseline required for 32 GiB BAR1 and reliable multi-GPU PCIe P2P.",
        )
    if opt_id == "comm_patch":
        return (
            f"Installs reversible custom AllReduce/AllGather communicators into your vLLM or SGLang package (requires nvcc + ninja for first-run JIT; {s_clean}).",
            "~1.1x-3.3x lower small/medium AllReduce micro-latency vs stock NCCL (typically ~0-5% end-to-end decode gain; on 2x NVLink stock CustomAR can match or beat it).",
        )
    if opt_id == "nccl_tune":
        return (
            f"Non-root PyTorch probe benchmarking default/Ring vs Tree large-message AllReduce and rewriting only Ring speedintra/speedinter ({s_clean}).",
            "Can accelerate large-message prefill AllReduce (up to ~1.4x on 4x RTX 3090 topologies) while keeping Ring legal for int8 AllGather/Broadcast; fails closed if Tree does not win.",
        )
    return (summary, "Improves RTX 3090 inference performance or stability.")


def _detailed_explain(item: WizardItem) -> list[str]:
    undo_map = {
        "p0_unlock": "./frieza apply p0-unlock --revert --yes",
        "p0_unlock_system": "sudo ./frieza apply p0-unlock --system --revert --yes",
        "cpu_governor": "sudo ./frieza apply cpu-governor --revert --yes",
        "vf_profile": "sudo ./frieza profile stock --gpus <ids> --factory-pl  (and sudo ./frieza profile remove-systemd if persisted)",
        "kernel_flags": "sudo ./frieza apply kernel-flags --revert --yes  (then reboot)",
        "rebar": "sudo ./frieza apply rebar-modprobe --revert --yes  (then rebuild initramfs + reboot)",
        "persistence_mode": "sudo ./frieza apply persistence-mode --revert --yes",
        "shm_hugepages": "sudo ./frieza apply shm-hugepages --revert --yes",
        "pcie_acs": "sudo ./frieza apply pcie-acs --revert --yes  (or reboot)",
        "comm_patch": "./frieza comm revert --engine <vllm|sglang> --target-dir <path>",
        "nccl_tune": "./frieza tune-nccl --revert",
    }
    caveat_map = {
        "p0_unlock": "Takes effect on newly launched CUDA processes (restart running vLLM/SGLang engines). Requires driver >= 595.45.4.",
        "vf_profile": "Resets on reboot unless installed via --install-systemd after a passing 30-min soak.",
        "kernel_flags": "pcie_aspm.policy=performance increases idle power slightly while preserving ACPI _OSC OS control; iommu=pt reduces host DMA isolation for VMs.",
        "pcie_acs": "Do NOT disable ACS if you use GPU VFIO passthrough to VMs. Live setpci change resets on reboot.",
        "shm_hugepages": "limits.d applies to new SSH/login sessions. Pass --persist to install frieza-shm-hugepages.service so huge=within_size survives reboots without editing /etc/fstab.",
        "tensor_unlock": "External out-of-tree DKMS module; requires MOK enrollment if Secure Boot is enabled.",
        "p2p_driver": "External patched open-gpu-kernel-modules build; requires 24+ GiB BAR1 and MOK enrollment if Secure Boot is enabled.",
        "comm_patch": "Applies to bare-metal Python packages (not running Docker images). First run JIT-compiles CUDA kernels.",
        "nccl_tune": "Non-root PyTorch probe on idle multi-GPU rigs (TP=2/4/6/8). Never sets raw NCCL_ALGO=Tree; writes ~/.config/frieza/nccl_graph.xml only after int8 AllGather, Broadcast, BF16/FP16 parity, and gain threshold pass.",
    }
    lines = [
        f"What   : {item.what}",
        f"Impact : {item.impact}",
    ]
    if item.item_id in caveat_map:
        lines.append(f"Notes  : {caveat_map[item.item_id]}")
    if item.item_id in undo_map:
        lines.append(f"Undo   : {undo_map[item.item_id]}")
    return lines


def build_wizard_items(probe: dict[str, Any]) -> tuple[list[WizardItem], list[dict[str, Any]]]:
    """Build ordered actionable wizard items and active items from a probe dict."""
    opts = probe.get("optimizations") or []
    active = [o for o in opts if o.get("status") == "ALREADY_ACTIVE"]
    skip_statuses = {"ALREADY_ACTIVE", "PENDING_REBOOT", "UNSUPPORTED_DRIVER", "NOT_APPLICABLE"}
    by_id = {o["id"]: o for o in opts if o.get("status") not in skip_statuses}
    p0_info = probe.get("p0_profile") or {}
    ha = probe.get("host_audit") or {}
    gpu_count = max(1, sum(1 for g in (probe.get("gpus") or []) if g.get("is_3090")))

    items: list[WizardItem] = []

    def _add_opt(opt_id: str, tier: str, group: str, status_override: str | None = None) -> None:
        o = by_id.get(opt_id)
        if not o:
            return
        st_val = status_override or o["status"]
        what, impact = _describe_item(opt_id, o["status"], o["summary"], gpu_count=gpu_count)
        items.append(
            WizardItem(
                item_id=opt_id,
                title=o["title"],
                status=st_val,
                tier=tier,
                group=group,
                summary=o["summary"],
                command_hint=o["command"],
                what=what,
                impact=impact,
            )
        )

    # 1. Zero-sudo core
    _add_opt("p0_unlock", "no_sudo", "no_sudo")

    # 2. Runtime & reboot sudo core (kept contiguous)
    _add_opt("cpu_governor", "sudo_runtime", "core_sudo")
    _add_opt("vf_profile", "sudo_runtime", "core_sudo")
    if p0_info.get("driver_supported") is not False and not p0_info.get("system_active"):
        sys_sum = "Writes /etc/nvidia/nvidia-application-profiles-rc so Docker containers can bind-mount P0."
        what, impact = _describe_item("p0_unlock_system", "ELIGIBLE_RUNTIME_SUDO", sys_sum, gpu_count=gpu_count)
        items.append(
            WizardItem(
                item_id="p0_unlock_system",
                title="CUDA P0 Memory Lock (System / Docker)",
                status="ELIGIBLE_RUNTIME_SUDO",
                tier="sudo_runtime",
                group="optional_sudo",
                summary=sys_sum,
                command_hint="./frieza apply p0-unlock --system --yes",
                what=what,
                impact=impact,
            )
        )
    _add_opt("kernel_flags", "sudo_reboot", "core_sudo")
    rebar_o = by_id.get("rebar")
    if rebar_o and rebar_o.get("status") == "ELIGIBLE_REBOOT_REQUIRED":
        _add_opt("rebar", "sudo_reboot", "core_sudo")

    # 3. Detected host and environment advisories
    pm_disabled = ha.get("persistence_mode_disabled_gpus") or []
    no_pm_flag = bool(ha.get("persistenced_no_pm_flag"))
    if pm_disabled or no_pm_flag:
        if pm_disabled and no_pm_flag:
            pm_sum = f"Disabled on GPU(s) {pm_disabled} (nvidia-persistenced uses --no-persistence-mode)."
        elif pm_disabled:
            pm_sum = f"Disabled on GPU(s) {pm_disabled}; enable to keep clocks and power limits stable."
        else:
            pm_sum = "nvidia-persistenced runs with --no-persistence-mode; install systemd drop-in override."
        what, impact = _describe_item("persistence_mode", "HOST_FIX_SUDO", pm_sum, gpu_count=gpu_count)
        items.append(
            WizardItem(
                item_id="persistence_mode",
                title="GPU Persistence Mode",
                status="HOST_FIX_SUDO",
                tier="sudo_runtime",
                group="host_advisory",
                summary=pm_sum,
                command_hint="./frieza apply persistence-mode --yes",
                what=what,
                impact=impact,
            )
        )

    shm_huge = ha.get("shm_huge")
    memlock_val = ha.get("memlock_kib")
    low_memlock = isinstance(memlock_val, int) and not isinstance(memlock_val, bool) and memlock_val < 65536
    memlock_needs_fix = low_memlock and not bool(ha.get("memlock_configured"))
    if shm_huge == "never" or memlock_needs_fix:
        parts: list[str] = []
        if shm_huge == "never":
            parts.append("/dev/shm lacks huge=within_size")
        if memlock_needs_fix:
            parts.append(f"RLIMIT_MEMLOCK is {memlock_val} KiB (recommend unlimited)")
        shm_sum = "; ".join(parts) + " for pinned IPC/UVA buffers."
        what, impact = _describe_item("shm_hugepages", "HOST_FIX_SUDO", shm_sum, gpu_count=gpu_count)
        items.append(
            WizardItem(
                item_id="shm_hugepages",
                title="/dev/shm Hugepages & Memlock",
                status="HOST_FIX_SUDO",
                tier="sudo_runtime",
                group="host_advisory",
                summary=shm_sum,
                command_hint="./frieza apply shm-hugepages --persist --yes",
                what=what,
                impact=impact,
            )
        )

    acs_ports = ha.get("acs_enabled_ports") or []
    if acs_ports and gpu_count >= 2:
        acs_sum = f"{len(acs_ports)} PCIe bridge port(s) report ACS enabled; live setpci fix (resets on reboot)."
        what, impact = _describe_item("pcie_acs", "HOST_FIX_SUDO", acs_sum, acs_count=len(acs_ports), gpu_count=gpu_count)
        items.append(
            WizardItem(
                item_id="pcie_acs",
                title="PCIe ACS Disable (Live / Runtime)",
                status="HOST_FIX_SUDO",
                tier="sudo_runtime",
                group="host_advisory",
                summary=acs_sum,
                command_hint="./frieza apply pcie-acs --yes",
                what=what,
                impact=impact,
            )
        )

    # 4. External upstream builds & manual steps (print-only)
    p2p_o = by_id.get("p2p_driver")
    if p2p_o:
        is_warn = p2p_o.get("status") == "WARNING_SMALL_BAR1_HANG_RISK"
        _add_opt("p2p_driver", "manual" if is_warn else "upstream", "upstream_manual", status_override=None if is_warn else "UPSTREAM_GUIDE")
    _add_opt("tensor_unlock", "upstream", "upstream_manual", status_override="UPSTREAM_GUIDE")
    if rebar_o and rebar_o.get("status") == "MANUAL_BIOS_OR_VBIOS":
        _add_opt("rebar", "manual", "upstream_manual")
    _add_opt("bios_checklist", "manual", "upstream_manual")

    # 5. Optional zero-sudo engine communicator & NCCL graph tuner
    _add_opt("comm_patch", "optional_comm", "optional")
    _add_opt("nccl_tune", "optional_nccl", "optional")

    # Guarantee 1..N numbering always matches _GROUP_HEADERS display order.
    grp_order = {k: idx for idx, (k, _) in enumerate(_GROUP_HEADERS)}
    items.sort(key=lambda it: grp_order.get(it.group, 99))

    return items, active


def _count_scored(probe: dict[str, Any]) -> tuple[int, int]:
    scored = [
        o for o in (probe.get("optimizations") or [])
        if o.get("status") not in ("OPTIONAL_ENGINE", "UNSUPPORTED_DRIVER", "NOT_APPLICABLE")
    ]
    done = sum(1 for o in scored if o.get("status") == "ALREADY_ACTIVE")
    return done, max(1, len(scored))


def _default_run_cmd(cmd: list[str]) -> subprocess.CompletedProcess[Any]:
    return subprocess.run(cmd, check=False)


def _is_yes(raw: str | None) -> bool:
    return raw is not None and raw.strip().lower() in ("y", "yes")


class WizardSession:
    """Stateful interactive menu and guided optimizer console."""

    def __init__(
        self,
        ui: UI,
        sudo_mode: str = "prompt",
        gddr6x_bin: str = "",
        no_color: bool = False,
        ascii_only: bool = False,
        argv0: str | None = None,
        input_fn: Callable[[str], str] = input,
        runner_fn: Callable[[list[str]], Any] = _default_run_cmd,
        probe_fn: Callable[..., dict[str, Any]] = run_probe,
        is_root_fn: Callable[[], bool] = is_root,
        detect_engines_fn: Callable[..., dict[str, Any]] = detect_inference_engines,
        pause_after_view: bool = True,
    ) -> None:
        self.ui = ui
        self.sudo_mode = "none" if sudo_mode == "none" else "prompt"
        self.gddr6x_bin = gddr6x_bin
        self.no_color = no_color
        self.ascii_only = ascii_only
        self.argv0 = argv0
        self.input_fn = input_fn
        self.runner_fn = runner_fn
        self.probe_fn = probe_fn
        self.is_root_fn = is_root_fn
        self.detect_engines_fn = detect_engines_fn
        self.pause_after_view = pause_after_view
        self._baseline_prompted = False
        self._last_bench: dict[str, Any] | None = None
        self._last_soak: dict[str, Any] | None = None

    def _pause(self) -> None:
        if self.pause_after_view:
            self._ask("\nPress Enter to continue...", default="")

    def _ask_choice(self, prompt: str, valid: set[str], default: str = "") -> str | None:
        while True:
            raw = self._ask(prompt, default=default)
            if raw is None:
                return None
            low = raw.lower()
            if low in valid:
                return low
            print(self.ui.c("amber", f"Unrecognized choice '{raw}'. Valid: {', '.join(sorted(v for v in valid if v)) or 'Enter'}."))

    def _ask_number(self, prompt: str, default: str, kind: type = int, min_val: float | None = None) -> Any:
        while True:
            raw = self._ask(prompt, default=default)
            if raw is None:
                return None
            if not raw and default == "":
                return None
            try:
                val = kind(raw)
            except ValueError:
                print(self.ui.c("amber", f"Please enter a valid number (got '{raw}')."))
                continue
            if min_val is not None and val < min_val:
                print(self.ui.c("amber", f"Value must be >= {min_val}."))
                continue
            return val

    def _probe(self) -> dict[str, Any]:
        return self.probe_fn(gddr6x_bin=self.gddr6x_bin)

    def _ask(self, prompt: str, default: str = "") -> str | None:
        try:
            raw = self.input_fn(prompt)
        except (EOFError, KeyboardInterrupt):
            print()
            return None
        val = raw.strip()
        return val if val else default

    def _record_manual(self, manual_commands: list[str], cmd: str) -> None:
        if cmd and cmd not in manual_commands:
            manual_commands.append(cmd)

    def _format_cli_cmd(self, cli_args: list[str], use_sudo: bool, preserve_python: bool = False) -> tuple[list[str], str]:
        exec_argv, display_bin = resolve_frieza_invocation(self.argv0, for_sudo=use_sudo)
        forwarded: list[str] = []
        if self.no_color:
            forwarded.append("--no-color")
        if self.ascii_only:
            forwarded.append("--ascii")
        if self.gddr6x_bin:
            forwarded.extend(["--gddr6x-bin", self.gddr6x_bin])
        if preserve_python and use_sudo:
            # Preserve the active virtualenv Python in both exec_cmd and copy-paste display_str.
            if exec_argv and len(exec_argv) == 1 and exec_argv[0].endswith("frieza"):
                py_exec = [sys.executable, exec_argv[0]]
                disp_parts = ["sudo", sys.executable, display_bin, *cli_args]
            else:
                py_exec = exec_argv
                disp_parts = ["sudo", *py_exec, *cli_args]
            exec_cmd = ["sudo", *py_exec, *forwarded, *cli_args]
            return exec_cmd, shlex.join(disp_parts)
        exec_cmd = (["sudo"] if use_sudo else []) + exec_argv + forwarded + cli_args
        if " " in display_bin:
            disp_parts = (["sudo"] if use_sudo else []) + shlex.split(display_bin) + cli_args
        else:
            disp_parts = (["sudo"] if use_sudo else []) + [display_bin, *cli_args]
        return exec_cmd, shlex.join(disp_parts)

    def _print_error(self, msg: str) -> None:
        print(self.ui.card("ERROR", [self.ui.c("red", msg)], accent="red"))

    def _handle_sudo_step(
        self,
        title: str,
        preview_lines: list[str],
        cli_args: list[str],
        manual_commands: list[str],
        direct_fn: Callable[[], None] | None = None,
        preserve_python: bool = False,
    ) -> bool:
        print(self.ui.card(f"PREVIEW: {title}", preview_lines, accent="cyan"))
        if self.is_root_fn():
            ans = self._ask("\nApply now (already root)? [y/N]: ", default="n")
            if _is_yes(ans):
                if direct_fn is not None:
                    direct_fn()
                    return True
                exec_cmd, _ = self._format_cli_cmd(cli_args, use_sudo=False)
                proc = self.runner_fn(exec_cmd)
                rc = getattr(proc, "returncode", 1)
                if rc != 0:
                    print(self.ui.card("COMMAND EXITED NON-ZERO", [f"Exit code: {rc}"], accent="amber"))
                    return False
                return True
            return False

        exec_cmd, display_str = self._format_cli_cmd(cli_args, use_sudo=True, preserve_python=preserve_python)
        print(f"\n  {self.ui.c('cyan', self.ui.g.arrow)} {display_str}")
        if self.sudo_mode == "none":
            print(f"  {self.ui.c('muted', 'Zero-sudo mode active: Frieza will not invoke sudo. Copy the command above to run manually.')}")
            self._record_manual(manual_commands, display_str)
            return False

        choice = self._ask_choice(
            "\nAction: [r] Run with sudo now  [c] Save command for later  [s] Skip [c]: ",
            {"r", "run", "c", "cmd", "command", "s", "skip"},
            default="c",
        )
        if choice is None:
            return False
        low = choice.lower()
        if low in ("r", "run"):
            proc = self.runner_fn(exec_cmd)
            rc = getattr(proc, "returncode", 1)
            if rc != 0:
                print(self.ui.card("SUDO COMMAND FAILED", [f"Exit code: {rc}", f"Retry command: {display_str}"], accent="amber"))
                self._record_manual(manual_commands, display_str)
                return False
            return True
        if low in ("c", "cmd", "command"):
            self._record_manual(manual_commands, display_str)
            print(f"  {self.ui.c('muted', 'Saved command to summary.')}")
            return False
        return False

    def _print_manual_commands(self, manual_commands: list[str]) -> None:
        if not manual_commands:
            return
        lines = [self.ui.c("muted", "Run these commands manually when ready:")]
        lines.append("")
        lines.extend(f"  {cmd}" for cmd in manual_commands)
        print(self.ui.card("COPY-PASTE SUDO COMMANDS", lines, accent="amber"))

    def _preview_lines_from_apply(self, res: dict[str, Any]) -> list[str]:
        lines: list[str] = []
        if res.get("target"):
            lines.append(f"Target : {res['target']}")
        if res.get("preview"):
            if lines:
                lines.append("")
            lines.extend(str(res["preview"]).splitlines())
        if res.get("notes"):
            if lines:
                lines.append("")
            lines.extend(self.ui.c("muted", str(n)) for n in res["notes"])
        return lines or ["No changes previewed."]

    def _run_tune_flow(self, manual_commands: list[str]) -> bool:
        from frieza.cli import _render_tune_result

        if not _has_torch():
            self._print_error(
                "PyTorch with CUDA is required for `frieza tune` (not installed in this Python). "
                "Activate your vLLM/SGLang virtualenv (or install via `pip install -e .[gpu]`), or pick a Preset profile."
            )
            return False
        g_raw = self._ask("GPUs to tune (comma-separated, blank for detected 3090s): ", default="")
        if g_raw is None:
            return False
        dur = self._ask_number("Seconds per offset step [8]: ", default="8", kind=float, min_val=0.5)
        if dur is None:
            return False
        gpus = parse_gpu_list(g_raw) or auto_detect_3090_indices()
        prev = run_tune(gpus, detect_p0_active(), duration_per_step=dur, dry_run=True)
        cli_args = ["tune", "--duration-per-step", str(dur)]
        if g_raw:
            cli_args.extend(["--gpus", g_raw])
        prev_lines = [
            f"GPUs          : {list(gpus)}",
            f"GPC steps MHz : {prev.get('gpc_steps_mhz')}",
            f"MEM steps MHz : {prev.get('mem_steps_mhz')}",
            f"Step duration : {dur}s (est. total ~{prev.get('estimated_total_s')}s)",
            self.ui.c("muted", "Saves per-card optimal offsets to ~/.config/frieza/binning.json and restores safe caps on exit."),
        ]
        return self._handle_sudo_step(
            "TUNE",
            prev_lines,
            cli_args,
            manual_commands,
            direct_fn=lambda: print(_render_tune_result(self.ui, run_tune(gpus, detect_p0_active(), duration_per_step=dur, dry_run=False))),
            preserve_python=True,
        )

    def _interactive_profile_apply(self, manual_commands: list[str]) -> bool:
        from frieza.cli import _render_profile_status

        auto_g = auto_detect_3090_indices()
        default_main = ",".join(str(g) for g in auto_g)
        if not default_main:
            self._print_error("No RTX 3090 GPUs detected on this host.")
            return False

        p0 = detect_p0_active()
        profs = build_profiles(p0)
        bin_file = resolve_user_home() / ".config/frieza/binning.json"
        has_binning = bin_file.is_file()

        mode_opts = "[p] Preset profile"
        if has_binning:
            mode_opts += "  [b] Apply saved binning.json"
        mode_opts += "  [t] Per-card tune first (sudo + idle GPUs + PyTorch) [p]: "
        print(
            self.ui.card(
                "V/F UNDERVOLT & POWER CAP",
                [
                    "A +core offset with a clock ceiling runs the same MHz at lower voltage (cooler & less power-cap bouncing).",
                    "Presets let you choose safe unbinned memory offsets (+1000 P0 / +1500 P2), full/binned (+1700 / +2200), or keep current power limits.",
                ],
                accent="cyan",
            )
        )
        wf = self._ask(f"\nMethod: {mode_opts}", default="p")
        if wf is None:
            return False
        wf_low = wf.lower()
        if wf_low == "t":
            ran = self._run_tune_flow(manual_commands)
            if not ran:
                return False
            has_binning = bin_file.is_file()
            use_bin = has_binning
        else:
            use_bin = wf_low == "b" and has_binning

        mode_s = "P0 unlocked (+1700 P0 == +2200 P2 clock)" if p0 else "P2 legacy (<= +2200 MHz default)"
        plist = [f"  {self.ui.bold(k)}{' ' * max(2, 10 - len(k))}{v.description}" for k, v in profs.items()]
        card_lines = [
            f"Detected memory mode : {mode_s}",
            f"Detected RTX 3090s   : {len(auto_g)}x (GPUs {default_main})",
            self.ui.c("muted", "Format: Power limit, +core offset (undervolt), core ceiling (thermal cap), +mem offset (GDDR6X BW)."),
            "",
            *plist,
        ]
        print(self.ui.card("PROFILE SELECTION", card_lines, accent="cyan"))
        prof_name = self._ask("\nProfile [balanced]: ", default="balanced")
        if prof_name is None:
            return False
        prof_name = prof_name.lower()
        if prof_name not in profs:
            self._print_error(f"Unknown profile '{prof_name}'. Choose one of: {', '.join(profs)}.")
            return False

        if len(auto_g) == 1:
            main_gpus = auto_g
            worker_gpus: tuple[int, ...] = ()
        else:
            all_ans = self._ask(f"Apply to all {len(auto_g)} detected RTX 3090s ({default_main})? [Y/n]: ", default="y")
            if all_ans is None:
                return False
            if _is_yes(all_ans):
                main_gpus = auto_g
                worker_gpus = ()
            else:
                print(
                    self.ui.c(
                        "muted",
                        "Enter a subset of GPUs (leave Secondary blank), or split into Primary (full cap) and Secondary (lower power/clock cap).",
                    )
                )
                main_raw = self._ask(f"Primary GPUs [{default_main}]: ", default=default_main)
                if main_raw is None:
                    return False
                worker_raw = self._ask("Secondary (lower-power) GPUs (optional, blank for none): ", default="")
                if worker_raw is None:
                    return False
                main_gpus = parse_gpu_list(main_raw)
                worker_gpus = parse_gpu_list(worker_raw)

        if not main_gpus:
            self._print_error("Primary GPU list cannot be empty.")
            return False
        overlap = sorted(set(main_gpus) & set(worker_gpus))
        if overlap:
            self._print_error(f"Primary and secondary GPUs must be disjoint; overlap on GPU(s) {overlap}.")
            return False

        prof = profs[prof_name]
        keep_pl = False
        factory_pl = False
        mem_override: int | None = None
        if prof.is_oc:
            pl_ans = self._ask_choice(
                f"Power limit: [p] Profile cap ({prof.main.pl_w}W)  [k] Keep current GPU power limits [p]: ",
                {"p", "k"},
                default="p",
            )
            if pl_ans is None:
                return False
            keep_pl = pl_ans == "k"
            if not use_bin:
                safe_m = SAFE_P0_MEM_OFFSET if p0 else SAFE_P2_MEM_OFFSET
                full_m = DEFAULT_P0_MEM_OFFSET if p0 else DEFAULT_P2_MEM_OFFSET
                m_ans = self._ask_choice(
                    f"Memory offset: [s] Safe unbinned (+{safe_m} MHz)  [f] Full/binned (+{full_m} MHz) [s]: ",
                    {"s", "f"},
                    default="s",
                )
                if m_ans is None:
                    return False
                mem_override = full_m if m_ans == "f" else safe_m
        else:
            pl_ans = self._ask_choice(
                "Stock power limit: [k] Keep current PL  [f] Reset to factory default  [c] Cap at 330W [k]: ",
                {"k", "f", "c"},
                default="k",
            )
            if pl_ans is None:
                return False
            if pl_ans == "k":
                keep_pl = True
            elif pl_ans == "f":
                factory_pl = True
            else:
                prof = replace(prof, main=replace(prof.main, pl_w=330))

        st = collect_profile_status(main_gpus, worker_gpus, gddr6x_bin=self.gddr6x_bin)
        print(_render_profile_status(self.ui, st))
        m_spec, w_spec = resolve_specs(prof, mem=mem_override)
        per_gpu_main: dict[int, Any] | None = None
        per_gpu_worker: dict[int, Any] | None = None
        bin_warns: list[str] = []
        if use_bin and prof.is_oc:
            bin_map, bin_warns = load_binning_specs_checked(bin_file, live_gpus=st["gpus"])
            per_gpu_main = {g: replace(m_spec, gpc_mhz=bin_map[g][0], mem_mhz=bin_map[g][1]) for g in main_gpus if g in bin_map}
            if w_spec and worker_gpus:
                per_gpu_worker = {g: replace(w_spec, gpc_mhz=bin_map[g][0], mem_mhz=bin_map[g][1]) for g in worker_gpus if g in bin_map}

        is_single = len(main_gpus) == 1 and not worker_gpus
        warns = list(bin_warns) + validate_spec("main", m_spec, prof.name == "sprint", p0, single_gpu=is_single)
        if per_gpu_main:
            for g, gs in per_gpu_main.items():
                warns += validate_spec(f"main(G{g})", gs, prof.name == "sprint", p0, single_gpu=is_single)
        if w_spec and worker_gpus:
            warns += validate_spec("worker", w_spec, False, p0)
            if per_gpu_worker:
                for g, gs in per_gpu_worker.items():
                    warns += validate_spec(f"worker(G{g})", gs, False, p0)
        ok, msg = check_preapply_safety(st["gpus"], main_gpus, worker_gpus, prof)
        if not ok:
            self._print_error(msg)
            return False

        notes = apply_group(None, main_gpus, m_spec, dry_run=True, per_gpu_specs=per_gpu_main, p0_active=p0, keep_pl=keep_pl, factory_pl=factory_pl)
        if w_spec and worker_gpus:
            notes += apply_group(None, worker_gpus, w_spec, dry_run=True, per_gpu_specs=per_gpu_worker, p0_active=p0, keep_pl=keep_pl, factory_pl=factory_pl)
        main_csv = ",".join(str(g) for g in main_gpus)
        worker_csv = ",".join(str(g) for g in worker_gpus)
        if worker_csv:
            cli_args = ["profile", prof_name, "--main-gpus", main_csv, "--worker-gpus", worker_csv]
        else:
            cli_args = ["profile", prof_name, "--gpus", main_csv]
        if keep_pl:
            cli_args.append("--keep-pl")
        if factory_pl:
            cli_args.append("--factory-pl")
        if use_bin and prof.is_oc:
            cli_args.append("--from-binning")
        elif mem_override is not None and prof.is_oc:
            cli_args.extend(["--mem", str(mem_override)])

        def _apply_direct() -> None:
            all_g = tuple(sorted(set(main_gpus + worker_gpus)))
            with NVMLClient(all_g) as nvml:
                done_notes = apply_group(
                    nvml, main_gpus, m_spec, dry_run=False, also_pstate2=not prof.is_oc,
                    per_gpu_specs=per_gpu_main, p0_active=p0, keep_pl=keep_pl, factory_pl=factory_pl,
                )
                if w_spec and worker_gpus:
                    done_notes += apply_group(
                        nvml, worker_gpus, w_spec, dry_run=False, also_pstate2=not prof.is_oc,
                        per_gpu_specs=per_gpu_worker, p0_active=p0, keep_pl=keep_pl, factory_pl=factory_pl,
                    )
            print(self.ui.banner_unlocked(f"Profile '{prof.name}' Applied", done_notes + warns, badge="APPLIED"))

        return self._handle_sudo_step(
            f"PROFILE {prof.name.upper()}",
            notes + warns,
            cli_args,
            manual_commands,
            direct_fn=_apply_direct,
        )

    def _apply_single_comm(self, engine: str, target_path: Path, action: str) -> bool:
        fn = patch_vllm if engine == "vllm" else patch_sglang
        revert = action == "revert"
        preview = fn(target_path, revert=revert, dry_run=True)
        h_adv = ""
        if engine == "vllm" and not revert:
            h_info = detect_humming_version(target_path)
            if h_info.get("needs_upgrade"):
                h_adv = (
                    f"humming-kernels {h_info.get('version')} detected (< {h_info.get('min_recommended')}); "
                    "consider upgrading to >= 0.1.21.post1 (+1-4% SM86 decode, -35% prefill TTFT)."
                )
        lines = [
            f"Action : {action}",
            f"Status : {preview.get('status')}",
            f"Target : {preview.get('target')}",
            f"Backup : {preview.get('backup')}",
        ]
        if h_adv:
            lines.extend(["", self.ui.c("amber", h_adv)])
        print(self.ui.card(f"COMM {action.upper()} PREVIEW ({engine.upper()})", lines, accent="cyan"))
        confirm = self._ask(f"\nProceed to {action} {engine.upper()} communicator (no sudo)? [y/N]: ", default="n")
        if not _is_yes(confirm):
            return False
        res = fn(target_path, revert=revert, dry_run=False)
        if revert:
            print(self.ui.card("COMMUNICATOR REVERTED", [f"Restored {res.get('target')}"], accent="cyan"))
        else:
            ok_lines = [
                f"Target: {res.get('target')}",
                f"Backup: {res.get('backup')}",
                "Largest gains on NVLink4 pairs; bridgeless PCIe mode also included.",
            ]
            if h_adv:
                ok_lines.append(h_adv)
            print(self.ui.banner_unlocked(f"{engine.upper()} Communicator Installed", ok_lines))
        return True

    def _manual_comm_prompt(self, action: str) -> bool:
        eng_raw = self._ask("Engine [vllm/sglang] [vllm]: ", default="vllm")
        if eng_raw is None:
            return False
        engine = eng_raw.lower()
        if engine not in ("vllm", "sglang"):
            self._print_error("Engine must be 'vllm' or 'sglang'.")
            return False
        target_raw = self._ask(f"Path to {engine} package directory (blank to cancel): ", default="")
        if not target_raw:
            return False
        return self._apply_single_comm(engine, Path(target_raw).expanduser(), action)

    def _interactive_comm_flow(self, action: str = "install") -> bool:
        detected = self.detect_engines_fn() or {}
        installs = detected.get("installs") or []
        containers = detected.get("docker_containers") or []

        if installs:
            lines = [self.ui.c("muted", "vLLM and SGLang patch separate packages and do not conflict."), ""]
            for idx, inst in enumerate(installs, start=1):
                eng_lbl = "vLLM" if inst["engine"] == "vllm" else "SGLang"
                badge = self.ui.pill("PATCHED", "green") if inst.get("patched") else self.ui.pill("not installed", "cyan")
                lines.append(f"{self.ui.bold(f'{idx:>2}')}  {badge}  {self.ui.bold(eng_lbl)} ({inst.get('source', 'detected')})")
                lines.append(f"      {self.ui.c('muted', inst['path'])}")
                hum = inst.get("humming") or {}
                if inst["engine"] == "vllm" and hum.get("needs_upgrade") and action == "install":
                    hv = hum.get("version")
                    hmin = hum.get("min_recommended")
                    lines.append(
                        f"      {self.ui.c('amber', f'humming-kernels {hv} (< {hmin}); separate pip package for W4A16 (not updated by comm patch).')}"
                    )
            if containers:
                cnames = ", ".join(f"{c['name']} ({c['engine']})" for c in containers[:4])
                lines.extend(["", self.ui.c("muted", f"Docker container(s) also running: {cnames}")])
            print(self.ui.card("DETECTED INFERENCE ENGINES", lines, accent="cyan"))

            if action == "install":
                unpatched = [i for i in installs if not i.get("patched")]
                if unpatched:
                    prompt = f"\nSelect: [1-{len(installs)}] Pick one  [a] Install for all unpatched  [m] Custom path  [s] Skip [s]: "
                else:
                    prompt = f"\nSelect: [1-{len(installs)}] Re-patch one  [m] Custom path  [s] Skip [s]: "
                choice = self._ask(prompt, default="s")
                if choice is None:
                    return False
                low = choice.lower()
                if low == "s":
                    return False
                if low == "m":
                    return self._manual_comm_prompt(action)
                if low == "a" and unpatched:
                    any_ok = False
                    for inst in unpatched:
                        print()
                        if self._apply_single_comm(inst["engine"], Path(inst["path"]), action):
                            any_ok = True
                    return any_ok
                if low.isdigit() and 1 <= int(low) <= len(installs):
                    inst = installs[int(low) - 1]
                    return self._apply_single_comm(inst["engine"], Path(inst["path"]), action)
                return False

            prompt = f"\nSelect: [1-{len(installs)}] Revert one  [m] Custom path  [s] Skip [s]: "
            choice = self._ask(prompt, default="s")
            if choice is None:
                return False
            low = choice.lower()
            if low == "m":
                return self._manual_comm_prompt(action)
            if low.isdigit() and 1 <= int(low) <= len(installs):
                inst = installs[int(low) - 1]
                return self._apply_single_comm(inst["engine"], Path(inst["path"]), action)
            return False

        if containers:
            c_summary = ", ".join(f"{c['name']} ({c['engine']})" for c in containers[:6])
            clines = [f"Detected containerized engine(s): {c_summary}"]
            clines.extend(
                [
                    "",
                    "No host Python vLLM/SGLang packages found. Host patching applies to bare-metal Python virtualenvs;",
                    "for Docker containers, use menu [6] Engine env & Docker flags or patch inside your image/mount.",
                ]
            )
            print(self.ui.card("CONTAINERIZED ENGINES DETECTED", clines, accent="cyan"))
        else:
            print(
                self.ui.c(
                    "muted",
                    "No host vLLM or SGLang packages detected automatically (normal if you run them in Docker or haven't installed them yet).",
                )
            )
        choice = self._ask("\n[m] Enter a custom host package path  [s] Skip [s]: ", default="s")
        if choice is not None and choice.lower() == "m":
            return self._manual_comm_prompt(action)
        return False

    def _interactive_tune_nccl_flow(self) -> bool:
        from frieza.cli import _render_tune_nccl_result

        existing = inspect_nccl_graph_xml(default_nccl_graph_path())
        if existing is not None:
            dev_csv = ",".join(str(d) for d in existing.get("devs") or [])
            print(
                self.ui.card(
                    "NCCL GRAPH STATUS",
                    [
                        f"Active file : {existing['path']}",
                        f"Topology    : TP={existing['world_size']} (GPUs {dev_csv})",
                        f"Ring speeds : speedintra={existing['ring_speedintra']:g}, speedinter={existing['ring_speedinter']:g} (Tree {existing['tree_speedintra']:g}/{existing['tree_speedinter']:g})",
                    ],
                    accent="green",
                )
            )
            act = self._ask_choice("\nAction: [t] Re-run tune-nccl probe  [r] Revert to stock NCCL  [s] Skip [s]: ", {"t", "r", "s"}, default="s")
            if act is None or act == "s":
                return False
            if act == "r":
                res_rev = run_tune_nccl(revert=True)
                print(_render_tune_nccl_result(self.ui, res_rev))
                return res_rev.get("status") == "reverted"

        if not _has_torch():
            self._print_error(
                "PyTorch with CUDA is required for `frieza tune-nccl` (not installed in this Python). "
                "Activate your vLLM/SGLang virtualenv (or install via `pip install -e .[gpu]`)."
            )
            return False

        g_raw = self._ask("GPUs to probe (2/4/6/8 comma-separated, blank for auto): ", default="")
        if g_raw is None:
            return False
        min_gain = self._ask_number(
            f"Minimum % speedup at gate size to enable graph [{DEFAULT_MIN_GAIN_PCT:g}]: ",
            default=f"{DEFAULT_MIN_GAIN_PCT:g}",
            kind=float,
            min_val=0.0,
        )
        if min_gain is None:
            return False
        prev = run_tune_nccl(gpus_raw=g_raw, min_gain_pct=min_gain, dry_run=True)
        print(_render_tune_nccl_result(self.ui, prev))
        confirm = self._ask("\nRun non-root NCCL Ring-vs-Tree probe now? [y/N]: ", default="n")
        if not _is_yes(confirm):
            return False
        res = run_tune_nccl(gpus_raw=g_raw, min_gain_pct=min_gain, dry_run=False)
        print(_render_tune_nccl_result(self.ui, res))
        return bool(res.get("enabled"))

    def _run_item(self, item: WizardItem, probe: dict[str, Any], manual_commands: list[str]) -> bool:
        from frieza.cli import _render_apply_result, _render_upstream_guide, _render_vbios

        try:
            iid = item.item_id
            if iid == "p0_unlock":
                prev = apply_p0_unlock(system=False, dry_run=True)
                print(_render_apply_result(self.ui, "p0-unlock", prev, dry=True))
                ans = self._ask("\nApply user-level P0 unlock (~/.nv, no sudo)? [y/N]: ", default="n")
                if not _is_yes(ans):
                    return False
                res = apply_p0_unlock(system=False, dry_run=False)
                print(_render_apply_result(self.ui, "p0-unlock", res, dry=False))
                return True

            if iid == "p0_unlock_system":
                prev = apply_p0_unlock(system=True, dry_run=True)
                return self._handle_sudo_step(
                    "P0-UNLOCK (SYSTEM / DOCKER)",
                    self._preview_lines_from_apply(prev),
                    ["apply", "p0-unlock", "--system", "--yes"],
                    manual_commands,
                    direct_fn=lambda: print(
                        _render_apply_result(self.ui, "p0-unlock --system", apply_p0_unlock(system=True, dry_run=False), dry=False)
                    ),
                )

            if iid == "cpu_governor":
                p_ans = self._ask("Persist CPU performance governor across reboots via systemd? [y/N]: ", default="n")
                if p_ans is None:
                    return False
                persist = _is_yes(p_ans)
                prev = apply_cpu_governor(dry_run=True, persist=persist)
                cli_args = ["apply", "cpu-governor", *(["--persist"] if persist else []), "--yes"]
                return self._handle_sudo_step(
                    "CPU-GOVERNOR",
                    self._preview_lines_from_apply(prev),
                    cli_args,
                    manual_commands,
                    direct_fn=lambda: print(
                        _render_apply_result(self.ui, "cpu-governor", apply_cpu_governor(dry_run=False, persist=persist), dry=False)
                    ),
                )

            if iid == "vf_profile":
                return self._interactive_profile_apply(manual_commands)

            if iid == "persistence_mode":
                no_pm_flag = bool((probe.get("host_audit") or {}).get("persistenced_no_pm_flag"))
                def_s = "y" if no_pm_flag else "n"
                p_label = "[Y/n]" if no_pm_flag else "[y/N]"
                p_ans = self._ask(f"Install systemd drop-in override (--persist) so persistence mode survives reboot? {p_label}: ", default=def_s)
                if p_ans is None:
                    return False
                persist = _is_yes(p_ans)
                prev = apply_persistence_mode(dry_run=True, persist=persist)
                cli_args = ["apply", "persistence-mode", *(["--persist"] if persist else []), "--yes"]
                return self._handle_sudo_step(
                    "PERSISTENCE-MODE",
                    self._preview_lines_from_apply(prev),
                    cli_args,
                    manual_commands,
                    direct_fn=lambda: print(
                        _render_apply_result(self.ui, "persistence-mode", apply_persistence_mode(dry_run=False, persist=persist), dry=False)
                    ),
                )

            if iid == "shm_hugepages":
                p_ans = self._ask("Persist /dev/shm hugepages across reboots via systemd (--persist)? [Y/n]: ", default="y")
                if p_ans is None:
                    return False
                persist = _is_yes(p_ans)
                prev = apply_host_shm_memlock(dry_run=True, persist=persist)
                cli_args = ["apply", "shm-hugepages", *(["--persist"] if persist else []), "--yes"]
                return self._handle_sudo_step(
                    "SHM-HUGEPAGES",
                    self._preview_lines_from_apply(prev),
                    cli_args,
                    manual_commands,
                    direct_fn=lambda: print(
                        _render_apply_result(self.ui, "shm-hugepages", apply_host_shm_memlock(dry_run=False, persist=persist), dry=False)
                    ),
                )

            if iid == "pcie_acs":
                prev = apply_pcie_acs_disable(dry_run=True)
                return self._handle_sudo_step(
                    "PCIE-ACS",
                    self._preview_lines_from_apply(prev),
                    ["apply", "pcie-acs", "--yes"],
                    manual_commands,
                    direct_fn=lambda: print(
                        _render_apply_result(self.ui, "pcie-acs", apply_pcie_acs_disable(dry_run=False), dry=False)
                    ),
                )

            if iid == "kernel_flags":
                prev = plan_or_apply_kernel_flags(dry_run=True)
                if prev.get("status") in ("preview", "manual"):
                    print(_render_apply_result(self.ui, "kernel-flags", prev, dry=False))
                    if prev.get("commands"):
                        self._record_manual(manual_commands, str(prev["commands"]))
                    return False
                return self._handle_sudo_step(
                    "KERNEL-FLAGS",
                    self._preview_lines_from_apply(prev),
                    ["apply", "kernel-flags", "--yes"],
                    manual_commands,
                    direct_fn=lambda: print(
                        _render_apply_result(self.ui, "kernel-flags", plan_or_apply_kernel_flags(dry_run=False), dry=False)
                    ),
                )

            if iid == "rebar" and item.tier == "sudo_reboot":
                prev = apply_rebar_modprobe(dry_run=True)
                return self._handle_sudo_step(
                    "REBAR-MODPROBE",
                    self._preview_lines_from_apply(prev),
                    ["apply", "rebar-modprobe", "--yes"],
                    manual_commands,
                    direct_fn=lambda: print(
                        _render_apply_result(self.ui, "rebar-modprobe", apply_rebar_modprobe(dry_run=False), dry=False)
                    ),
                )

            if iid == "tensor_unlock":
                print(_render_upstream_guide(self.ui, "tensor-unlock", plan_tensor_unlock(probe)))
                return False

            if iid == "p2p_driver" and item.tier == "upstream":
                print(_render_upstream_guide(self.ui, "p2p-driver", plan_p2p_driver(probe)))
                return False

            if iid in ("rebar", "bios_checklist", "p2p_driver"):
                print(_render_vbios(self.ui, build_vbios_guide(probe)))
                return False

            if iid == "comm_patch":
                return self._interactive_comm_flow(action="install")

            if iid == "nccl_tune":
                return self._interactive_tune_nccl_flow()

            self._print_error(f"Unknown wizard item '{iid}'.")
            return False
        except (ValueError, PermissionError, RuntimeError, FileNotFoundError, OSError, subprocess.SubprocessError) as ex:
            self._print_error(str(ex))
            return False

    def _save_bench_cache(self, res: dict[str, Any]) -> Path:
        self._last_bench = res
        bp = resolve_user_home() / ".config/frieza/latest_bench.json"
        bp.parent.mkdir(parents=True, exist_ok=True)
        bp.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
        chown_to_invoking_user(bp)
        return bp

    def _load_latest_bench(self) -> dict[str, Any] | None:
        if self._last_bench is not None:
            return self._last_bench
        bp = resolve_user_home() / ".config/frieza/latest_bench.json"
        if bp.is_file():
            try:
                return json.loads(bp.read_text(encoding="utf-8"))
            except Exception:
                return None
        return None

    def _write_share_bundle(self, before: dict[str, Any], after: dict[str, Any], out_raw: str, title: str) -> None:
        diff = compute_diff(before, after)
        text_summary = format_share_text(diff)
        out_base = Path(out_raw).expanduser()
        if out_base.suffix.lower() in (".svg", ".png", ".txt", ".json"):
            out_base = out_base.with_suffix("")
        out_base.parent.mkdir(parents=True, exist_ok=True)
        svg_path = out_base.with_suffix(".svg")
        png_path = out_base.with_suffix(".png")
        txt_path = out_base.with_suffix(".txt")
        diff_path = out_base.with_name(f"{out_base.name}_diff.json")
        svg_path.write_text(render_svg_card(diff, title=title), encoding="utf-8")
        txt_path.write_text(text_summary + "\n", encoding="utf-8")
        diff_path.write_text(json.dumps(diff, indent=2) + "\n", encoding="utf-8")
        png_ok, png_msg = export_png(svg_path, png_path)
        card_lines = [
            f"SVG card  : {svg_path}",
            f"PNG card  : {png_path if png_ok else png_msg}",
            f"Text post : {txt_path}",
            f"Diff JSON : {diff_path}",
            f"GitHub    : {REPO_URL}",
            "",
            *text_summary.splitlines(),
        ]
        print(self.ui.banner_unlocked("Shareable Results Bundle Ready", card_lines, badge="SHARE"))

    def _switch_sudo_mode(self) -> None:
        from frieza.cli import _render_sudo_policy

        print(_render_sudo_policy(self.ui))
        print()
        choice = self._ask(f"Select policy [1] prompt  [2] none  [b] Keep ({self.sudo_mode}) [b]: ", default="b")
        if choice is None:
            return
        low = choice.lower()
        if low in ("1", "prompt"):
            self.sudo_mode = "prompt"
            print(self.ui.card("SUDO POLICY UPDATED", [f"Policy set to: {self.ui.pill('prompt', 'amber')}"], accent="cyan"))
        elif low in ("2", "none"):
            self.sudo_mode = "none"
            print(self.ui.card("SUDO POLICY UPDATED", [f"Policy set to: {self.ui.pill('none', 'green')} (never invokes sudo)"], accent="green"))

    def _maybe_prompt_baseline(self, probe: dict[str, Any]) -> None:
        from frieza.cli import _render_bench_result

        if self._baseline_prompted:
            return
        self._baseline_prompted = True
        sdir = snapshot_dir()
        if (sdir / "before.json").is_file():
            return
        done, total = _count_scored(probe)
        if done >= total:
            return
        busy_3090 = [g["index"] for g in (probe.get("gpus") or []) if g.get("is_3090") and (g.get("compute_apps") or [])]
        has_pt = _has_torch()
        lines = [
            "No 'before' snapshot found yet. Recording a baseline lets Frieza generate a measured before/after card later.",
        ]
        if not has_pt:
            lines.append(self.ui.c("muted", "PyTorch not detected in this Python: [s] Hardware-only snapshot works without PyTorch."))
        if busy_3090:
            lines.append(self.ui.c("amber", f"Note: GPU(s) {busy_3090} have active compute processes; PyTorch bench allocates VRAM."))
        print(self.ui.card("OPTIONAL BASELINE", lines, accent="cyan"))
        prompt = (
            "Baseline: [b] Quick bench + save 'before' (~30s, PyTorch, no sudo)  [s] Hardware-only snapshot  [Enter] Skip: "
            if has_pt
            else "Baseline: [s] Hardware-only snapshot (no PyTorch needed)  [Enter] Skip: "
        )
        ans = self._ask_choice(prompt, {"b", "s", ""}, default="")
        if not ans:
            print()
            return
        print()
        try:
            if ans == "b":
                if not has_pt:
                    print(self.ui.c("amber", "PyTorch is not installed in this Python; saving hardware-only snapshot instead."))
                    snap = capture_snapshot(probe, label="before")
                    saved = save_snapshot(snap, sdir / "before.json")
                    print(self.ui.card("BASELINE SAVED", [f"Saved hardware snapshot to {saved}"], accent="green"))
                else:
                    res = run_bench(auto_detect_3090_indices())
                    self._save_bench_cache(res)
                    print(_render_bench_result(self.ui, res))
                    snap = capture_snapshot(probe, bench_data=res, label="before")
                    saved = save_snapshot(snap, sdir / "before.json")
                    print(self.ui.card("BASELINE SAVED", [f"Saved measured baseline to {saved}"], accent="green"))
            elif ans == "s":
                snap = capture_snapshot(probe, label="before")
                saved = save_snapshot(snap, sdir / "before.json")
                print(self.ui.card("BASELINE SAVED", [f"Saved hardware snapshot to {saved}"], accent="green"))
        except (ValueError, RuntimeError, OSError, subprocess.SubprocessError) as ex:
            self._print_error(str(ex))
        print()

    def _interactive_soak_flow(self, manual_commands: list[str]) -> bool:
        from frieza.cli import _render_soak_result

        mode_raw = self._ask_choice(
            "Soak mode: [s] Standalone GPU load (PyTorch)  [e] Live OpenAI API server (vLLM/SGLang) [s]: ",
            {"s", "e"},
            default="s",
        )
        if mode_raw is None:
            return False
        standalone = mode_raw != "e"
        if standalone and not _has_torch():
            self._print_error(
                "PyTorch with CUDA is required for standalone soak (not installed in this Python). "
                "Use [e] Live OpenAI API mode or run from your vLLM/SGLang virtualenv."
            )
            return False
        ep_specs: list[str] = []
        if not standalone:
            ep_in = self._ask("Endpoint (name=http://host:port=model_id; /v1 suffix optional): ", default="")
            if not ep_in:
                return False
            ep_specs.append(ep_in)
        g_raw = self._ask("GPUs (comma-separated, blank for detected 3090s): ", default="")
        if g_raw is None:
            return False
        duration_s = self._ask_number(
            "Duration in seconds [1800] (< 1800s creates no boot-persistence receipt): ",
            default="1800",
            kind=int,
            min_val=1,
        )
        if duration_s is None:
            return False
        fg_raw = self._ask(
            "Enable --fan-guard progressive NVML fan curve (auto-restores on exit; skips 0-fan GPUs; requires sudo)? [y/N]: ",
            default="n",
        )
        if fg_raw is None:
            return False
        fan_guard = _is_yes(fg_raw)
        gpus = parse_gpu_list(g_raw) or auto_detect_3090_indices()
        eps = [parse_endpoint(s) for s in ep_specs]
        preview_lines = [
            f"GPUs      : {list(gpus)}",
            f"Duration  : {duration_s}s" + (" (no boot receipt < 1800s)" if duration_s < 1800 else " (boot-persistence eligible)"),
            f"Mode      : {'standalone' if standalone else 'live OpenAI API'}",
            f"Fan guard : {fan_guard}",
        ]
        if eps:
            preview_lines.append(f"Endpoints : {', '.join(e['name'] for e in eps)}")
        if fan_guard and not self.is_root_fn():
            cli_args = ["soak", "--duration", str(duration_s), "--fan-guard"]
            if standalone:
                cli_args.append("--standalone")
            if g_raw:
                cli_args.extend(["--gpus", g_raw])
            for es in ep_specs:
                cli_args.extend(["--endpoint", es])
            return self._handle_sudo_step("SOAK (--FAN-GUARD)", preview_lines, cli_args, manual_commands, preserve_python=standalone)
        print(self.ui.card("SOAK PREVIEW", preview_lines, accent="cyan"))
        confirm = self._ask("\nStart thermal soak now? [y/N]: ", default="n")
        if not _is_yes(confirm):
            return False
        res = run_soak(
            gpu_ids=gpus,
            duration_s=duration_s,
            endpoints=eps,
            standalone=standalone,
            gddr6x_bin=self.gddr6x_bin,
            fan_guard=fan_guard,
        )
        self._last_soak = res
        print(_render_soak_result(self.ui, res))
        return True

    def _run_batch(self, selected: list[WizardItem], probe: dict[str, Any], label: str) -> dict[str, Any]:
        from frieza.cli import _render_bench_result

        ui = self.ui
        before_done, before_total = _count_scored(probe)
        changed = 0
        applied_ids: list[str] = []
        manual_commands: list[str] = []
        for idx, it in enumerate(selected, start=1):
            print(
                ui.card(
                    f"{label.upper()} {idx}/{len(selected)}: {it.title.upper()}",
                    [
                        f"{ui.status_pill(it.status)}  {ui.bold(it.title)}",
                        f"What   : {it.what}",
                        f"{ui.c('green', 'Impact :')} {it.impact}",
                    ],
                    accent="border",
                )
            )
            print()
            if self._run_item(it, probe, manual_commands):
                changed += 1
                applied_ids.append(it.item_id)
            print()
        if changed > 0:
            probe = self._probe()
            after_done, after_total = _count_scored(probe)
            reboot_needed = any(iid in ("kernel_flags", "rebar") for iid in applied_ids)
            prog_lines = [
                f"Applied: +{changed}  |  Readiness Score: {before_done}/{before_total} -> {after_done}/{after_total}",
                ui.progress_bar(after_done, after_total, bar_width=24),
            ]
            if reboot_needed:
                prog_lines.append("Reboot required before benchmarking to activate kernel/BAR1 changes. After reboot, run: ./frieza bench")
            else:
                prog_lines.append("Measure actual before/after gains: run Bench & Share (menu [7] / [8] or prompt below).")
            print(ui.banner_unlocked(f"{label} Complete ({changed} change{'s' if changed != 1 else ''} applied)", prog_lines, badge="PROGRESS"))
            print()
            if not reboot_needed:
                busy_3090 = [g["index"] for g in (probe.get("gpus") or []) if g.get("is_3090") and (g.get("compute_apps") or [])]
                if busy_3090:
                    print(ui.c("amber", f"Note: GPU(s) {busy_3090} have active compute processes; standalone bench/soak allocates VRAM."))
                post = self._ask_choice(
                    "Next: [b] Re-bench + save 'after' + share bundle  [s] Thermal stability soak  [Enter] Done: ",
                    {"b", "s", ""},
                    default="",
                )
                if post:
                    print()
                    try:
                        if post == "b":
                            if not _has_torch():
                                print(ui.c("amber", "PyTorch not detected; run from your vLLM/SGLang venv or use menu [8] for a hardware-only card."))
                            else:
                                res = run_bench(auto_detect_3090_indices())
                                self._save_bench_cache(res)
                                print(_render_bench_result(ui, res))
                                after_snap = capture_snapshot(probe, bench_data=res, label="after")
                                sdir = snapshot_dir()
                                save_snapshot(after_snap, sdir / "after.json")
                                before_p = sdir / "before.json"
                                before_snap = load_snapshot(before_p) if before_p.is_file() else stock_reference_baseline(after_snap)
                                self._write_share_bundle(before_snap, after_snap, "./frieza-results", "RTX 3090 Optimization Results")
                        elif post == "s":
                            self._interactive_soak_flow(manual_commands)
                    except (ValueError, RuntimeError, OSError, subprocess.SubprocessError) as ex:
                        self._print_error(str(ex))
                    print()
        if manual_commands:
            self._print_manual_commands(manual_commands)
            print()
        return probe

    def run_wizard(self, from_menu: bool = False) -> int:
        ui = self.ui
        probe = self._probe()
        self._maybe_prompt_baseline(probe)
        back_label = "Back to main menu" if from_menu else "Exit wizard"
        while True:
            items, active = build_wizard_items(probe)
            all_opts = probe.get("optimizations") or []
            pending_reboot = [o for o in all_opts if o.get("status") == "PENDING_REBOOT"]
            unsupported = [o for o in all_opts if o.get("status") == "UNSUPPORTED_DRIVER"]
            done, total = _count_scored(probe)
            mode_tone = "green" if self.sudo_mode == "none" else "amber"
            numbered = list(enumerate(items, start=1))
            pill_col = max((visible_len(ui.status_pill(it.status)) for it in items), default=13) + 2
            sum_indent = " " * (4 + pill_col)
            sudo_part = (
                f"   {ui.c('muted', 'Privilege: root')}"
                if self.is_root_fn()
                else (
                    f"   {ui.c('muted', 'Sudo policy:')} {ui.pill(self.sudo_mode, mode_tone)} "
                    f"{ui.c('muted', f'({_sudo_mode_desc(self.sudo_mode)})')}"
                )
            )

            header_lines = [
                f"{ui.c('muted', 'Readiness')}  {ui.progress_bar(done, total, bar_width=24)}{sudo_part}",
            ]
            if not items:
                header_lines.append("")
                header_lines.append(ui.c("green", f"{ui.g.check} All core optimizations and host checks are active."))
            else:
                for grp_key, grp_title in _GROUP_HEADERS:
                    grp_items = [(i, it) for i, it in numbered if it.group == grp_key]
                    if not grp_items:
                        continue
                    header_lines.append("")
                    header_lines.append(ui.c("cyan", grp_title))
                    for idx, it in grp_items:
                        pill = ui.status_pill(it.status)
                        pad = " " * max(1, pill_col - visible_len(pill))
                        num = ui.bold(f"{idx:>2}")
                        header_lines.append(f"{num}  {pill}{pad}{ui.bold(it.title)}")
                        header_lines.append(f"{sum_indent}{ui.c('muted', 'What   : ' + it.what)}")
                        header_lines.append(f"{sum_indent}{ui.c('green', 'Impact :')} {it.impact}")
            if active:
                header_lines.append("")
                names = ", ".join(o["title"] for o in active)
                header_lines.append(f"{ui.pill(f'{ui.g.check} ACTIVE', 'green')}  {ui.c('muted', names)}")
            if pending_reboot:
                header_lines.append("")
                pnames = ", ".join(o["title"] for o in pending_reboot)
                header_lines.append(f"{ui.pill(f'{ui.g.refresh} PENDING REBOOT', 'cyan')}  {ui.c('muted', pnames)}")
            if unsupported:
                header_lines.append("")
                unames = "; ".join(f"{o['title']} ({o['summary']})" for o in unsupported)
                header_lines.append(f"{ui.pill('DRV >= 595.45', 'muted')}  {ui.c('muted', unames)}")
            if (probe.get("host_audit") or {}).get("memlock_relogin_needed"):
                header_lines.append("")
                header_lines.append(
                    ui.c(
                        "muted",
                        "Note: memlock=unlimited is configured in /etc/security/limits.d/; open a new SSH/login session for your shell to pick it up.",
                    )
                )
            header_lines.append("")
            header_lines.append(
                ui.c(
                    "muted",
                    "Typical RTX 3090 ranges shown; type ?<N> for full details/undo, or measure actual gains with Bench & Share.",
                )
            )

            no_sudo_batch = [(i, it) for i, it in numbered if it.group == "no_sudo"]
            core_sudo_batch = [(i, it) for i, it in numbered if it.group in ("no_sudo", "core_sudo")]
            all_batch = [(i, it) for i, it in numbered if it.group in ("no_sudo", "core_sudo", "host_advisory", "optional_sudo", "optional")]

            action_lines: list[str] = []
            valid_keys: list[str] = []
            if no_sudo_batch:
                r_ns = _format_item_ranges([i for i, _ in no_sudo_batch])
                action_lines.append(f"{ui.bold('n')}    Apply no-sudo items only (items: {r_ns})")
                valid_keys.append("n")
            if core_sudo_batch:
                r_cs = _format_item_ranges([i for i, _ in core_sudo_batch])
                action_lines.append(f"{ui.bold('c')}    Apply core optimizations: no-sudo + sudo (items: {r_cs})")
                valid_keys.append("c")
            if all_batch:
                r_all = _format_item_ranges([i for i, _ in all_batch])
                action_lines.append(f"{ui.bold('a')}    Apply all actionable items incl. advisories & optional (items: {r_all})")
                valid_keys.append("a")
            if items:
                item_label = "1" if len(items) == 1 else f"1-{len(items)}"
                lbl_pad = " " * max(1, 5 - len(item_label))
                action_lines.append(f"{ui.bold(item_label)}{lbl_pad}Run a single item by number (or ?N for full What/Notes/Undo)")
                valid_keys.append(item_label)
                valid_keys.append("?N")
            if not self.is_root_fn():
                action_lines.append(f"{ui.bold('s')}    Change sudo policy (prompt = ask / none = print-only)")
                valid_keys.append("s")
            action_lines.append(f"{ui.bold('d')}    Refresh scan   {ui.c('muted', '|')}   {ui.bold('b')}  {back_label}")
            valid_keys.extend(["d", "b"])

            print(ui.hero("Guided Optimizer Wizard", "Preview, apply zero-sudo changes in-process, or run/copy sudo commands", meta_right=f"v{__version__}"))
            print()
            print(ui.card("OPTIMIZATION STEPS", header_lines, accent="cyan"))
            print()
            print(ui.card("WIZARD ACTIONS", action_lines, accent="border"))

            prompt = f"\nSelect action [{', '.join(valid_keys)}]: "
            raw = self._ask(prompt, default="")
            if raw is None:
                return 0
            low = raw.lower()
            print()
            if low == "":
                continue
            if low in ("b", "back", "q", "quit"):
                return 0
            if low in ("d", "refresh"):
                probe = self._probe()
                continue
            if low == "s" and not self.is_root_fn():
                self._switch_sudo_mode()
                self._pause()
                print()
                continue
            if low.startswith("?") and low[1:].isdigit():
                num = int(low[1:])
                if 1 <= num <= len(items):
                    sel = items[num - 1]
                    print(ui.card(f"DETAILS FOR ITEM {num}: {sel.title.upper()}", _detailed_explain(sel), accent="cyan"))
                    self._pause()
                    print()
                    continue
            if low == "n" and no_sudo_batch:
                probe = self._run_batch([it for _, it in no_sudo_batch], probe, "No-Sudo Pass")
                continue
            if low == "c" and core_sudo_batch:
                probe = self._run_batch([it for _, it in core_sudo_batch], probe, "Core Pass")
                continue
            if low == "a" and all_batch:
                probe = self._run_batch([it for _, it in all_batch], probe, "Full Pass")
                continue
            if low.isdigit():
                num = int(low)
                if 1 <= num <= len(items):
                    sel = items[num - 1]
                    print(
                        ui.card(
                            f"ITEM {num}: {sel.title.upper()}",
                            [
                                f"{ui.status_pill(sel.status)}  {ui.bold(sel.title)}",
                                f"What   : {sel.what}",
                                f"{ui.c('green', 'Impact :')} {sel.impact}",
                            ],
                            accent="border",
                        )
                    )
                    print()
                    manual_commands = []
                    applied = self._run_item(sel, probe, manual_commands)
                    if manual_commands:
                        print()
                        self._print_manual_commands(manual_commands)
                        self._pause()
                    elif sel.group == "upstream_manual":
                        self._pause()
                    if applied:
                        probe = self._probe()
                    print()
                    continue
            print(ui.c("amber", "Unrecognized selection."))
            print()

    def _submenu_profile(self) -> None:
        from frieza.cli import _render_profile_status

        while True:
            mg = auto_detect_3090_indices()
            if not mg:
                print(self.ui.card("GPU PROFILE STATUS", ["No RTX 3090 GPUs detected on this host."], accent="amber"))
            else:
                print(_render_profile_status(self.ui, collect_profile_status(mg, (), gddr6x_bin=self.gddr6x_bin)))
            ans = self._ask("\nProfile: [a] Apply profile  [l] List profiles  [b] Back [b]: ", default="b")
            if ans is None:
                return
            low = ans.lower()
            print()
            if low in ("b", "back"):
                return
            if low == "l":
                p0 = detect_p0_active()
                profs = build_profiles(p0)
                lines = [f"{self.ui.bold(k)}{' ' * max(2, 10 - len(k))}{v.description}" for k, v in profs.items()]
                print(self.ui.card("AVAILABLE PROFILES", lines, subtitle="P0 mode" if p0 else "P2 legacy"))
                self._pause()
            elif low == "a":
                manual_commands: list[str] = []
                try:
                    self._interactive_profile_apply(manual_commands)
                except (ValueError, PermissionError, RuntimeError, FileNotFoundError, OSError, subprocess.SubprocessError) as ex:
                    self._print_error(str(ex))
                if manual_commands:
                    print()
                    self._print_manual_commands(manual_commands)
                self._pause()
            else:
                print(self.ui.c("amber", "Unrecognized selection."))

    def _submenu_comm(self) -> None:
        from frieza.cli import _render_comm_info

        while True:
            print(_render_comm_info(self.ui))
            ans = self._ask("\nCommunicator: [i] Install (no sudo)  [u] Revert (no sudo)  [b] Back [b]: ", default="b")
            if ans is None:
                return
            low = ans.lower()
            print()
            if low in ("b", "back"):
                return
            if low in ("i", "u"):
                try:
                    self._interactive_comm_flow(action="install" if low == "i" else "revert")
                except (ValueError, PermissionError, RuntimeError, FileNotFoundError, OSError, subprocess.SubprocessError) as ex:
                    self._print_error(str(ex))
                self._pause()
            else:
                print(self.ui.c("amber", "Unrecognized selection."))

    def _submenu_env_docker(self) -> None:
        from frieza.cli import _render_docker_args, _render_env_profile, build_docker_args, build_env_profile

        eng_raw = self._ask("Engine [vllm/sglang/llama.cpp/exllamav3] [vllm]: ", default="vllm")
        if eng_raw is None:
            return
        engine = eng_raw.lower()
        if engine not in ("vllm", "sglang", "llama.cpp", "exllamav3"):
            self._print_error(f"Unsupported engine '{engine}'.")
            return
        tp_raw = self._ask("Tensor-parallel size (blank for auto): ", default="")
        if tp_raw is None:
            return
        tp: int | None = None
        if tp_raw:
            if not tp_raw.isdigit() or int(tp_raw) < 1:
                self._print_error("TP size must be a positive integer.")
                return
            tp = int(tp_raw)
        probe = self._probe()
        print()
        print(_render_env_profile(self.ui, build_env_profile(engine, probe, tp=tp)))
        print()
        print(_render_docker_args(self.ui, build_docker_args(probe, tp=tp, engine=engine)))
        self._pause()

    def _submenu_bench_tune_soak(self) -> None:
        from frieza.cli import _render_bench_result

        while True:
            lines = [
                "1  Bench (~30s, PyTorch, no sudo): BF16/FP16 TFLOPS, GDDR6X BW, P2P (saves latest_bench.json)",
                "2  Tune (sudo + PyTorch + idle GPUs): per-card V/F & GDDR6X OC binning",
                "3  Soak (30-min default): thermal stability certifier (live API or standalone PyTorch)",
                "4  Tune NCCL (no sudo + PyTorch, 2+ GPUs): Ring vs Tree AllReduce graph auto-tuner",
                "b  Back",
            ]
            print(self.ui.card("BENCHMARK, TUNE & SOAK", lines, accent="cyan"))
            ans = self._ask("\nSelect [1-4, b] [b]: ", default="b")
            if ans is None:
                return
            low = ans.lower()
            print()
            if low in ("b", "back"):
                return
            try:
                if low == "1":
                    if not _has_torch():
                        self._print_error("PyTorch with CUDA is required for `frieza bench`. Activate your vLLM/SGLang venv or run `pip install -e .[gpu]`.")
                    else:
                        g_raw = self._ask("GPUs (comma-separated, blank for auto): ", default="")
                        if g_raw is not None:
                            res = run_bench(parse_gpu_list(g_raw) or auto_detect_3090_indices())
                            saved = self._save_bench_cache(res)
                            print(_render_bench_result(self.ui, res))
                            print(self.ui.c("muted", f"  Saved bench JSON for snapshots: {saved}"))
                    self._pause()
                elif low == "2":
                    manual_commands: list[str] = []
                    self._run_tune_flow(manual_commands)
                    if manual_commands:
                        print()
                        self._print_manual_commands(manual_commands)
                    self._pause()
                elif low == "3":
                    manual_commands = []
                    self._interactive_soak_flow(manual_commands)
                    if manual_commands:
                        print()
                        self._print_manual_commands(manual_commands)
                    self._pause()
                elif low == "4":
                    self._interactive_tune_nccl_flow()
                    self._pause()
                else:
                    print(self.ui.c("amber", "Unrecognized selection."))
            except (ValueError, PermissionError, RuntimeError, FileNotFoundError, OSError, subprocess.SubprocessError) as ex:
                self._print_error(str(ex))
                self._pause()

    def _submenu_snapshot_share(self) -> None:
        while True:
            sdir = snapshot_dir()
            existing: list[Path] = []
            if sdir.exists():
                existing = sorted(sdir.glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True)
            latest_bench = self._load_latest_bench()
            bench_ts = str((latest_bench or {}).get("timestamp_utc") or "unknown time")
            lines = [
                "1  Save 'before' data snapshot (.json)",
                "2  Save 'after' data snapshot (.json)",
                "3  Generate shareable results bundle (.svg + .png + .txt + _diff.json)",
                "b  Back",
                "",
                self.ui.c("muted", "Snapshots (.json) are privacy-sanitized comparison inputs; option 3 creates the image & post text."),
            ]
            if latest_bench:
                lines.append(self.ui.c("green", f"Cached bench results available ({bench_ts}); you will be asked before attaching."))
            if existing:
                lines.append("")
                lines.append(self.ui.c("muted", f"Recent snapshots in {sdir}:"))
                lines.extend(f"  {self.ui.c('muted', p.name)}" for p in existing[:5])
            print(self.ui.card("SNAPSHOTS & SHAREABLE BUNDLE", lines, accent="cyan"))
            ans = self._ask("\nSelect [1-3, b] [b]: ", default="b")
            if ans is None:
                return
            low = ans.lower()
            print()
            if low in ("b", "back"):
                return
            try:
                if low in ("1", "2"):
                    lbl = "before" if low == "1" else "after"
                    out_p = sdir / f"{lbl}.json"
                    if out_p.is_file():
                        ov = self._ask(f"Overwrite existing {out_p.name}? [y/N]: ", default="n")
                        if not _is_yes(ov):
                            continue
                    use_bench = None
                    if latest_bench:
                        ab = self._ask(f"Attach cached bench from {bench_ts}? [Y/n]: ", default="y")
                        if _is_yes(ab):
                            use_bench = latest_bench
                    tok_s = self._ask_number("Optional measured LLM decode tok/s (blank to skip): ", default="", kind=float, min_val=0.0)
                    tok_lbl = ""
                    if tok_s is not None:
                        tok_lbl = self._ask("Label for tok/s (e.g. model name): ", default="") or ""
                    snap = capture_snapshot(
                        self._probe(),
                        bench_data=use_bench,
                        label=lbl,
                        soak_data=self._last_soak,
                        tok_s=tok_s,
                        tok_s_label=tok_lbl,
                    )
                    saved = save_snapshot(snap, out_p)
                    print(
                        self.ui.banner_unlocked(
                            f"'{lbl}' Snapshot Saved",
                            [
                                f"File: {saved}",
                                f"Includes bench: {'yes' if use_bench else 'no'}  |  Includes soak: {'yes' if self._last_soak else 'no'}  |  Includes repo_url: yes",
                                "Contains zero hostnames, IPs, usernames, or local paths.",
                            ],
                            badge="SAVED",
                        )
                    )
                    self._pause()
                elif low == "3":
                    def_before = next((str(p) for p in existing if "before" in p.name.lower()), "stock")
                    def_after = next((str(p) for p in existing if "after" in p.name.lower()), "live")
                    b_raw = self._ask(f"Before snapshot (path, filename, or 'stock') [{def_before}]: ", default=def_before)
                    if b_raw is None:
                        return
                    a_raw = self._ask(f"After snapshot (path, filename, or 'live') [{def_after}]: ", default=def_after)
                    if a_raw is None:
                        return
                    title_raw = self._ask("Card headline [RTX 3090 Optimization Results]: ", default="RTX 3090 Optimization Results")
                    if title_raw is None:
                        return
                    out_raw = self._ask("Output base path [./frieza-results]: ", default="./frieza-results")
                    if out_raw is None:
                        return
                    if a_raw.lower() in ("live", ""):
                        use_bench = None
                        if latest_bench:
                            ab = self._ask(f"Attach cached bench from {bench_ts}? [Y/n]: ", default="y")
                            if _is_yes(ab):
                                use_bench = latest_bench
                        after = capture_snapshot(self._probe(), bench_data=use_bench, label="after", soak_data=self._last_soak)
                    else:
                        after = load_snapshot(a_raw)
                    before = stock_reference_baseline(after) if b_raw.lower() in ("stock", "") else load_snapshot(b_raw)
                    self._write_share_bundle(before, after, out_raw, title_raw)
                    self._pause()
                else:
                    print(self.ui.c("amber", "Unrecognized selection."))
            except (ValueError, PermissionError, RuntimeError, FileNotFoundError, OSError, subprocess.SubprocessError) as ex:
                self._print_error(str(ex))
                self._pause()

    def run_menu(self) -> int:
        from frieza.cli import _check_update, _render_doctor, _render_plan, _render_vbios

        ui = self.ui
        while True:
            is_r = self.is_root_fn()
            priv = "root" if is_r else "user"
            meta = f"v{__version__} {ui.g.dot} {priv}" if is_r else f"v{__version__} {ui.g.dot} sudo policy: {self.sudo_mode} {ui.g.dot} {priv}"
            print(ui.hero("RTX 3090 Optimization Suite", "Interactive console & guided optimizer", meta_right=meta))
            print()
            options = [
                f"{ui.bold('1')}  Guided optimizer wizard (scan, preview & apply step-by-step)",
                f"{ui.bold('2')}  Hardware scan & optimization status (frieza doctor)",
                f"{ui.bold('3')}  Read-only action plan by privilege tier (frieza plan)",
                f"{ui.bold('4')}  GPU undervolt/power profile & live VRAM temps (status / apply / list)",
                f"{ui.bold('5')}  Multi-GPU communicators for vLLM & SGLang (2+ GPUs; auto-detect)",
                f"{ui.bold('6')}  Engine env vars & Docker flags (vLLM / SGLang / llama.cpp / ExLlamaV3)",
                f"{ui.bold('7')}  Bench, V/F tune & 30-min soak (PyTorch required for bench/tune/standalone)",
                f"{ui.bold('8')}  Snapshot & shareable bundle (.svg / .png / .txt / _diff.json)",
                f"{ui.bold('9')}  Read-only VBIOS & BIOS checklist (for ReBAR / 256 MiB BAR1)",
            ]
            valid_hint = "1-9, u, q" if is_r else "1-9, s, u, q"
            if not is_r:
                options.append(f"{ui.bold('s')}  Change sudo policy [current: {self.sudo_mode} - {_sudo_mode_desc(self.sudo_mode)}]")
            options.append(f"{ui.bold('u')}  Check for updates (GitHub Releases)")
            options.append(f"{ui.bold('q')}  Quit")
            print(ui.card("MENU", options, accent="border"))
            choice = self._ask(f"\nSelect option [{valid_hint}]: ", default="")
            if choice is None:
                return 0
            low = choice.lower()
            print()
            if low in ("q", "quit", "exit"):
                return 0
            if low == "1":
                self.run_wizard(from_menu=True)
            elif low == "2":
                print(_render_doctor(ui, self._probe()))
                self._pause()
            elif low == "3":
                print(_render_plan(ui, self._probe()))
                self._pause()
            elif low == "4":
                self._submenu_profile()
            elif low == "5":
                self._submenu_comm()
            elif low == "6":
                self._submenu_env_docker()
            elif low == "7":
                self._submenu_bench_tune_soak()
            elif low == "8":
                self._submenu_snapshot_share()
            elif low == "9":
                print(_render_vbios(ui, build_vbios_guide(self._probe())))
                self._pause()
            elif low == "s" and not is_r:
                self._switch_sudo_mode()
                self._pause()
            elif low == "u":
                _check_update(as_json=False)
                self._pause()
            else:
                print(ui.c("amber", "Unrecognized selection."))
            print()


def run_interactive_menu(
    ui: UI,
    sudo_mode: str = "prompt",
    gddr6x_bin: str = "",
    no_color: bool = False,
    ascii_only: bool = False,
) -> int:
    return WizardSession(
        ui,
        sudo_mode=sudo_mode,
        gddr6x_bin=gddr6x_bin,
        no_color=no_color,
        ascii_only=ascii_only,
    ).run_menu()


def run_guided_wizard(
    ui: UI,
    sudo_mode: str = "prompt",
    gddr6x_bin: str = "",
    no_color: bool = False,
    ascii_only: bool = False,
) -> int:
    return WizardSession(
        ui,
        sudo_mode=sudo_mode,
        gddr6x_bin=gddr6x_bin,
        no_color=no_color,
        ascii_only=ascii_only,
    ).run_wizard()
