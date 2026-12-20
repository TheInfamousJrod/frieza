"""Interactive menu and guided optimization wizard for Frieza."""
from __future__ import annotations

from dataclasses import dataclass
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
from frieza.nvml import NVMLClient
from frieza.probe import detect_humming_version, detect_inference_engines, run_probe
from frieza.profiles import (
    apply_group,
    auto_detect_3090_indices,
    build_profiles,
    check_preapply_safety,
    collect_profile_status,
    detect_p0_active,
    parse_gpu_list,
    resolve_specs,
    validate_spec,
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
from frieza.thermals import is_root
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
    ("upstream_manual", "UPSTREAM & MANUAL GUIDES (print-only, never auto-executed)"),
    ("optional", "OPTIONAL ENGINE HOOKS (no sudo, requires vLLM or SGLang path)"),
)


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
    if mode == "scoped":
        return "12h scoped sudoers / asks before sudo"
    return "asks before running sudo"


def resolve_frieza_invocation(argv0: str | None = None) -> tuple[list[str], str]:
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
                if is_exec and cwd_cand == resolved:
                    display_cmd = f"./{resolved.name}"
                else:
                    found = shutil.which(resolved.name)
                    if found and Path(found).resolve() == resolved:
                        display_cmd = resolved.name
                    else:
                        display_cmd = str(resolved)
                return exec_argv, display_cmd
    return [sys.executable, "-m", "frieza.cli"], "frieza"


def _describe_item(opt_id: str, status: str, summary: str, acs_count: int = 0) -> tuple[str, str]:
    s_clean = summary.rstrip(".")
    if opt_id == "p0_unlock":
        return (
            "Writes a user-level ~/.nv rule (0x166c5e=0) so CUDA stops downclocking memory from P0 (9,751 MHz) to P2 (9,501 MHz).",
            "~+2-3% GDDR6X bandwidth (+20-25 GB/s per card) and ~+1-3% memory-bound decode tok/s (lowers safe OC offset cap by 500 MHz).",
        )
    if opt_id == "p0_unlock_system":
        return (
            "Writes the same P0 memory lock to /etc/nvidia/nvidia-application-profiles-rc so Docker containers can bind-mount it (:ro).",
            "Brings the ~+2-3% GDDR6X bandwidth and ~+1-3% decode gain into containerized vLLM and SGLang workloads.",
        )
    if opt_id == "cpu_governor":
        return (
            f"Sets Linux CPU frequency governor and EPP to performance mode ({s_clean}).",
            "Cuts host kernel-launch jitter and lowers small-batch token latency (TTFT/ITL), especially during speculative decoding.",
        )
    if opt_id == "vf_profile":
        return (
            "Applies a clock-capped V/F undervolt, P0-safe GDDR6X memory offset, and power cap across your RTX 3090s.",
            "Raises memory bandwidth (+5-15% depending on silicon binning) while cutting power draw (20-100 W/card) and VRAM junction temps.",
        )
    if opt_id == "kernel_flags":
        return (
            f"Updates bootloader kernel flags with iommu=pt and pcie_aspm=off (+ pci=realloc=on on 4+ GPUs). ({s_clean})",
            "Removes IOMMU translation overhead and PCIe link-sleep stalls, boosting host-GPU DMA throughput and multi-GPU BAR1 stability.",
        )
    if opt_id == "rebar" and status == "ELIGIBLE_REBOOT_REQUIRED":
        return (
            "Writes NVreg_EnableResizableBar=1 to /etc/modprobe.d/ so Linux exposes the full 32 GiB BAR1 aperture after reboot.",
            "Required for hang-free BAR1 PCIe P2P across RTX 3090s and eliminates 256 MiB aperture bottlenecks on peer transfers.",
        )
    if opt_id == "rebar":
        return (
            "Checks GPU Subsystem IDs and VBIOS versions for OEM Resizable BAR1 support (requires BIOS Above 4G + Re-Size BAR).",
            "Expands BAR1 from 256 MiB to 32 GiB per card to unlock safe multi-GPU BAR1 PCIe P2P (read-only checklist, never flashes VBIOS).",
        )
    if opt_id == "persistence_mode":
        return (
            f"Enables NVIDIA persistence mode (-pm 1 + optional systemd drop-in) so the driver stays loaded when idle ({s_clean}).",
            "Prevents clock offsets, power limits, and fan settings from resetting between runs and removes cold-start driver init delay.",
        )
    if opt_id == "shm_hugepages":
        return (
            f"Remounts /dev/shm with 2 MiB transparent hugepages (huge=within_size) and sets RLIMIT_MEMLOCK to unlimited ({s_clean}).",
            "Cuts TLB misses on pinned shared-memory/UVA IPC buffers and prevents memory-lock failures on multi-GPU tensor parallelism.",
        )
    if opt_id == "pcie_acs":
        return (
            f"Disables PCIe Access Control Services (ACS) redirect bits on {acs_count} detected bridge port(s) so peer traffic stays direct.",
            "Avoids CPU root-complex hairpinning during GPU-to-GPU transfers, improving multi-GPU PCIe P2P bandwidth and latency.",
        )
    if opt_id == "tensor_unlock":
        return (
            "Prints the upstream Zagitta/gpu-unlock DKMS build guide to lift consumer Ampere's FP32-accumulated BF16/FP16 Tensor Core cap.",
            "Up to ~2x BF16/FP16-acc32 compute (71 -> ~142 TFLOPS per 3090), sharply accelerating prompt prefill (TTFT) and compute-heavy batching.",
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
            f"Installs reversible custom AllReduce/AllGather communicators into your vLLM or SGLang package ({s_clean}).",
            "~1.1x-3.3x lower small/medium AllReduce micro-latency vs stock NCCL (speeds up multi-GPU decode tok/s on NVLink4 and bridgeless PCIe).",
        )
    return (summary, "Improves RTX 3090 inference performance or stability.")


def build_wizard_items(probe: dict[str, Any]) -> tuple[list[WizardItem], list[dict[str, Any]]]:
    """Build ordered actionable wizard items and active items from a probe dict."""
    opts = probe.get("optimizations") or []
    active = [o for o in opts if o.get("status") == "ALREADY_ACTIVE"]
    by_id = {o["id"]: o for o in opts if o.get("status") != "ALREADY_ACTIVE"}
    p0_info = probe.get("p0_profile") or {}
    ha = probe.get("host_audit") or {}

    items: list[WizardItem] = []

    def _add_opt(opt_id: str, tier: str, group: str) -> None:
        o = by_id.get(opt_id)
        if not o:
            return
        what, impact = _describe_item(opt_id, o["status"], o["summary"])
        items.append(
            WizardItem(
                item_id=opt_id,
                title=o["title"],
                status=o["status"],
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
    if not p0_info.get("system_active"):
        sys_status = "ELIGIBLE_RUNTIME_SUDO" if not p0_info.get("active") else "OPTIONAL_ENGINE"
        sys_sum = "Writes /etc/nvidia/nvidia-application-profiles-rc so Docker containers can bind-mount P0."
        what, impact = _describe_item("p0_unlock_system", sys_status, sys_sum)
        items.append(
            WizardItem(
                item_id="p0_unlock_system",
                title="CUDA P0 Memory Lock (System / Docker)",
                status=sys_status,
                tier="sudo_runtime",
                group="core_sudo",
                summary=sys_sum,
                command_hint="frieza apply p0-unlock --system --yes",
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
        what, impact = _describe_item("persistence_mode", "HOST_FIX_SUDO", pm_sum)
        items.append(
            WizardItem(
                item_id="persistence_mode",
                title="GPU Persistence Mode",
                status="HOST_FIX_SUDO",
                tier="sudo_runtime",
                group="host_advisory",
                summary=pm_sum,
                command_hint="frieza apply persistence-mode --yes",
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
        what, impact = _describe_item("shm_hugepages", "HOST_FIX_SUDO", shm_sum)
        items.append(
            WizardItem(
                item_id="shm_hugepages",
                title="/dev/shm Hugepages & Memlock",
                status="HOST_FIX_SUDO",
                tier="sudo_runtime",
                group="host_advisory",
                summary=shm_sum,
                command_hint="frieza apply shm-hugepages --yes",
                what=what,
                impact=impact,
            )
        )

    acs_ports = ha.get("acs_enabled_ports") or []
    if acs_ports:
        acs_sum = f"{len(acs_ports)} PCIe bridge port(s) report ACS enabled; disabling can improve P2P routing."
        what, impact = _describe_item("pcie_acs", "HOST_FIX_REBOOT", acs_sum, acs_count=len(acs_ports))
        items.append(
            WizardItem(
                item_id="pcie_acs",
                title="PCIe ACS Disable",
                status="HOST_FIX_REBOOT",
                tier="sudo_reboot",
                group="host_advisory",
                summary=acs_sum,
                command_hint="frieza apply pcie-acs --yes",
                what=what,
                impact=impact,
            )
        )

    # 4. External upstream builds & manual steps (print-only)
    p2p_o = by_id.get("p2p_driver")
    if p2p_o:
        p2p_tier = "manual" if p2p_o.get("status") == "WARNING_SMALL_BAR1_HANG_RISK" else "upstream"
        _add_opt("p2p_driver", p2p_tier, "upstream_manual")
    _add_opt("tensor_unlock", "upstream", "upstream_manual")
    if rebar_o and rebar_o.get("status") == "MANUAL_BIOS_OR_VBIOS":
        _add_opt("rebar", "manual", "upstream_manual")
    _add_opt("bios_checklist", "manual", "upstream_manual")

    # 5. Optional zero-sudo engine communicator
    _add_opt("comm_patch", "optional_comm", "optional")

    return items, active


def _count_scored(probe: dict[str, Any]) -> tuple[int, int]:
    scored = [o for o in (probe.get("optimizations") or []) if o.get("status") != "OPTIONAL_ENGINE"]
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
    ) -> None:
        self.ui = ui
        self.sudo_mode = sudo_mode if sudo_mode in ("none", "prompt", "scoped") else "prompt"
        self.gddr6x_bin = gddr6x_bin
        self.no_color = no_color
        self.ascii_only = ascii_only
        self.argv0 = argv0
        self.input_fn = input_fn
        self.runner_fn = runner_fn
        self.probe_fn = probe_fn
        self.is_root_fn = is_root_fn
        self.detect_engines_fn = detect_engines_fn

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

    def _format_cli_cmd(self, cli_args: list[str], use_sudo: bool) -> tuple[list[str], str]:
        exec_argv, display_bin = resolve_frieza_invocation(self.argv0)
        forwarded: list[str] = []
        if self.no_color:
            forwarded.append("--no-color")
        if self.ascii_only:
            forwarded.append("--ascii")
        if self.gddr6x_bin:
            forwarded.extend(["--gddr6x-bin", self.gddr6x_bin])
        exec_cmd = (["sudo"] if use_sudo else []) + exec_argv + forwarded + cli_args
        display_str = shlex.join((["sudo"] if use_sudo else []) + [display_bin, *cli_args])
        return exec_cmd, display_str

    def _print_error(self, msg: str) -> None:
        print(self.ui.card("ERROR", [self.ui.c("red", msg)], accent="red"))

    def _handle_sudo_step(
        self,
        title: str,
        preview_lines: list[str],
        cli_args: list[str],
        manual_commands: list[str],
        direct_fn: Callable[[], None] | None = None,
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

        exec_cmd, display_str = self._format_cli_cmd(cli_args, use_sudo=True)
        print(f"\n  {self.ui.c('cyan', self.ui.g.arrow)} {display_str}")
        if self.sudo_mode == "none":
            print(f"  {self.ui.c('muted', 'Zero-sudo mode active: Frieza will not invoke sudo. Copy the command above to run manually.')}")
            self._record_manual(manual_commands, display_str)
            return False

        choice = self._ask("\nAction: [r] Run with sudo now  [c] Keep command only  [s] Skip [c]: ", default="c")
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
        if low in ("c", "cmd", "command", ""):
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

    def _interactive_profile_apply(self, manual_commands: list[str]) -> bool:
        from frieza.cli import _render_profile_status

        auto_g = auto_detect_3090_indices()
        default_main = ",".join(str(g) for g in auto_g)
        if not default_main:
            self._print_error("No RTX 3090 GPUs detected on this host.")
            return False

        p0 = detect_p0_active()
        profs = build_profiles(p0)
        mode_s = "P0 unlocked (<= +1700 MHz default)" if p0 else "P2 legacy (<= +2200 MHz default)"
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
                        "Optional two-tier split: Primary GPUs get the full profile cap; Secondary GPUs get a lower "
                        "power/clock cap (e.g. 280W / 1830 MHz under balanced) for tighter cooling or a second workload.",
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

        st = collect_profile_status(main_gpus, worker_gpus, gddr6x_bin=self.gddr6x_bin)
        print(_render_profile_status(self.ui, st))
        prof = profs[prof_name]
        m_spec, w_spec = resolve_specs(prof)
        warns = validate_spec("main", m_spec, prof.name == "sprint", p0)
        if w_spec and worker_gpus:
            warns += validate_spec("worker", w_spec, False, p0)
        ok, msg = check_preapply_safety(st["gpus"], main_gpus, worker_gpus, prof)
        if not ok:
            self._print_error(msg)
            return False

        notes = apply_group(None, main_gpus, m_spec, dry_run=True)
        if w_spec and worker_gpus:
            notes += apply_group(None, worker_gpus, w_spec, dry_run=True)
        main_csv = ",".join(str(g) for g in main_gpus)
        worker_csv = ",".join(str(g) for g in worker_gpus)
        if worker_csv:
            cli_args = ["profile", prof_name, "--main-gpus", main_csv, "--worker-gpus", worker_csv]
        else:
            cli_args = ["profile", prof_name, "--gpus", main_csv]

        def _apply_direct() -> None:
            all_g = tuple(sorted(set(main_gpus + worker_gpus)))
            with NVMLClient(all_g) as nvml:
                done_notes = apply_group(nvml, main_gpus, m_spec, dry_run=False, also_pstate2=not prof.is_oc)
                if w_spec and worker_gpus:
                    done_notes += apply_group(nvml, worker_gpus, w_spec, dry_run=False, also_pstate2=not prof.is_oc)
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
                        f"      {self.ui.c('amber', f'humming-kernels {hv} (< {hmin}); consider upgrading.')}"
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
                prev = apply_host_shm_memlock(dry_run=True)
                return self._handle_sudo_step(
                    "SHM-HUGEPAGES",
                    self._preview_lines_from_apply(prev),
                    ["apply", "shm-hugepages", "--yes"],
                    manual_commands,
                    direct_fn=lambda: print(
                        _render_apply_result(self.ui, "shm-hugepages", apply_host_shm_memlock(dry_run=False), dry=False)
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

            self._print_error(f"Unknown wizard item '{iid}'.")
            return False
        except (ValueError, PermissionError, RuntimeError, FileNotFoundError, OSError) as ex:
            self._print_error(str(ex))
            return False

    def _switch_sudo_mode(self) -> None:
        from frieza.cli import _render_sudo_policy, _scoped_sudo_snippet

        print(_render_sudo_policy(self.ui))
        print()
        choice = self._ask(f"Select mode [1] prompt  [2] none  [3] scoped  [b] Keep ({self.sudo_mode}) [b]: ", default="b")
        if choice is None:
            return
        low = choice.lower()
        if low in ("1", "prompt"):
            self.sudo_mode = "prompt"
            print(self.ui.card("SUDO MODE UPDATED", [f"Mode set to: {self.ui.pill('prompt', 'amber')}"], accent="cyan"))
        elif low in ("2", "none"):
            self.sudo_mode = "none"
            print(self.ui.card("SUDO MODE UPDATED", [f"Mode set to: {self.ui.pill('none', 'green')} (never invokes sudo)"], accent="green"))
        elif low in ("3", "scoped"):
            self.sudo_mode = "scoped"
            print(self.ui.card("SCOPED SUDOERS SNIPPET", _scoped_sudo_snippet().rstrip().splitlines(), accent="cyan"))

    def _run_batch(self, selected: list[WizardItem], probe: dict[str, Any], label: str) -> dict[str, Any]:
        ui = self.ui
        before_done, before_total = _count_scored(probe)
        changed = 0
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
            print()
        if changed > 0:
            probe = self._probe()
            after_done, after_total = _count_scored(probe)
            print(
                ui.banner_unlocked(
                    f"{label} Complete ({changed} change{'s' if changed != 1 else ''} applied)",
                    [
                        f"Score: {before_done}/{before_total} -> {after_done}/{after_total}",
                        ui.progress_bar(after_done, after_total, bar_width=24),
                        "Measure actual before/after gains: run menu [7] Bench and [8] Snapshot/Share.",
                    ],
                    badge="PROGRESS",
                )
            )
            print()
        if manual_commands:
            self._print_manual_commands(manual_commands)
            print()
        return probe

    def run_wizard(self) -> int:
        ui = self.ui
        probe = self._probe()
        while True:
            items, active = build_wizard_items(probe)
            done, total = _count_scored(probe)
            mode_tone = "green" if self.sudo_mode == "none" else "amber"
            numbered = list(enumerate(items, start=1))
            pill_col = max((visible_len(ui.status_pill(it.status)) for it in items), default=13) + 2
            sum_indent = " " * (4 + pill_col)

            header_lines = [
                f"{ui.c('muted', 'Score')}  {ui.progress_bar(done, total, bar_width=24)}   "
                f"{ui.c('muted', 'Sudo policy:')} {ui.pill(self.sudo_mode, mode_tone)} "
                f"{ui.c('muted', f'({_sudo_mode_desc(self.sudo_mode)})')}",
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
                    "Expected ranges reflect typical RTX 3090 results; measure actual gains after applying via menu [7] Bench and [8] Share.",
                )
            )

            no_sudo_batch = [(i, it) for i, it in numbered if it.group in ("no_sudo", "optional")]
            core_sudo_batch = [(i, it) for i, it in numbered if it.group in ("no_sudo", "core_sudo", "upstream_manual")]
            all_batch = numbered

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
                action_lines.append(f"{ui.bold('a')}    Apply all: core + sudo + host advisories + optional (items: {r_all})")
                valid_keys.append("a")
                item_label = "1" if len(items) == 1 else f"1-{len(items)}"
                lbl_pad = " " * max(1, 5 - len(item_label))
                action_lines.append(f"{ui.bold(item_label)}{lbl_pad}Run a single item by number")
                valid_keys.append(item_label)
            action_lines.append(f"{ui.bold('s')}    Change sudo policy (prompt = ask / none = print-only / scoped = 12h snippet)")
            action_lines.append(f"{ui.bold('d')}    Refresh scan   {ui.c('muted', '|')}   {ui.bold('b')}  Back to main menu")
            valid_keys.extend(["s", "d", "b"])

            print(ui.hero("Guided Optimizer Wizard", "Preview, apply zero-sudo changes in-process, or run/copy sudo commands", meta_right=f"v{__version__}"))
            print()
            print(ui.card("OPTIMIZATION STEPS", header_lines, accent="cyan"))
            print()
            print(ui.card("WIZARD ACTIONS", action_lines, accent="border"))

            prompt = f"\nSelect action [{', '.join(valid_keys)}]: "
            raw = self._ask(prompt, default="b")
            if raw is None:
                return 0
            low = raw.lower()
            print()
            if low in ("b", "back", "q", "quit"):
                return 0
            if low in ("d", "r", "refresh"):
                probe = self._probe()
                continue
            if low == "s":
                self._switch_sudo_mode()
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
                    if applied:
                        probe = self._probe()
                    print()
                    continue
            print(ui.c("amber", "Unrecognized selection."))
            print()

    def _submenu_profile(self) -> None:
        from frieza.cli import _render_profile_status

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
        if low == "l":
            p0 = detect_p0_active()
            profs = build_profiles(p0)
            lines = [f"{self.ui.bold(k)}{' ' * max(2, 10 - len(k))}{v.description}" for k, v in profs.items()]
            print(self.ui.card("AVAILABLE PROFILES", lines, subtitle="P0 mode" if p0 else "P2 legacy"))
        elif low == "a":
            manual_commands: list[str] = []
            try:
                self._interactive_profile_apply(manual_commands)
            except (ValueError, PermissionError, RuntimeError, FileNotFoundError, OSError) as ex:
                self._print_error(str(ex))
            if manual_commands:
                print()
                self._print_manual_commands(manual_commands)

    def _submenu_comm(self) -> None:
        from frieza.cli import _render_comm_info

        print(_render_comm_info(self.ui))
        ans = self._ask("\nCommunicator: [i] Install (no sudo)  [u] Revert (no sudo)  [b] Back [b]: ", default="b")
        if ans is None:
            return
        low = ans.lower()
        print()
        if low in ("i", "u"):
            try:
                self._interactive_comm_flow(action="install" if low == "i" else "revert")
            except (ValueError, PermissionError, RuntimeError, FileNotFoundError, OSError) as ex:
                self._print_error(str(ex))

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
        print(_render_docker_args(self.ui, build_docker_args(probe, tp=tp)))

    def _submenu_bench_tune_soak(self) -> None:
        from frieza.cli import _render_bench_result, _render_soak_result

        lines = [
            "1  Bench (~30s): BF16/FP16 TFLOPS, GDDR6X BW, P2P (no sudo)",
            "2  Tune: automated per-card V/F and GDDR6X OC binning (sudo + PyTorch)",
            "3  Soak: 30-min thermal stability certifier (default 1800s)",
            "b  Back",
        ]
        print(self.ui.card("BENCHMARK, TUNE & SOAK", lines, accent="cyan"))
        ans = self._ask("\nSelect [1-3, b] [b]: ", default="b")
        if ans is None:
            return
        low = ans.lower()
        print()
        try:
            if low == "1":
                g_raw = self._ask("GPUs (comma-separated, blank for auto): ", default="")
                if g_raw is None:
                    return
                res = run_bench(parse_gpu_list(g_raw))
                print(_render_bench_result(self.ui, res))
            elif low == "2":
                g_raw = self._ask("GPUs (comma-separated, blank for detected 3090s): ", default="")
                if g_raw is None:
                    return
                dur_raw = self._ask("Seconds per step [8]: ", default="8")
                if dur_raw is None:
                    return
                dur = float(dur_raw)
                gpus = parse_gpu_list(g_raw) or auto_detect_3090_indices()
                prev = run_tune(gpus, detect_p0_active(), duration_per_step=dur, dry_run=True)
                cli_args = ["tune", "--duration-per-step", str(dur)]
                if g_raw:
                    cli_args.extend(["--gpus", g_raw])
                manual_commands: list[str] = []
                self._handle_sudo_step(
                    "TUNE",
                    [f"GPUs     : {list(gpus)}", f"Step sec : {dur}", f"Status   : {prev.get('status', 'dry-run')}"],
                    cli_args,
                    manual_commands,
                )
                if manual_commands:
                    print()
                    self._print_manual_commands(manual_commands)
            elif low == "3":
                mode_raw = self._ask("Soak mode: [s] Standalone GPU load  [e] Endpoint SSE [s]: ", default="s")
                if mode_raw is None:
                    return
                standalone = mode_raw.lower() != "e"
                ep_specs: list[str] = []
                if not standalone:
                    ep_in = self._ask("Endpoint (name=http://host:port/v1=model_id): ", default="")
                    if not ep_in:
                        return
                    ep_specs.append(ep_in)
                g_raw = self._ask("GPUs (comma-separated, blank for detected 3090s): ", default="")
                if g_raw is None:
                    return
                dur_raw = self._ask("Duration in seconds [1800]: ", default="1800")
                if dur_raw is None:
                    return
                duration_s = int(dur_raw)
                fg_raw = self._ask("Enable progressive NVML fan curve (--fan-guard, requires sudo)? [y/N]: ", default="n")
                if fg_raw is None:
                    return
                fan_guard = _is_yes(fg_raw)
                gpus = parse_gpu_list(g_raw) or auto_detect_3090_indices()
                eps = [parse_endpoint(s) for s in ep_specs]
                preview_lines = [
                    f"GPUs      : {list(gpus)}",
                    f"Duration  : {duration_s}s",
                    f"Mode      : {'standalone' if standalone else 'endpoint SSE'}",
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
                    manual_commands = []
                    self._handle_sudo_step("SOAK (--FAN-GUARD)", preview_lines, cli_args, manual_commands)
                    if manual_commands:
                        print()
                        self._print_manual_commands(manual_commands)
                else:
                    print(self.ui.card("SOAK PREVIEW", preview_lines, accent="cyan"))
                    confirm = self._ask("\nStart thermal soak now? [y/N]: ", default="n")
                    if _is_yes(confirm):
                        res = run_soak(
                            gpu_ids=gpus,
                            duration_s=duration_s,
                            endpoints=eps,
                            standalone=standalone,
                            gddr6x_bin=self.gddr6x_bin,
                            fan_guard=fan_guard,
                        )
                        print(_render_soak_result(self.ui, res))
        except (ValueError, PermissionError, RuntimeError, FileNotFoundError, OSError) as ex:
            self._print_error(str(ex))

    def _submenu_snapshot_share(self) -> None:
        sdir = snapshot_dir()
        existing: list[Path] = []
        if sdir.exists():
            existing = sorted(sdir.glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True)
        lines = [
            "1  Capture 'before' snapshot (privacy-sanitized)",
            "2  Capture 'after' snapshot (privacy-sanitized)",
            "3  Generate shareable SVG/PNG before/after card",
            "b  Back",
            "",
            self.ui.c("muted", "If no 'before' snapshot exists, Frieza compares against clean stock RTX 3090 defaults."),
        ]
        if existing:
            lines.append("")
            lines.append(self.ui.c("muted", f"Recent snapshots in {sdir}:"))
            lines.extend(f"  {self.ui.c('muted', p.name)}" for p in existing[:5])
        print(self.ui.card("SNAPSHOTS & SHAREABLE CARD", lines, accent="cyan"))
        ans = self._ask("\nSelect [1-3, b] [b]: ", default="b")
        if ans is None:
            return
        low = ans.lower()
        print()
        try:
            if low in ("1", "2"):
                lbl = "before" if low == "1" else "after"
                snap = capture_snapshot(self._probe(), label=lbl)
                out_p = sdir / f"{lbl}.json"
                saved = save_snapshot(snap, out_p)
                print(
                    self.ui.banner_unlocked(
                        f"'{lbl}' Snapshot Saved",
                        [f"File: {saved}", "Contains zero hostnames, IPs, usernames, or local paths."],
                        badge="SAVED",
                    )
                )
            elif low == "3":
                def_before = next((str(p) for p in existing if "before" in p.name.lower()), "")
                def_after = next((str(p) for p in existing if "after" in p.name.lower()), "")
                b_prompt = f"Before snapshot [{def_before or 'stock reference'}]: "
                a_prompt = f"After snapshot [{def_after or 'live capture'}]: "
                b_raw = self._ask(b_prompt, default=def_before)
                if b_raw is None:
                    return
                a_raw = self._ask(a_prompt, default=def_after)
                if a_raw is None:
                    return
                out_raw = self._ask("Output base path [./frieza-results]: ", default="./frieza-results")
                if out_raw is None:
                    return
                after = load_snapshot(a_raw) if a_raw else capture_snapshot(self._probe(), label="after")
                before = load_snapshot(b_raw) if b_raw else stock_reference_baseline(after)
                diff = compute_diff(before, after)
                text_summary = format_share_text(diff)
                out_base = Path(out_raw).expanduser()
                if out_base.suffix.lower() in (".svg", ".png"):
                    out_base = out_base.with_suffix("")
                out_base.parent.mkdir(parents=True, exist_ok=True)
                svg_path = out_base.with_suffix(".svg")
                png_path = out_base.with_suffix(".png")
                svg_path.write_text(render_svg_card(diff), encoding="utf-8")
                png_ok, png_msg = export_png(svg_path, png_path)
                card_lines = [
                    f"SVG card : {svg_path}",
                    f"PNG card : {png_path if png_ok else png_msg}",
                    f"GitHub   : {REPO_URL}",
                    "",
                    *text_summary.splitlines(),
                ]
                print(self.ui.banner_unlocked("Shareable Results Card Ready", card_lines, badge="SHARE"))
        except (ValueError, PermissionError, RuntimeError, FileNotFoundError, OSError) as ex:
            self._print_error(str(ex))

    def run_menu(self) -> int:
        from frieza.cli import _render_doctor, _render_plan, _render_vbios

        ui = self.ui
        while True:
            priv = "root" if self.is_root_fn() else "user"
            meta = f"v{__version__} {ui.g.dot} sudo policy: {self.sudo_mode} {ui.g.dot} {priv}"
            print(ui.hero("RTX 3090 Optimization Suite", "Interactive console & guided optimizer", meta_right=meta))
            print()
            options = [
                f"{ui.bold('1')}  Guided optimizer wizard (scan, preview & apply step-by-step)",
                f"{ui.bold('2')}  Scan system & eligibility matrix (frieza doctor)",
                f"{ui.bold('3')}  Show prioritized action plan (frieza plan)",
                f"{ui.bold('4')}  GPU V/F profile & live VRAM temps (status / apply / list)",
                f"{ui.bold('5')}  Multi-GPU communicators for vLLM & SGLang (info / install / revert)",
                f"{ui.bold('6')}  Engine env vars & Docker flags (vLLM / SGLang / llama.cpp / ExLlamaV3)",
                f"{ui.bold('7')}  Benchmark, V/F tune & 30-min thermal soak (bench / tune / soak)",
                f"{ui.bold('8')}  Snapshot & shareable before/after card (SVG + PNG)",
                f"{ui.bold('9')}  Read-only VBIOS & BIOS checklist (frieza vbios-guide)",
                f"{ui.bold('s')}  Change sudo policy [current: {self.sudo_mode} - {_sudo_mode_desc(self.sudo_mode)}]",
                f"{ui.bold('q')}  Quit",
            ]
            print(ui.card("MENU", options, accent="border"))
            choice = self._ask("\nSelect option [1-9, s, q]: ", default="")
            if choice is None:
                return 0
            low = choice.lower()
            print()
            if low in ("q", "quit", "exit"):
                return 0
            if low == "1":
                self.run_wizard()
            elif low == "2":
                print(_render_doctor(ui, self._probe()))
            elif low == "3":
                print(_render_plan(ui, self._probe()))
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
            elif low == "s":
                self._switch_sudo_mode()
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
