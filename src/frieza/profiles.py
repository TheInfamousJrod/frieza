"""Generalized SM86 RTX 3090 power, V/F undervolt, and P0-safe GDDR6X profile manager."""
from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shlex
import shutil
import signal
import subprocess
import sys
import threading
from typing import Any, Callable

from frieza.nvml import NVML_PSTATE_0, NVML_PSTATE_2, NVMLClient
from frieza.thermals import RTX_3090_PCI_ID, RTX_3090_TI_PCI_ID, is_root, is_rtx_3090, query_gpus, read_sysfs_pci_id, resolve_user_home

MAIN_SIMUL_MAX_W = 350
MAIN_SPRINT_MAX_W = 350
WORKER_MAX_W = 280
MIN_PL_W = 260
LOW_POWER_HARD_MIN_W = 180

MAX_GPC_OFFSET = 165
MAX_MEM_OFFSET_P2 = 2200
MAX_MEM_OFFSET_P0 = 1700
DEFAULT_P0_MEM_OFFSET = 1700
DEFAULT_P2_MEM_OFFSET = 2200
SAFE_P0_MEM_OFFSET = 1000
SAFE_P2_MEM_OFFSET = 1500
DEFAULT_WORKER_CAP_MHZ = 1830
MIN_CAP_MHZ = 1500
MAX_CAP_MHZ = 1980

CORE_PREAPPLY_MAX_C = 75
JUNC_PREAPPLY_MAX_C = 92
WORKER_IDLE_MAX_W = 45.0
WORKER_IDLE_MAX_UTIL = 5

SOAK_RECEIPT_PATH = Path.home() / ".config/frieza/soak_pass.json"
SYSTEMD_SERVICE_PATH = Path("/etc/systemd/system/frieza-gpu-profile.service")


def soak_receipt_paths() -> list[Path]:
    """Return candidate soak receipt paths, prioritizing the invoking user's home under sudo."""
    primary = resolve_user_home() / ".config/frieza/soak_pass.json"
    out = [primary]
    if SOAK_RECEIPT_PATH != primary:
        out.append(SOAK_RECEIPT_PATH)
    return out


@dataclass(frozen=True)
class GroupSpec:
    pl_w: int
    gpc_mhz: int
    cap_mhz: int  # 0 = unlocked (-rgc)
    mem_mhz: int


@dataclass(frozen=True)
class ProfileDef:
    name: str
    description: str
    main: GroupSpec
    worker: GroupSpec | None
    requires_worker_idle: bool = False
    is_oc: bool = True


def build_profiles(p0_active: bool) -> dict[str, ProfileDef]:
    mem_default = SAFE_P0_MEM_OFFSET if p0_active else SAFE_P2_MEM_OFFSET
    mode = "P0" if p0_active else "P2"
    return {
        "stock": ProfileDef(
            name="stock",
            description="Stock V/F and memory clocks (factory PL by default; optional --keep-pl or --pl).",
            main=GroupSpec(pl_w=350, gpc_mhz=0, cap_mhz=0, mem_mhz=0),
            worker=GroupSpec(pl_w=260, gpc_mhz=0, cap_mhz=0, mem_mhz=0),
            is_oc=False,
        ),
        "eco": ProfileDef(
            name="eco",
            description=f"Quiet efficiency ({mode} safe): 275W, +120 MHz core, 1920 MHz cap, +{mem_default} MHz mem.",
            main=GroupSpec(pl_w=275, gpc_mhz=120, cap_mhz=1920, mem_mhz=mem_default),
            worker=GroupSpec(pl_w=260, gpc_mhz=150, cap_mhz=DEFAULT_WORKER_CAP_MHZ, mem_mhz=mem_default),
        ),
        "balanced": ProfileDef(
            name="balanced",
            description=f"Recommended daily profile ({mode} safe): 310W, +120 MHz core, 1950 MHz cap, +{mem_default} MHz mem.",
            main=GroupSpec(pl_w=310, gpc_mhz=120, cap_mhz=1950, mem_mhz=mem_default),
            worker=GroupSpec(pl_w=280, gpc_mhz=150, cap_mhz=DEFAULT_WORKER_CAP_MHZ, mem_mhz=mem_default),
        ),
        "max": ProfileDef(
            name="max",
            description=f"Higher power budget ({mode} safe): 330W, +120 MHz core, 1980 MHz cap, +{mem_default} MHz mem.",
            main=GroupSpec(pl_w=330, gpc_mhz=120, cap_mhz=1980, mem_mhz=mem_default),
            worker=GroupSpec(pl_w=280, gpc_mhz=150, cap_mhz=DEFAULT_WORKER_CAP_MHZ, mem_mhz=mem_default),
        ),
        "sprint": ProfileDef(
            name="sprint",
            description=f"Peak 350W benchmark/single-group profile ({mode} safe): 350W, +120 MHz core, 1980 MHz cap, +{mem_default} MHz mem.",
            main=GroupSpec(pl_w=350, gpc_mhz=120, cap_mhz=1980, mem_mhz=mem_default),
            worker=None,
            requires_worker_idle=True,
        ),
    }


def _settings_enable_p0(settings: Any) -> bool:
    if not isinstance(settings, list):
        return False
    for setting in settings:
        if (
            isinstance(setting, dict)
            and str(setting.get("key", "")).lower() == "0x166c5e"
            and setting.get("value") == 0
            and not isinstance(setting.get("value"), bool)
        ):
            return True
    return False


def _is_global_rule_pattern(pattern: Any) -> bool:
    """Accept only unconditional or wildcard NVIDIA application-profile rules."""
    if isinstance(pattern, str):
        return pattern.strip().lower() == "true"
    if not isinstance(pattern, dict):
        return False
    feature = str(pattern.get("feature", "")).strip().lower()
    matches = str(pattern.get("matches", "")).strip()
    if feature == "true":
        return True
    if feature in ("procname", "dso") and matches in ("", ".*", "^.*$", "*"):
        return True
    return False


def _parse_driver_tuple(version: str) -> tuple[int, ...] | None:
    parts = [p for p in version.strip().split(".") if p.isdigit()]
    if not parts:
        return None
    nums = [int(p) for p in parts[:3]]
    while len(nums) < 3:
        nums.append(0)
    return tuple(nums)


def file_enables_p0(path: Path) -> bool:
    """Return True only when a global NVIDIA app-profile rc rule binds 0x166c5e to integer 0."""
    try:
        if not path.exists():
            return False
        data = json.loads(path.read_text(encoding="utf-8", errors="replace"))
    except Exception:
        return False
    if not isinstance(data, dict):
        return False
    # NVIDIA's libcuda JSON parser silently rejects files with unknown top-level keys (e.g. "reference").
    if "reference" in data:
        return False
    p0_names: set[str] = set()
    for prof in data.get("profiles") or []:
        if isinstance(prof, dict) and _settings_enable_p0(prof.get("settings")):
            name = prof.get("name")
            if isinstance(name, str) and name:
                p0_names.add(name)
    for rule in data.get("rules") or []:
        if not isinstance(rule, dict):
            continue
        if not _is_global_rule_pattern(rule.get("pattern")):
            continue
        prof_ref = rule.get("profile")
        if isinstance(prof_ref, str) and prof_ref in p0_names:
            return True
        if isinstance(prof_ref, dict) and _settings_enable_p0(prof_ref.get("settings")):
            return True
    return False


def _read_proc_driver_version() -> str:
    import re

    try:
        txt = Path("/proc/driver/nvidia/version").read_text(encoding="utf-8", errors="replace")
    except OSError:
        txt = ""
    m = re.search(r"Module(?:\s+for\s+\S+)?\s+(\d+\.\d+(?:\.\d+)?)", txt)
    if m:
        return m.group(1)
    try:
        r = subprocess.run(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if r.returncode == 0 and r.stdout.strip():
            first = r.stdout.strip().splitlines()[0].strip()
            if re.match(r"^\d+\.\d+(?:\.\d+)?$", first):
                return first
    except Exception:
        pass
    return ""


def detect_p0_active(driver_version: str = "") -> bool:
    ver = driver_version or _read_proc_driver_version()
    if ver:
        parsed = _parse_driver_tuple(ver)
        if parsed is not None and parsed < (595, 45, 4):
            return False
    candidates = [
        Path("/etc/nvidia/nvidia-application-profiles-rc"),
        resolve_user_home() / ".nv/nvidia-application-profiles-rc",
    ]
    return any(file_enables_p0(p) for p in candidates)


def is_gpu_uuid(token: str) -> bool:
    """Return True for NVML GPU UUID tokens (e.g. GPU-xxxxxxxx-... or MIG-GPU-...)."""
    low = (token or "").strip().lower()
    return low.startswith("gpu-") or low.startswith("mig-gpu-")


def resolve_gpu_selector(
    spec: str,
    rows: list[dict[str, Any]] | None = None,
) -> tuple[tuple[int, ...], dict[int, str]]:
    """Parse comma-separated GPU indices or NVML UUIDs into physical indices + UUID map.

    Fails closed if a requested GPU UUID is not present on the live host.
    """
    tokens = [x.strip() for x in (spec or "").split(",") if x.strip()]
    if not tokens:
        return (), {}
    needs_live = any(is_gpu_uuid(t) for t in tokens)
    live_rows = rows
    if live_rows is None and needs_live:
        live_rows, _ = query_gpus()
    uuid_to_idx: dict[str, int] = {}
    idx_to_uuid: dict[int, str] = {}
    for r in live_rows or []:
        idx = r.get("index")
        u = str(r.get("uuid") or "").strip()
        if isinstance(idx, int) and u:
            uuid_to_idx[u.lower()] = idx
            idx_to_uuid[idx] = u

    out: list[int] = []
    for tok in tokens:
        if is_gpu_uuid(tok):
            key = tok.lower()
            if key not in uuid_to_idx:
                raise ValueError(
                    f"GPU UUID '{tok}' not found on this host (GPU may have been removed, replaced, or hidden); "
                    "refusing mismatched GPU selection."
                )
            out.append(uuid_to_idx[key])
        else:
            try:
                out.append(int(tok))
            except ValueError as exc:
                raise ValueError(f"Invalid GPU selector '{tok}': expected integer index or NVML UUID (GPU-...).") from exc
    return tuple(out), idx_to_uuid


def load_binning_specs_checked(
    path: Path | None = None,
    live_gpus: list[dict[str, Any]] | None = None,
) -> tuple[dict[int, tuple[int, int]], list[str]]:
    """Load per-GPU (best_gpc_mhz, best_mem_mhz) overrides from binning.json with UUID validation.

    Matches by NVML GPU UUID whenever UUID metadata exists, fails closed on UUID
    mismatch so silicon bins are never applied to the wrong card, and cleanly
    migrates legacy index-only files with a warning.
    """
    target = path or (resolve_user_home() / ".config/frieza/binning.json")
    if not target.exists():
        raise FileNotFoundError(f"Binning file not found: {target} (run `frieza tune` first).")
    data = json.loads(target.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Invalid binning JSON structure in {target}.")
    gpus = data.get("gpus")
    by_uuid_raw = data.get("gpus_by_uuid")
    if not isinstance(gpus, dict) and not isinstance(by_uuid_raw, dict):
        raise ValueError(f"Invalid binning JSON structure in {target}.")

    warnings: list[str] = []
    uuid_entries: dict[str, tuple[int, int]] = {}
    idx_recorded_uuid: dict[int, str] = {}
    idx_entries: dict[int, tuple[int, int]] = {}

    if isinstance(by_uuid_raw, dict):
        for u, v in by_uuid_raw.items():
            if isinstance(v, dict) and str(u).strip():
                uuid_entries[str(u).strip().lower()] = (
                    int(v.get("best_gpc_mhz", 0)),
                    int(v.get("best_mem_mhz", 0)),
                )
    if isinstance(gpus, dict):
        for k, v in gpus.items():
            if not isinstance(v, dict):
                continue
            pair = (int(v.get("best_gpc_mhz", 0)), int(v.get("best_mem_mhz", 0)))
            u = str(v.get("uuid") or "").strip()
            if is_gpu_uuid(str(k)):
                uuid_entries[str(k).strip().lower()] = pair
                continue
            idx = int(k)
            idx_entries[idx] = pair
            if u:
                idx_recorded_uuid[idx] = u
                uuid_entries.setdefault(u.lower(), pair)

    if live_gpus is None:
        return idx_entries, warnings

    live_idx_to_uuid = {
        int(r["index"]): str(r.get("uuid") or "").strip()
        for r in live_gpus
        if isinstance(r.get("index"), int)
    }
    if uuid_entries:
        out: dict[int, tuple[int, int]] = {}
        for idx, live_u in live_idx_to_uuid.items():
            if live_u:
                if live_u.lower() in uuid_entries:
                    out[idx] = uuid_entries[live_u.lower()]
                elif idx in idx_recorded_uuid and idx_recorded_uuid[idx].lower() != live_u.lower():
                    raise ValueError(
                        f"Binning UUID mismatch on GPU {idx}: {target} recorded {idx_recorded_uuid[idx]}, "
                        f"but live GPU {idx} is {live_u}. Re-run `frieza tune` so silicon bins are not applied to the wrong card."
                    )
                elif idx in idx_entries:
                    raise ValueError(
                        f"Binning UUID mismatch on GPU {idx}: live card {live_u} is not present in {target}. "
                        "Re-run `frieza tune` to bin this card."
                    )
            elif idx in idx_entries:
                out[idx] = idx_entries[idx]
        return out, warnings

    if idx_entries:
        warnings.append(
            f"Legacy index-only binning file ({target}) lacks GPU UUID bindings; re-run `frieza tune` to bind silicon bins by GPU UUID."
        )
    return idx_entries, warnings


def load_binning_specs(
    path: Path | None = None,
    live_gpus: list[dict[str, Any]] | None = None,
) -> dict[int, tuple[int, int]]:
    """Load per-GPU (best_gpc_mhz, best_mem_mhz) overrides from binning.json."""
    specs, _ = load_binning_specs_checked(path=path, live_gpus=live_gpus)
    return specs


def parse_gpu_list(spec: str) -> tuple[int, ...]:
    if not (spec or "").strip():
        return ()
    resolved, _ = resolve_gpu_selector(spec)
    return resolved


def auto_detect_3090_indices() -> tuple[int, ...]:
    rows, _ = query_gpus()
    return tuple(
        r["index"]
        for r in rows
        if is_rtx_3090(
            name=str(r.get("name", "")),
            pci_id=str(r.get("pci_id", "")),
            bdf=str(r.get("pci_bus_id", "")),
        )
    )


def validate_spec(
    role: str,
    spec: GroupSpec,
    is_sprint: bool,
    p0_active: bool,
    allow_low_power: bool = False,
    force_mem: bool = False,
    force_unlocked_vf: bool = False,
    single_gpu: bool = False,
) -> list[str]:
    """Validate power, clock cap, GPC offset, and P0/P2 -500 MHz memory guardrails."""
    warnings: list[str] = []
    is_main = role == "main" or role.startswith("main(")
    max_w = MAIN_SPRINT_MAX_W if (is_main and (is_sprint or single_gpu)) else (MAIN_SIMUL_MAX_W if is_main else WORKER_MAX_W)
    floor_w = LOW_POWER_HARD_MIN_W if allow_low_power else MIN_PL_W
    if not (floor_w <= spec.pl_w <= max_w):
        hint = " (pass --allow-low-power to test below 260W; 210W causes severe decode drop on RTX 3090)" if spec.pl_w < MIN_PL_W else ""
        raise ValueError(f"{role} power limit {spec.pl_w}W outside [{floor_w}..{max_w}]W{hint}")
    if spec.pl_w < MIN_PL_W:
        warnings.append(f"{role} PL {spec.pl_w}W is below the 260W efficiency floor.")
    if is_main and not single_gpu and not is_sprint and spec.pl_w > 330:
        warnings.append(f"{role} PL {spec.pl_w}W exceeds 330W on a multi-GPU rig; monitor air-cooled VRAM junction temps (<= 98 C).")
    if not (0 <= spec.gpc_mhz <= MAX_GPC_OFFSET):
        raise ValueError(f"{role} GPC offset +{spec.gpc_mhz} MHz outside [0..+{MAX_GPC_OFFSET}]")

    mem_ceiling = MAX_MEM_OFFSET_P2 if (not p0_active or force_mem) else MAX_MEM_OFFSET_P0
    if not (0 <= spec.mem_mhz <= mem_ceiling):
        if p0_active and spec.mem_mhz > MAX_MEM_OFFSET_P0:
            raise ValueError(
                f"{role} MEM +{spec.mem_mhz} MHz exceeds P0 safe ceiling +{MAX_MEM_OFFSET_P0} MHz "
                f"(P0 base is +250 MHz real / +500 MHz effective above legacy P2; use --force-mem only if binned)."
            )
        raise ValueError(f"{role} MEM offset +{spec.mem_mhz} MHz outside [0..+{mem_ceiling}]")
    if p0_active and force_mem and spec.mem_mhz > MAX_MEM_OFFSET_P0:
        warnings.append(f"{role} MEM +{spec.mem_mhz} MHz under P0 exceeds the soaked +1700 MHz baseline.")

    if spec.cap_mhz == 0 and spec.gpc_mhz > 0 and not force_unlocked_vf:
        raise ValueError(
            f"{role} unlocked clock cap (0) with GPC +{spec.gpc_mhz} MHz can trigger high-voltage instability; "
            f"set a clock cap in [{MIN_CAP_MHZ}..{MAX_CAP_MHZ}] MHz (or pass --force-unlocked-vf)."
        )
    if spec.cap_mhz == 0 and spec.gpc_mhz > 0 and force_unlocked_vf:
        warnings.append(f"{role} runs unlocked clock cap with GPC +{spec.gpc_mhz} MHz (--force-unlocked-vf).")
    if spec.cap_mhz != 0 and not (MIN_CAP_MHZ <= spec.cap_mhz <= MAX_CAP_MHZ):
        raise ValueError(f"{role} clock cap {spec.cap_mhz} MHz outside [{MIN_CAP_MHZ}..{MAX_CAP_MHZ}]")
    return warnings


def check_preapply_safety(
    status_rows: list[dict[str, Any]],
    main_gpus: tuple[int, ...],
    worker_gpus: tuple[int, ...],
    prof: ProfileDef,
    allow_non_3090: bool = False,
) -> tuple[bool, str]:
    target_set = set(main_gpus + worker_gpus)
    if not target_set:
        return False, "No target GPUs specified."
    by_idx = {g["index"]: g for g in status_rows}
    missing = sorted(target_set - set(by_idx.keys()))
    if missing:
        return False, f"Target GPU(s) {missing} missing from nvidia-smi telemetry; refusing to apply profile."

    relevant = [by_idx[i] for i in sorted(target_set)]
    if not allow_non_3090:
        sysfs_available = Path("/sys/bus/pci/devices").is_dir()
        non_3090: list[int] = []
        ti_gpus: list[int] = []
        unknown_pci: list[int] = []
        for g in relevant:
            name = str(g.get("name", ""))
            bdf = str(g.get("pci_bus_id") or "")
            raw_pid = str(g.get("pci_id") or "").strip().lower()
            pid = raw_pid or (read_sysfs_pci_id(bdf) if (bdf and bdf != "n/a") else "")
            if pid == RTX_3090_TI_PCI_ID or ("3090" in name.lower() and "ti" in name.lower()):
                ti_gpus.append(g["index"])
                continue
            if raw_pid and raw_pid != RTX_3090_PCI_ID:
                if raw_pid in ("unknown", "n/a"):
                    unknown_pci.append(g["index"])
                else:
                    non_3090.append(g["index"])
                continue
            if prof.is_oc and sysfs_available and bdf and bdf != "n/a" and not pid:
                unknown_pci.append(g["index"])
                continue
            if not is_rtx_3090(name=name, pci_id=pid, bdf=bdf):
                non_3090.append(g["index"])
        if ti_gpus:
            return (
                False,
                f"GPU(s) {ti_gpus} are RTX 3090 Ti (10de:2203, 21 Gbps stock GDDR6X / 450W TDP); "
                "refusing RTX 3090 (10de:2204) profile (pass --allow-non-3090 only if manually verified).",
            )
        if unknown_pci:
            return (
                False,
                f"GPU(s) {unknown_pci} have unknown PCI ID (expected RTX 3090 10de:2204); "
                "refusing OC preset (pass --allow-non-3090 to override).",
            )
        if non_3090:
            return (
                False,
                f"GPU(s) {non_3090} are not RTX 3090 (10de:2204) cards; refusing SM86 3090 profile (pass --allow-non-3090 to override).",
            )

    bad_reset = [g["index"] for g in relevant if g.get("needs_reset")]
    if bad_reset:
        return False, f"GPU(s) {bad_reset} report [GPU requires reset]; reboot before applying clocks."

    if prof.requires_worker_idle and worker_gpus:
        wset = set(worker_gpus)
        for g in relevant:
            if g["index"] in wset:
                apps = g.get("compute_apps", [])
                util = g.get("util_pct")
                pwr = g.get("power_w")
                if apps or util is None or pwr is None or util > WORKER_IDLE_MAX_UTIL or pwr >= WORKER_IDLE_MAX_W:
                    return (
                        False,
                        f"sprint refused: Secondary GPU {g['index']} is not idle (apps={len(apps)}, util={util}%, power={pwr}W).",
                    )

    if prof.is_oc:
        for g in relevant:
            if g.get("core_c") is None:
                return False, f"GPU {g['index']} core temperature unreadable."
            if g["core_c"] >= CORE_PREAPPLY_MAX_C:
                return False, f"GPU {g['index']} core {g['core_c']} C >= {CORE_PREAPPLY_MAX_C} C pre-apply ceiling."
            if g.get("junc_c") is not None and g["junc_c"] >= JUNC_PREAPPLY_MAX_C:
                return False, f"GPU {g['index']} VRAM junction {g['junc_c']:.1f} C >= {JUNC_PREAPPLY_MAX_C} C pre-apply ceiling."
    return True, "OK"


def build_apply_steps(gpu_ids: tuple[int, ...], spec: GroupSpec) -> list[dict[str, Any]]:
    """Return ordered operations ensuring locked clock cap is applied BEFORE GPC V/F offset."""
    steps: list[dict[str, Any]] = []
    for g in gpu_ids:
        steps.append({"gpu": g, "op": "power_limit", "pl_w": spec.pl_w})
        if spec.cap_mhz > 0:
            steps.append({"gpu": g, "op": "lock_clocks", "min_mhz": 210, "max_mhz": spec.cap_mhz})
            steps.append({"gpu": g, "op": "offsets", "gpc_mhz": spec.gpc_mhz, "mem_mhz": spec.mem_mhz})
        else:
            steps.append({"gpu": g, "op": "offsets", "gpc_mhz": spec.gpc_mhz, "mem_mhz": spec.mem_mhz})
            steps.append({"gpu": g, "op": "reset_clocks"})
    return steps


def apply_group(
    nvml: NVMLClient | None,
    gpu_ids: tuple[int, ...],
    spec: GroupSpec,
    dry_run: bool,
    also_pstate2: bool = False,
    per_gpu_specs: dict[int, GroupSpec] | None = None,
    p0_active: bool = True,
    keep_pl: bool = False,
    factory_pl: bool = False,
) -> list[str]:
    notes: list[str] = []
    target_pstate = NVML_PSTATE_0 if p0_active else NVML_PSTATE_2
    for g in gpu_ids:
        gspec = per_gpu_specs.get(g, spec) if per_gpu_specs else spec
        steps = build_apply_steps((g,), gspec)
        applied_pl_s = "keep" if keep_pl else ("factory" if factory_pl else f"{gspec.pl_w}W")
        for step in steps:
            if dry_run:
                if step["op"] == "power_limit":
                    cap_s = f"210,{gspec.cap_mhz} MHz" if gspec.cap_mhz > 0 else "unlocked"
                    pst_s = "" if p0_active else " (P2)"
                    notes.append(f"GPU {g}: PL={applied_pl_s} -> CAP={cap_s} -> GPC=+{gspec.gpc_mhz} / MEM=+{gspec.mem_mhz} MHz{pst_s}")
                continue
            if not is_root():
                raise PermissionError("Applying GPU power/clock profiles requires root (sudo). Re-run with sudo or add --dry-run to preview.")
            if nvml is None:
                raise RuntimeError("NVMLClient is required when dry_run=False.")
            if step["op"] == "power_limit":
                if keep_pl:
                    applied_pl_s = "keep"
                    continue
                target_pl = step["pl_w"]
                if factory_pl:
                    fac = nvml.read_default_power_limit_w(g)
                    if fac is not None:
                        target_pl = fac
                    applied_pl_s = f"{target_pl}W (factory)"
                lo_w, hi_w = nvml.read_power_constraints_w(g)
                if (lo_w is not None and target_pl < lo_w) or (hi_w is not None and target_pl > hi_w):
                    raise ValueError(
                        f"GPU {g}: power limit {target_pl}W outside hardware constraints [{lo_w}..{hi_w}]W."
                    )
                nvml.set_power_limit_w(g, target_pl)
            elif step["op"] == "lock_clocks":
                nvml.set_locked_gpu_clocks(g, step["min_mhz"], step["max_mhz"])
            elif step["op"] == "reset_clocks":
                nvml.reset_locked_gpu_clocks(g)
            elif step["op"] == "offsets":
                if target_pstate == NVML_PSTATE_0:
                    api = nvml.set_offsets(g, step["gpc_mhz"], step["mem_mhz"], also_pstate2=also_pstate2)
                else:
                    api = nvml.set_offsets(g, step["gpc_mhz"], step["mem_mhz"], pstate=target_pstate, also_pstate2=also_pstate2)
                notes.append(f"GPU {g}: applied via NVML {api} API (PL={applied_pl_s}, +{step['gpc_mhz']} / +{step['mem_mhz']} MHz)")
    return notes


def _interp_curve(temp: float, points: list[tuple[float, float]]) -> int:
    if temp <= points[0][0]:
        return int(round(points[0][1]))
    for (t0, f0), (t1, f1) in zip(points, points[1:]):
        if temp <= t1:
            frac = (temp - t0) / max(1e-6, t1 - t0)
            return int(round(f0 + frac * (f1 - f0)))
    return int(round(points[-1][1]))


def compute_fan_target_pct(core_c: float | None, junc_c: float | None) -> int:
    """Progressive RTX 3090 fan curve balancing core and GDDR6X junction thermals."""
    core_curve = [(45.0, 45.0), (55.0, 60.0), (65.0, 75.0), (75.0, 92.0), (80.0, 100.0)]
    junc_curve = [(65.0, 45.0), (78.0, 65.0), (86.0, 85.0), (92.0, 100.0)]
    targets = [40]
    if core_c is not None:
        targets.append(_interp_curve(float(core_c), core_curve))
    if junc_c is not None:
        targets.append(_interp_curve(float(junc_c), junc_curve))
    return max(40, min(100, max(targets)))


class FanGuard:
    """Context manager applying progressive NVML fan speeds and restoring defaults on exit."""

    def __init__(
        self,
        gpu_ids: tuple[int, ...],
        interval_s: float = 2.0,
        gddr6x_bin: str = "",
        nvml_factory: Callable[[tuple[int, ...]], Any] | None = None,
        query_fn: Callable[..., tuple[list[dict[str, Any]], dict[str, int]]] | None = None,
    ):
        self.gpu_ids = tuple(gpu_ids)
        self.interval_s = max(0.5, float(interval_s))
        self.gddr6x_bin = gddr6x_bin
        self._nvml_factory = nvml_factory or NVMLClient
        self._query_fn = query_fn or query_gpus
        self._nvml: Any = None
        self.controlled_gpus: list[int] = []
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._prev_handlers: dict[int, Any] = {}
        self._restored = False
        self._fan_err_reported = False

    def _restore_all(self) -> None:
        if self._restored or self._nvml is None:
            return
        self._restored = True
        for g in self.controlled_gpus:
            try:
                self._nvml.reset_fan_speed_default(g)
            except Exception:
                pass
        try:
            self._nvml.close()
        except Exception:
            pass

    def _loop(self) -> None:
        gpu_set = set(self.controlled_gpus)
        while not self._stop.is_set():
            try:
                rows, _ = self._query_fn(gpu_filter=gpu_set, gddr6x_bin=self.gddr6x_bin)
                for r in rows:
                    idx = r.get("index")
                    if idx not in gpu_set:
                        continue
                    target = compute_fan_target_pct(r.get("core_c"), r.get("junc_c"))
                    self._nvml.set_fan_speed_pct(idx, target)
            except Exception as ex:
                if not self._fan_err_reported:
                    self._fan_err_reported = True
                    print(f"[frieza] FanGuard warning: failed to set fan speed ({ex})", file=sys.stderr, flush=True)
            self._stop.wait(self.interval_s)

    def __enter__(self) -> "FanGuard":
        if not self.gpu_ids:
            return self
        if self._nvml_factory is NVMLClient and not is_root():
            raise PermissionError("--fan-guard requires root (sudo) to set NVML fan speeds.")
        self._nvml = self._nvml_factory(self.gpu_ids)
        for g in self.gpu_ids:
            try:
                nf = self._nvml.read_num_fans(g)
            except Exception:
                nf = None
            if nf is not None and nf > 0:
                self.controlled_gpus.append(g)
        if not self.controlled_gpus:
            return self
        if threading.current_thread() is threading.main_thread():
            for sig in (signal.SIGINT, signal.SIGTERM):
                try:
                    prev = signal.getsignal(sig)
                    self._prev_handlers[sig] = prev

                    def _handler(signum, frame, _prev=prev):
                        # Only signal stop here; __exit__ joins _thread before resetting fans/closing NVML.
                        self._stop.set()
                        if callable(_prev):
                            _prev(signum, frame)
                        elif signum == signal.SIGINT:
                            raise KeyboardInterrupt
                        else:
                            raise SystemExit(128 + signum)

                    signal.signal(sig, _handler)
                except (ValueError, OSError):
                    pass
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *_: object) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5.0)
        self._restore_all()
        if threading.current_thread() is threading.main_thread():
            for sig, prev in self._prev_handlers.items():
                try:
                    signal.signal(sig, prev)
                except (ValueError, OSError):
                    pass


def collect_profile_status(
    main_gpus: tuple[int, ...],
    worker_gpus: tuple[int, ...],
    gddr6x_bin: str = "",
) -> dict[str, Any]:
    all_gpus = tuple(sorted(set(main_gpus + worker_gpus)))
    rows, _ = query_gpus(gpu_filter=set(all_gpus), gddr6x_bin=gddr6x_bin, include_apps=True)
    nvml = None
    try:
        nvml = NVMLClient(all_gpus)
    except Exception:
        nvml = None
    p0_active = detect_p0_active()
    read_pstate = NVML_PSTATE_0 if p0_active else NVML_PSTATE_2
    try:
        wset = set(worker_gpus)
        advisories: list[str] = []
        for r in rows:
            r["role"] = "worker" if r["index"] in wset else "main"
            if nvml is not None and not r["needs_reset"]:
                go, mo, pl = nvml.read_offsets(r["index"], pstate=read_pstate)
                r["gpc_offset_mhz"] = go
                r["mem_offset_mhz"] = mo
                r["pl_nvml_w"] = pl
            else:
                r["gpc_offset_mhz"] = None
                r["mem_offset_mhz"] = None
                r["pl_nvml_w"] = None
            if r.get("pwr_cap_active") and (r.get("util_pct") or 0) >= 80:
                rec_cap = 1830 if r["role"] == "worker" else 1950
                advisories.append(
                    f"GPU {r['index']} ({'secondary' if r['role'] == 'worker' else 'primary'}) is hitting SW_PWR_CAP; "
                    f"consider clamping clock cap to {rec_cap} MHz (1950 primary / 1830 secondary) to drop VRAM junction heat."
                )
        main_w = round(sum(r["power_w"] or 0.0 for r in rows if r["role"] == "main"), 1)
        worker_w = round(sum(r["power_w"] or 0.0 for r in rows if r["role"] == "worker"), 1)
        return {
            "p0_active": p0_active,
            "main_total_w": main_w,
            "worker_total_w": worker_w,
            "total_w": round(main_w + worker_w, 1),
            "gpus": rows,
            "advisories": advisories,
        }
    finally:
        if nvml is not None:
            nvml.close()


def resolve_specs(
    prof: ProfileDef,
    mem: int | None = None,
    main_mem: int | None = None,
    worker_mem: int | None = None,
    main_cap: int | None = None,
    worker_cap: int | None = None,
) -> tuple[GroupSpec, GroupSpec | None]:
    has_override = any(v is not None for v in (mem, main_mem, worker_mem, main_cap, worker_cap))
    if not prof.is_oc and has_override:
        raise ValueError("Custom memory/cap overrides cannot be combined with 'stock'.")
    m_mem = main_mem if main_mem is not None else (mem if mem is not None else prof.main.mem_mhz)
    m_cap = main_cap if main_cap is not None else prof.main.cap_mhz
    m_spec = replace(prof.main, mem_mhz=m_mem, cap_mhz=m_cap)
    w_spec = prof.worker
    if w_spec is not None:
        wm = worker_mem if worker_mem is not None else (mem if mem is not None else w_spec.mem_mhz)
        wc = worker_cap if worker_cap is not None else w_spec.cap_mhz
        w_spec = replace(w_spec, mem_mhz=wm, cap_mhz=wc)
    return m_spec, w_spec


def validate_systemd_binary(frieza_bin: str) -> Path:
    """Require a root-owned, executable, non-group/world-writable binary for root systemd boot units."""
    p = Path(frieza_bin).resolve()
    if p.name == "cli.py" or (p.suffix == ".py" and os.name != "nt" and not os.access(p, os.X_OK)):
        which_f = shutil.which("frieza")
        if which_f:
            p = Path(which_f).resolve()
        else:
            raise ValueError(
                f"Cannot use non-executable module path {p} as systemd ExecStart. "
                "Install Frieza system-wide via `sudo apt install frieza` or `sudo pip install --no-deps --break-system-packages .` first."
            )
    if not p.is_file():
        raise ValueError(f"systemd ExecStart binary not found: {p}")
    if os.name != "nt" and not os.access(p, os.X_OK):
        raise PermissionError(
            f"systemd ExecStart binary is not executable: {p}. "
            "Install Frieza system-wide via `sudo apt install frieza` or `sudo pip install --no-deps --break-system-packages .` first."
        )
    if hasattr(p, "stat"):
        st = p.stat()
        if hasattr(st, "st_uid") and is_root():
            if st.st_uid != 0 or (st.st_mode & 0o022) != 0:
                raise PermissionError(
                    f"Refusing to install root systemd unit pointing to writable/non-root binary {p}. "
                    "Install Frieza system-wide via `sudo apt install frieza` or `sudo pip install --no-deps --break-system-packages .` first."
                )
    return p


def generate_systemd_unit(
    frieza_bin: str,
    profile_name: str,
    main_gpus: tuple[int, ...],
    worker_gpus: tuple[int, ...],
    mem_mhz: int | None = None,
    main_mem: int | None = None,
    worker_mem: int | None = None,
    main_cap: int | None = None,
    worker_cap: int | None = None,
    main_pl: int | None = None,
    from_binning: bool = False,
    binning_path: str = "",
    keep_pl: bool = False,
    factory_pl: bool = False,
    force_mem: bool = False,
    allow_low_power: bool = False,
    force_unlocked_vf: bool = False,
    allow_non_3090: bool = False,
    main_uuids: tuple[str, ...] = (),
    worker_uuids: tuple[str, ...] = (),
) -> str:
    if profile_name == "sprint":
        raise ValueError("Refusing to persist 'sprint' profile in a systemd boot unit.")
    main_sel = (
        ",".join(main_uuids)
        if (main_uuids and len(main_uuids) == len(main_gpus) and all(is_gpu_uuid(u) for u in main_uuids))
        else ",".join(str(g) for g in main_gpus)
    )
    args = [frieza_bin, "profile", profile_name, "--main-gpus", main_sel]
    if worker_gpus:
        worker_sel = (
            ",".join(worker_uuids)
            if (worker_uuids and len(worker_uuids) == len(worker_gpus) and all(is_gpu_uuid(u) for u in worker_uuids))
            else ",".join(str(g) for g in worker_gpus)
        )
        args += ["--worker-gpus", worker_sel]
    if keep_pl:
        args.append("--keep-pl")
    elif factory_pl:
        args.append("--factory-pl")
    if main_mem is not None:
        args += ["--main-mem", str(main_mem)]
    elif mem_mhz is not None:
        args += ["--mem", str(mem_mhz)]
    if worker_gpus:
        if worker_mem is not None:
            args += ["--worker-mem", str(worker_mem)]
        if worker_cap is not None:
            args += ["--worker-cap", str(worker_cap)]
    if main_cap is not None:
        args += ["--main-cap", str(main_cap)]
    if main_pl is not None and not keep_pl:
        args += ["--pl", str(main_pl)]
    if from_binning:
        args.append("--from-binning")
        if binning_path:
            args += ["--binning-path", binning_path]
    if force_mem:
        args.append("--force-mem")
    if allow_low_power:
        args.append("--allow-low-power")
    if force_unlocked_vf:
        args.append("--force-unlocked-vf")
    if allow_non_3090:
        args.append("--allow-non-3090")
    exec_line = shlex.join(args)
    return (
        "[Unit]\n"
        "Description=Frieza RTX 3090 GPU Profile\n"
        "Wants=nvidia-persistenced.service\n"
        "After=nvidia-persistenced.service multi-user.target\n"
        "\n"
        "[Service]\n"
        "Type=oneshot\n"
        f"ExecStart={exec_line}\n"
        "RemainAfterExit=yes\n"
        "\n"
        "[Install]\n"
        "WantedBy=multi-user.target\n"
    )


def install_systemd_unit(unit_text: str, dry_run: bool = True) -> dict[str, Any]:
    if dry_run:
        return {"status": "dry-run", "target": str(SYSTEMD_SERVICE_PATH), "preview": unit_text}
    if not is_root():
        raise PermissionError("Installing systemd boot unit requires root (sudo).")
    backup_path = ""
    if SYSTEMD_SERVICE_PATH.exists():
        ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        bpath = SYSTEMD_SERVICE_PATH.with_name(f"{SYSTEMD_SERVICE_PATH.name}.{ts}.bak")
        shutil.copy2(SYSTEMD_SERVICE_PATH, bpath)
        backup_path = str(bpath)
    SYSTEMD_SERVICE_PATH.write_text(unit_text, encoding="utf-8")
    subprocess.run(["systemctl", "daemon-reload"], check=True)
    subprocess.run(["systemctl", "enable", SYSTEMD_SERVICE_PATH.name], check=True)
    return {"status": "installed", "target": str(SYSTEMD_SERVICE_PATH), "backup": backup_path}


def remove_systemd_unit(dry_run: bool = True) -> dict[str, Any]:
    if dry_run:
        return {"status": "dry-run", "action": "remove", "target": str(SYSTEMD_SERVICE_PATH)}
    if not is_root():
        raise PermissionError("Removing systemd boot unit requires root (sudo).")
    if SYSTEMD_SERVICE_PATH.exists():
        subprocess.run(["systemctl", "disable", SYSTEMD_SERVICE_PATH.name], check=False)
        SYSTEMD_SERVICE_PATH.unlink()
        subprocess.run(["systemctl", "daemon-reload"], check=True)
        return {"status": "removed", "target": str(SYSTEMD_SERVICE_PATH)}
    return {"status": "not_installed", "target": str(SYSTEMD_SERVICE_PATH)}


def has_valid_soak_receipt(
    path: Path | None = None,
    target_gpus: tuple[int, ...] | None = None,
    p0_active: bool | None = None,
    expected_offsets: dict[int, tuple[int, int]] | None = None,
    expected_pls: dict[int, int] | None = None,
    expected_caps: dict[int, int] | None = None,
    target_uuids: dict[int, str] | None = None,
) -> tuple[bool, str]:
    """Validate a 30-min soak receipt against requested GPUs, UUIDs, P0 state, offsets, power limits, and clock caps.

    Backwards compatibility: older receipts lacking `cap_mhz` are treated as certified up to 1950 MHz
    and rejected for higher or unlocked (0) caps until re-soaked. Legacy receipts lacking GPU UUIDs
    remain usable by numeric index with a migration note.
    """
    candidates = [path] if path is not None else soak_receipt_paths()
    found_path = next((p for p in candidates if p.exists()), None)
    if found_path is None:
        return False, "No 30-min soak pass receipt found. Run `frieza soak --duration 1800` first (or pass --force-without-soak)."
    try:
        data = json.loads(found_path.read_text(encoding="utf-8"))
        new_xids = data.get("new_xids")
        xid_ok = (new_xids == 0) and not isinstance(new_xids, bool) and data.get("xid_verified", True) is not False
        if data.get("passed") is not True or float(data.get("duration_s", 0)) < 1800 or not xid_ok:
            return False, "Latest soak receipt did not meet the >= 1800s, verified 0-Xid pass bar."

        applied = data.get("applied_offsets")
        applied_by_uuid_raw = data.get("applied_offsets_by_uuid")
        applied_by_uuid: dict[str, dict[str, Any]] = {}
        if isinstance(applied_by_uuid_raw, dict):
            for u, ent in applied_by_uuid_raw.items():
                if isinstance(ent, dict) and str(u).strip():
                    applied_by_uuid[str(u).strip().lower()] = ent
        if isinstance(applied, dict):
            for ent in applied.values():
                if isinstance(ent, dict) and str(ent.get("uuid") or "").strip():
                    applied_by_uuid.setdefault(str(ent["uuid"]).strip().lower(), ent)

        rec_uuids_raw = data.get("target_gpu_uuids")
        rec_uuid_set = (
            {str(u).strip().lower() for u in rec_uuids_raw if str(u).strip()}
            if isinstance(rec_uuids_raw, list)
            else set()
        )
        if not rec_uuid_set and applied_by_uuid:
            rec_uuid_set = set(applied_by_uuid.keys())

        legacy_no_uuid = False
        if target_gpus is not None:
            live_uuids = {g: str(u).strip() for g, u in (target_uuids or {}).items() if g in target_gpus and str(u).strip()}
            if rec_uuid_set and live_uuids:
                missing_u = [f"GPU {g} ({u})" for g, u in sorted(live_uuids.items()) if u.lower() not in rec_uuid_set]
                if missing_u:
                    return (
                        False,
                        f"Soak receipt GPU UUIDs do not cover target {', '.join(missing_u)} "
                        "(cards changed or reordered); re-run a 30-min soak before persisting.",
                    )
                # Still verify any target GPU lacking a live UUID by index.
                unmapped = {g for g in target_gpus if g not in live_uuids}
                if unmapped:
                    rec_gpus = data.get("target_gpus")
                    if not isinstance(rec_gpus, list) or not unmapped.issubset({int(g) for g in rec_gpus}):
                        return False, f"Soak receipt GPUs {rec_gpus} do not cover target GPUs {sorted(target_gpus)}."
            else:
                if live_uuids and not rec_uuid_set:
                    legacy_no_uuid = True
                rec_gpus = data.get("target_gpus")
                if not isinstance(rec_gpus, list) or not set(target_gpus).issubset({int(g) for g in rec_gpus}):
                    return False, f"Soak receipt GPUs {rec_gpus} do not cover target GPUs {sorted(target_gpus)}."

        if p0_active is not None:
            if data.get("p0_active") != p0_active:
                return False, f"Soak receipt P0 state ({data.get('p0_active')}) does not match current P0 state ({p0_active})."

        def _lookup_entry(g: int) -> dict[str, Any] | None:
            live_u = str((target_uuids or {}).get(g) or "").strip().lower()
            if live_u and applied_by_uuid:
                return applied_by_uuid.get(live_u)
            if isinstance(applied, dict):
                ent = applied.get(str(g))
                if isinstance(ent, dict):
                    rec_u = str(ent.get("uuid") or "").strip().lower()
                    if live_u and rec_u and rec_u != live_u:
                        return None
                    return ent
            return None

        if expected_offsets and (isinstance(applied, dict) or applied_by_uuid):
            for g, (exp_gpc, exp_mem) in expected_offsets.items():
                entry = _lookup_entry(g)
                if not isinstance(entry, dict):
                    return False, f"Soak receipt lacks matching applied offset record for GPU {g}."
                got_gpc = int(entry.get("gpc_mhz") or 0)
                got_mem = int(entry.get("mem_mhz") or 0)
                if got_gpc < exp_gpc or got_mem < exp_mem:
                    return (
                        False,
                        f"Soak receipt GPU {g} soaked at +{got_gpc}/+{got_mem} MHz, below requested +{exp_gpc}/+{exp_mem} MHz. "
                        "Re-run a 30-min soak at the target profile before persisting.",
                    )
        if expected_pls:
            if not isinstance(applied, dict) and not applied_by_uuid:
                return False, "Soak receipt lacks applied_offsets power-limit records for requested persistence."
            for g, exp_pl in expected_pls.items():
                entry = _lookup_entry(g)
                if not isinstance(entry, dict) or entry.get("pl_w") is None:
                    return False, f"Soak receipt lacks recorded power limit (pl_w) for GPU {g}."
                got_pl = int(entry["pl_w"])
                if got_pl < int(exp_pl):
                    return (
                        False,
                        f"Soak receipt GPU {g} soaked at {got_pl}W, below requested {exp_pl}W. "
                        "Re-run a 30-min soak at the target power limit before persisting.",
                    )
        if expected_caps:
            if not isinstance(applied, dict) and not applied_by_uuid:
                return False, "Soak receipt lacks applied_offsets clock-cap records for requested persistence."
            for g, exp_cap in expected_caps.items():
                entry = _lookup_entry(g)
                if not isinstance(entry, dict):
                    return False, f"Soak receipt lacks applied record for GPU {g}."
                exp_c = int(exp_cap)
                raw_cap = entry.get("cap_mhz")
                if raw_cap is None:
                    if exp_c == 0 or exp_c > 1950:
                        return (
                            False,
                            f"Soak receipt GPU {g} lacks recorded cap_mhz; uncertified for "
                            f"{'unlocked' if exp_c == 0 else f'{exp_c} MHz'} cap. Re-run a 30-min soak.",
                        )
                    continue
                got_c = int(raw_cap)
                got_eff = float("inf") if got_c == 0 else float(got_c)
                exp_eff = float("inf") if exp_c == 0 else float(exp_c)
                if got_eff < exp_eff:
                    got_lbl = "unlocked" if got_c == 0 else f"{got_c} MHz"
                    exp_lbl = "unlocked" if exp_c == 0 else f"{exp_c} MHz"
                    return (
                        False,
                        f"Soak receipt GPU {g} soaked at cap {got_lbl}, below requested cap {exp_lbl}. "
                        "Re-run a 30-min soak at the target clock cap before persisting.",
                    )
        legacy_note = " (legacy index-only receipt; re-run soak to bind by GPU UUID)" if legacy_no_uuid else ""
        return True, f"Verified soak receipt from {data.get('timestamp_utc', 'unknown')} ({data.get('duration_s')}s, 0 Xids){legacy_note}."
    except Exception as ex:
        return False, f"Unreadable soak receipt: {ex}"
