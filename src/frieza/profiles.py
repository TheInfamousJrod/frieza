"""Generalized SM86 RTX 3090 power, V/F undervolt, and P0-safe GDDR6X profile manager."""
from __future__ import annotations

from dataclasses import dataclass, replace
import json
import os
from pathlib import Path
import subprocess
from typing import Any

from frieza.nvml import NVMLClient
from frieza.thermals import query_gpus

MAIN_SIMUL_MAX_W = 330
MAIN_SPRINT_MAX_W = 350
WORKER_MAX_W = 280
MIN_PL_W = 260
LOW_POWER_HARD_MIN_W = 180

MAX_GPC_OFFSET = 165
MAX_MEM_OFFSET_P2 = 2200
MAX_MEM_OFFSET_P0 = 1700
DEFAULT_P0_MEM_OFFSET = 1700
DEFAULT_P2_MEM_OFFSET = 2200
DEFAULT_WORKER_CAP_MHZ = 1830
MIN_CAP_MHZ = 1500
MAX_CAP_MHZ = 1980

CORE_PREAPPLY_MAX_C = 75
JUNC_PREAPPLY_MAX_C = 92
WORKER_IDLE_MAX_W = 45.0
WORKER_IDLE_MAX_UTIL = 5

SOAK_RECEIPT_PATH = Path.home() / ".config/frieza/soak_pass.json"
SYSTEMD_SERVICE_PATH = Path("/etc/systemd/system/frieza-gpu-profile.service")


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
    mem_default = DEFAULT_P0_MEM_OFFSET if p0_active else DEFAULT_P2_MEM_OFFSET
    mode = "P0" if p0_active else "P2"
    return {
        "stock": ProfileDef(
            name="stock",
            description="Stock V/F and memory clocks within simultaneous caps (Main 330W, Worker 260W).",
            main=GroupSpec(pl_w=330, gpc_mhz=0, cap_mhz=0, mem_mhz=0),
            worker=GroupSpec(pl_w=260, gpc_mhz=0, cap_mhz=0, mem_mhz=0),
            is_oc=False,
        ),
        "eco": ProfileDef(
            name="eco",
            description=f"Quiet efficiency ({mode} safe): Main 275W (+120/1920/M+{mem_default}), Worker 260W (+150/{DEFAULT_WORKER_CAP_MHZ}/M+{mem_default}).",
            main=GroupSpec(pl_w=275, gpc_mhz=120, cap_mhz=1920, mem_mhz=mem_default),
            worker=GroupSpec(pl_w=260, gpc_mhz=150, cap_mhz=DEFAULT_WORKER_CAP_MHZ, mem_mhz=mem_default),
        ),
        "balanced": ProfileDef(
            name="balanced",
            description=f"Daily tuned profile ({mode} safe): Main 310W (+120/1950/M+{mem_default}), Worker 280W (+150/{DEFAULT_WORKER_CAP_MHZ}/M+{mem_default}).",
            main=GroupSpec(pl_w=310, gpc_mhz=120, cap_mhz=1950, mem_mhz=mem_default),
            worker=GroupSpec(pl_w=280, gpc_mhz=150, cap_mhz=DEFAULT_WORKER_CAP_MHZ, mem_mhz=mem_default),
        ),
        "max": ProfileDef(
            name="max",
            description=f"Max simultaneous budget ({mode} safe): Main 330W (+120/1980/M+{mem_default}), Worker 280W (+150/{DEFAULT_WORKER_CAP_MHZ}/M+{mem_default}).",
            main=GroupSpec(pl_w=330, gpc_mhz=120, cap_mhz=1980, mem_mhz=mem_default),
            worker=GroupSpec(pl_w=280, gpc_mhz=150, cap_mhz=DEFAULT_WORKER_CAP_MHZ, mem_mhz=mem_default),
        ),
        "sprint": ProfileDef(
            name="sprint",
            description=f"Single-group sprint ({mode} safe 350W, +120/1980/M+{mem_default}); requires Worker GPUs idle.",
            main=GroupSpec(pl_w=350, gpc_mhz=120, cap_mhz=1980, mem_mhz=mem_default),
            worker=None,
            requires_worker_idle=True,
        ),
    }


def detect_p0_active() -> bool:
    for path in (Path("/etc/nvidia/nvidia-application-profiles-rc"), Path.home() / ".nv/nvidia-application-profiles-rc"):
        try:
            if path.exists() and "0x166c5e" in path.read_text(encoding="utf-8", errors="replace"):
                return True
        except OSError:
            pass
    return False


def parse_gpu_list(spec: str) -> tuple[int, ...]:
    if not spec.strip():
        return ()
    return tuple(int(x.strip()) for x in spec.split(",") if x.strip())


def auto_detect_3090_indices() -> tuple[int, ...]:
    rows, _ = query_gpus()
    return tuple(r["index"] for r in rows if "3090" in r["name"])


def validate_spec(
    role: str,
    spec: GroupSpec,
    is_sprint: bool,
    p0_active: bool,
    allow_low_power: bool = False,
    force_mem: bool = False,
) -> list[str]:
    """Validate power, clock cap, GPC offset, and P0/P2 -500 MHz memory guardrails."""
    warnings: list[str] = []
    max_w = MAIN_SPRINT_MAX_W if (role == "main" and is_sprint) else (MAIN_SIMUL_MAX_W if role == "main" else WORKER_MAX_W)
    floor_w = LOW_POWER_HARD_MIN_W if allow_low_power else MIN_PL_W
    if not (floor_w <= spec.pl_w <= max_w):
        hint = " (pass --allow-low-power to test below 260W; 210W causes severe decode drop on RTX 3090)" if spec.pl_w < MIN_PL_W else ""
        raise ValueError(f"{role} power limit {spec.pl_w}W outside [{floor_w}..{max_w}]W{hint}")
    if spec.pl_w < MIN_PL_W:
        warnings.append(f"{role} PL {spec.pl_w}W is below the 260W efficiency floor.")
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

    if spec.cap_mhz != 0 and not (MIN_CAP_MHZ <= spec.cap_mhz <= MAX_CAP_MHZ):
        raise ValueError(f"{role} clock cap {spec.cap_mhz} MHz outside [{MIN_CAP_MHZ}..{MAX_CAP_MHZ}]")
    return warnings


def check_preapply_safety(
    status_rows: list[dict[str, Any]],
    main_gpus: tuple[int, ...],
    worker_gpus: tuple[int, ...],
    prof: ProfileDef,
) -> tuple[bool, str]:
    target_set = set(main_gpus + worker_gpus)
    relevant = [g for g in status_rows if g["index"] in target_set]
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
                        f"sprint refused: Worker GPU {g['index']} is not idle (apps={len(apps)}, util={util}%, power={pwr}W).",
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


def apply_group(nvml: NVMLClient, gpu_ids: tuple[int, ...], spec: GroupSpec, dry_run: bool) -> list[str]:
    notes: list[str] = []
    steps = build_apply_steps(gpu_ids, spec)
    for step in steps:
        g = step["gpu"]
        if dry_run:
            if step["op"] == "power_limit":
                cap_s = f"210,{spec.cap_mhz} MHz" if spec.cap_mhz > 0 else "unlocked"
                notes.append(f"GPU {g}: PL={spec.pl_w}W -> CAP={cap_s} -> GPC=+{spec.gpc_mhz} / MEM=+{spec.mem_mhz} MHz")
            continue
        if step["op"] == "power_limit":
            subprocess.run(["nvidia-smi", "-i", str(g), "-pl", str(step["pl_w"])], check=True, stdout=subprocess.DEVNULL)
        elif step["op"] == "lock_clocks":
            subprocess.run(
                ["nvidia-smi", "-i", str(g), "-lgc", f"{step['min_mhz']},{step['max_mhz']}"],
                check=True,
                stdout=subprocess.DEVNULL,
            )
        elif step["op"] == "reset_clocks":
            subprocess.run(["nvidia-smi", "-i", str(g), "-rgc"], check=True, stdout=subprocess.DEVNULL)
        elif step["op"] == "offsets":
            api = nvml.set_offsets(g, step["gpc_mhz"], step["mem_mhz"])
            notes.append(f"GPU {g}: offsets applied via NVML {api} API (+{step['gpc_mhz']} / +{step['mem_mhz']} MHz)")
    return notes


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
    try:
        wset = set(worker_gpus)
        advisories: list[str] = []
        for r in rows:
            r["role"] = "worker" if r["index"] in wset else "main"
            if nvml is not None and not r["needs_reset"]:
                go, mo, pl = nvml.read_offsets(r["index"])
                r["gpc_offset_mhz"] = go
                r["mem_offset_mhz"] = mo
                r["pl_nvml_w"] = pl
            else:
                r["gpc_offset_mhz"] = None
                r["mem_offset_mhz"] = None
                r["pl_nvml_w"] = None
            if r.get("pwr_cap_active") and (r.get("util_pct") or 0) >= 80:
                advisories.append(
                    f"GPU {r['index']} reports active SW_PWR_CAP; consider clamping clock cap to 1830 MHz to drop VRAM junction heat."
                )
        main_w = round(sum(r["power_w"] or 0.0 for r in rows if r["role"] == "main"), 1)
        worker_w = round(sum(r["power_w"] or 0.0 for r in rows if r["role"] == "worker"), 1)
        return {
            "p0_active": detect_p0_active(),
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
    worker_cap: int | None = None,
) -> tuple[GroupSpec, GroupSpec | None]:
    has_override = any(v is not None for v in (mem, main_mem, worker_mem, worker_cap))
    if not prof.is_oc and has_override:
        raise ValueError("Custom memory/cap overrides cannot be combined with 'stock'.")
    m_mem = main_mem if main_mem is not None else (mem if mem is not None else prof.main.mem_mhz)
    m_spec = replace(prof.main, mem_mhz=m_mem)
    w_spec = prof.worker
    if w_spec is not None:
        wm = worker_mem if worker_mem is not None else (mem if mem is not None else w_spec.mem_mhz)
        wc = worker_cap if worker_cap is not None else w_spec.cap_mhz
        w_spec = replace(w_spec, mem_mhz=wm, cap_mhz=wc)
    return m_spec, w_spec


def generate_systemd_unit(
    frieza_bin: str,
    profile_name: str,
    main_gpus: tuple[int, ...],
    worker_gpus: tuple[int, ...],
    mem_mhz: int | None = None,
    worker_cap: int | None = None,
) -> str:
    args = [frieza_bin, "profile", profile_name, "--main-gpus", ",".join(str(g) for g in main_gpus)]
    if worker_gpus:
        args += ["--worker-gpus", ",".join(str(g) for g in worker_gpus)]
    if mem_mhz is not None:
        args += ["--mem", str(mem_mhz)]
    if worker_cap is not None:
        args += ["--worker-cap", str(worker_cap)]
    exec_line = " ".join(args)
    return (
        "[Unit]\n"
        "Description=Frieza RTX 3090 GPU Profile\n"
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


def has_valid_soak_receipt(path: Path = SOAK_RECEIPT_PATH) -> tuple[bool, str]:
    if not path.exists():
        return False, "No 30-min soak pass receipt found. Run `frieza soak --duration 1800` first (or pass --force-without-soak)."
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if data.get("passed") and float(data.get("duration_s", 0)) >= 1800 and int(data.get("new_xids", 1)) == 0:
            return True, f"Verified soak receipt from {data.get('timestamp_utc', 'unknown')} ({data.get('duration_s')}s, 0 Xids)."
    except Exception as ex:
        return False, f"Unreadable soak receipt: {ex}"
    return False, "Latest soak receipt did not meet the >= 1800s, 0-Xid pass bar."
