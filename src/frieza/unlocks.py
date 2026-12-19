"""Dry-run-first unlock appliers, external upstream builders, and read-only VBIOS advisory.

Third-party kernel unlocks (Zagitta/gpu-unlock and NVIDIA open-gpu-kernel-modules
with aikitoria/QuixiAI BAR1-P2P patches) are NOT vendored in this Apache-2.0
repository. Frieza emits clean commands or scripts that fetch and build them
directly from upstream on the user's machine with explicit attribution.
"""
from __future__ import annotations

from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import subprocess
from typing import Any

from frieza.bootloaders import apply_kernel_params, detect_bootloader, plan_kernel_params
from frieza.distros import build_prereqs_command, detect_distro, plan_gpu_unlock_initramfs
from frieza.probe import run_probe

P0_PROFILE_JSON = (
    json.dumps(
        {
            "reference": "https://docs.nvidia.com/XFree86/Linux-x86_64/",
            "profiles": [
                {
                    "name": "FriezaCudaP0",
                    "settings": [{"key": "0x166c5e", "value": 0}],
                }
            ],
            "rules": [
                {
                    "pattern": {"feature": "true", "matches": ""},
                    "profile": "FriezaCudaP0",
                }
            ],
        },
        indent=2,
    )
    + "\n"
)

REBAR_MODPROBE_PATH = Path("/etc/modprobe.d/99-frieza-rebar.conf")
REBAR_MODPROBE_CONTENT = "options nvidia NVreg_EnableResizableBar=1\n"
CPU_PERF_SERVICE_PATH = Path("/etc/systemd/system/frieza-cpu-performance.service")


def apply_p0_unlock(system: bool = False, dry_run: bool = True, revert: bool = False) -> dict[str, Any]:
    target = Path("/etc/nvidia/nvidia-application-profiles-rc") if system else (Path.home() / ".nv/nvidia-application-profiles-rc")
    notes = [
        "CUDA P0 lifts memory base clock from P2 (9,501 MHz) to P0 (9,751 MHz) = +250 MHz real (+500 MHz effective).",
        "Reduce any existing P2 memory offset by 500 MHz before applying P0 (e.g., +2200 P2 -> +1700 P0).",
        "For Docker workloads, bind-mount the single file: -v /etc/nvidia/nvidia-application-profiles-rc:/etc/nvidia/nvidia-application-profiles-rc:ro",
    ]
    if revert:
        if dry_run:
            return {"status": "dry-run", "action": "remove", "target": str(target), "notes": notes}
        if target.exists():
            target.unlink()
        return {"status": "reverted", "target": str(target), "notes": notes}

    if system and not dry_run and os.geteuid() != 0:
        raise PermissionError("System-wide /etc/nvidia P0 profile requires root (run with sudo or omit --system).")

    if dry_run:
        return {
            "status": "dry-run",
            "target": str(target),
            "preview": P0_PROFILE_JSON,
            "requires_sudo": system,
            "notes": notes,
        }

    if target.exists():
        ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        shutil.copy2(target, target.with_suffix(f".{ts}.bak"))
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(P0_PROFILE_JSON, encoding="utf-8")
    return {"status": "unlocked", "target": str(target), "requires_sudo": system, "notes": notes}


def apply_rebar_modprobe(dry_run: bool = True, revert: bool = False) -> dict[str, Any]:
    if revert:
        if dry_run:
            return {"status": "dry-run", "action": "remove", "target": str(REBAR_MODPROBE_PATH)}
        if os.geteuid() != 0:
            raise PermissionError("Removing modprobe config requires root.")
        if REBAR_MODPROBE_PATH.exists():
            REBAR_MODPROBE_PATH.unlink()
        return {"status": "reverted", "target": str(REBAR_MODPROBE_PATH)}

    if dry_run:
        return {
            "status": "dry-run",
            "target": str(REBAR_MODPROBE_PATH),
            "preview": REBAR_MODPROBE_CONTENT,
            "requires_reboot": True,
            "notes": ["Ensure Above 4G Decoding and Re-Size BAR are enabled in BIOS before rebooting."],
        }
    if os.geteuid() != 0:
        raise PermissionError("Writing /etc/modprobe.d requires root.")
    REBAR_MODPROBE_PATH.write_text(REBAR_MODPROBE_CONTENT, encoding="utf-8")
    return {
        "status": "applied_reboot_required",
        "target": str(REBAR_MODPROBE_PATH),
        "notes": ["Reboot to activate NVreg_EnableResizableBar=1."],
    }


def apply_cpu_governor(dry_run: bool = True, persist: bool = False) -> dict[str, Any]:
    gov_paths = sorted(Path("/sys/devices/system/cpu").glob("cpu[0-9]*/cpufreq/scaling_governor"))
    epp_paths = sorted(Path("/sys/devices/system/cpu").glob("cpu[0-9]*/cpufreq/energy_performance_preference"))
    unit_text = (
        "[Unit]\n"
        "Description=Frieza CPU Performance Governor\n"
        "After=multi-user.target\n\n"
        "[Service]\n"
        "Type=oneshot\n"
        "ExecStart=/bin/sh -c 'for f in /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor; do [ -w \"$f\" ] && echo performance > \"$f\"; done; for f in /sys/devices/system/cpu/cpu*/cpufreq/energy_performance_preference; do [ -w \"$f\" ] && echo performance > \"$f\"; done'\n"
        "RemainAfterExit=yes\n\n"
        "[Install]\n"
        "WantedBy=multi-user.target\n"
    )
    if dry_run:
        return {
            "status": "dry-run",
            "governor_nodes": len(gov_paths),
            "epp_nodes": len(epp_paths),
            "persist_unit": str(CPU_PERF_SERVICE_PATH) if persist else "",
            "preview": unit_text if persist else "Set scaling_governor=performance and EPP=performance",
        }
    if os.geteuid() != 0:
        raise PermissionError("Setting CPU scaling governor requires root.")
    for p in gov_paths:
        try:
            p.write_text("performance\n", encoding="utf-8")
        except OSError:
            pass
    for p in epp_paths:
        try:
            p.write_text("performance\n", encoding="utf-8")
        except OSError:
            pass
    if persist:
        CPU_PERF_SERVICE_PATH.write_text(unit_text, encoding="utf-8")
        subprocess.run(["systemctl", "daemon-reload"], check=True)
        subprocess.run(["systemctl", "enable", "--now", CPU_PERF_SERVICE_PATH.name], check=True)
    return {"status": "unlocked", "governor_nodes": len(gov_paths), "epp_nodes": len(epp_paths), "persisted": persist}


def plan_or_apply_kernel_flags(dry_run: bool = True, include_pci_realloc: bool | None = None) -> dict[str, Any]:
    probe = run_probe()
    distro = detect_distro("/")
    bl = detect_bootloader("/", distro_family=distro.family, distro_id=distro.id)
    count_3090 = sum(1 for g in probe["gpus"] if g.get("is_3090"))
    params = ["iommu=pt", "pcie_aspm=off"]
    if include_pci_realloc is True or (include_pci_realloc is None and count_3090 >= 4):
        params.append("pci=realloc=on")

    existing = ""
    cfg_p = Path(bl.config_path)
    if cfg_p.exists() and cfg_p.is_file():
        existing = cfg_p.read_text(encoding="utf-8", errors="replace")

    plan = plan_kernel_params(bl, probe["boot"]["cmdline"], tuple(params), existing_file_text=existing)
    res = apply_kernel_params(plan, dry_run=dry_run)
    res["bootloader"] = bl.kind
    res["params"] = params
    res["notes"] = list(plan.notes) + [plan.backup_note]
    return res


def plan_tensor_unlock(probe: dict[str, Any] | None = None) -> dict[str, Any]:
    data = probe or run_probe()
    distro = detect_distro("/")
    g3090 = [g for g in data["gpus"] if g.get("is_3090") and g["pci_bus_id"] != "n/a"]
    targets = ",".join(f"{g['pci_bus_id']}:0x88888888:0x8" for g in g3090)
    mk_text = ""
    mk_path = Path("/etc/mkinitcpio.conf")
    if mk_path.exists():
        mk_text = mk_path.read_text(encoding="utf-8", errors="replace")
    init_plan = plan_gpu_unlock_initramfs(distro, mkinitcpio_text=mk_text)
    cmds = [
        build_prereqs_command(distro),
        "git clone https://github.com/Zagitta/gpu-unlock.git /tmp/gpu-unlock",
        "cd /tmp/gpu-unlock && make  # Follow upstream README to build/install DKMS + firmware package",
    ]
    if targets:
        cmds.append(f"# Kernel parameter (add via `frieza apply kernel-flags` or bootloader): gpu_unlock.targets={targets}")
    cmds.extend(init_plan.commands)
    return {
        "upstream_repo": "https://github.com/Zagitta/gpu-unlock",
        "targets_param": f"gpu_unlock.targets={targets}" if targets else "",
        "secure_boot": data.get("secure_boot", "unknown"),
        "initramfs_tool": init_plan.tool,
        "initramfs_config": init_plan.config_path,
        "commands": cmds,
        "verify_commands": list(init_plan.verify_commands) + ["query-tensor-rates || true"],
        "notes": list(init_plan.notes)
        + ["External upstream build (not vendored in Frieza) to keep licensing cleanly separated."],
    }


def plan_p2p_driver(probe: dict[str, Any] | None = None) -> dict[str, Any]:
    data = probe or run_probe()
    distro = detect_distro("/")
    ver = data.get("driver", {}).get("version") or "<YOUR_DRIVER_VERSION>"
    cmds = [
        build_prereqs_command(distro),
        f"git clone --depth 1 --branch {ver} https://github.com/NVIDIA/open-gpu-kernel-modules.git /tmp/nvidia-open-p2p",
        "# Apply aikitoria (NVLink4 + BAR1-P2P) and QuixiAI (WRX80 CNS / p2p_caps) patches matching your driver tag.",
        "# Upstream refs: https://github.com/aikitoria/open-gpu-kernel-modules  and  https://github.com/QuixiAI",
        "cd /tmp/nvidia-open-p2p && make -j$(nproc) modules NV_EXCLUDE_BUILD_MODULES=''",
        "sudo mkdir -p /lib/modules/$(uname -r)/updates/nvidia-frieza-p2p",
        "sudo cp kernel-open/*.ko /lib/modules/$(uname -r)/updates/nvidia-frieza-p2p/",
        "sudo depmod -a && sudo update-initramfs -u -k $(uname -r)  # or mkinitcpio -P / dracut",
    ]
    return {
        "driver_version": ver,
        "secure_boot": data.get("secure_boot", "unknown"),
        "commands": cmds,
        "notes": [
            "Installing into updates/nvidia-frieza-p2p/ leaves stock Ubuntu/distro kernel modules intact as a clean rollback.",
            "Rebuild after every kernel update (create a small rebuild script in your home directory).",
            "For multi-GPU vLLM/SGLang runs on P2P drivers, pass NCCL_P2P_LEVEL=SYS.",
        ],
    }


def build_vbios_guide(probe: dict[str, Any] | None = None) -> dict[str, Any]:
    data = probe or run_probe()
    cards = []
    for g in data["gpus"]:
        if not g.get("is_3090"):
            continue
        bar1 = g.get("bar1_mib")
        cards.append(
            {
                "index": g["index"],
                "pci_bus_id": g["pci_bus_id"],
                "name": g["name"],
                "pci_id": g.get("pci_id", ""),
                "subsystem_id": g.get("subsystem_id", ""),
                "vbios": g.get("vbios", "unknown"),
                "bar1_mib": bar1,
                "needs_rebar_vbios": (bar1 is not None and bar1 <= 256),
            }
        )
    return {
        "read_only": True,
        "cards": cards,
        "steps": [
            "1. Frieza never executes nvflash or modifies GPU firmware automatically.",
            "2. First enable Above 4G Decoding and Re-Size BAR in motherboard BIOS (plus Native UEFI, Launch CSM Disabled, ACS Disabled).",
            "3. Only if BAR1 remains 256 MiB after BIOS + NVreg_EnableResizableBar=1, back up each GPU's current ROM: sudo nvflash --index=<N> --save backup_gpu<N>.rom",
            "4. Match any official OEM ReBAR VBIOS strictly to the exact PCI Subsystem ID shown above.",
            "5. Keep stock backups on two separate drives before flashing one card at a time.",
        ],
    }
