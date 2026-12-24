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

from frieza.bootloaders import apply_kernel_params, detect_bootloader, plan_kernel_params, revert_kernel_params
from frieza.distros import build_prereqs_command, detect_distro, plan_gpu_unlock_initramfs
from frieza.probe import run_probe
from frieza.thermals import is_root, resolve_user_home

P0_PROFILE_JSON = (
    json.dumps(
        {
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
RELAXED_ORDERING_MODPROBE_PATH = Path("/etc/modprobe.d/99-frieza-relaxed-ordering.conf")
RELAXED_ORDERING_CONTENT = "options nvidia NVreg_EnablePCIERelaxedOrderingMode=1\n"
PERSISTENCED_DROPIN_PATH = Path("/etc/systemd/system/nvidia-persistenced.service.d/99-frieza-persistence.conf")
MEMLOCK_LIMITS_PATH = Path("/etc/security/limits.d/99-frieza-memlock.conf")
SHM_HUGEPAGES_SERVICE_PATH = Path("/etc/systemd/system/frieza-shm-hugepages.service")
CPU_PERF_SERVICE_PATH = Path("/etc/systemd/system/frieza-cpu-performance.service")


def _merge_p0_json(existing_text: str) -> str:
    """Merge FriezaCudaP0 profile and rule into existing NVIDIA app-profiles rc JSON."""
    base = json.loads(P0_PROFILE_JSON)
    if not existing_text.strip():
        return P0_PROFILE_JSON
    data = json.loads(existing_text)
    if not isinstance(data, dict):
        raise ValueError("Existing nvidia-application-profiles-rc is not a JSON object; refusing to overwrite.")
    profiles = list(data.get("profiles") or [])
    rules = list(data.get("rules") or [])
    profiles = [p for p in profiles if not (isinstance(p, dict) and p.get("name") == "FriezaCudaP0")]
    rules = [r for r in rules if not (isinstance(r, dict) and r.get("profile") == "FriezaCudaP0")]
    profiles.extend(base["profiles"])
    rules.extend(base["rules"])
    data["profiles"] = profiles
    data["rules"] = rules
    # Remove any unknown top-level "reference" key; libcuda rejects the file if present.
    data.pop("reference", None)
    return json.dumps(data, indent=2) + "\n"


def _strip_p0_json(existing_text: str) -> tuple[str | None, bool]:
    """Remove only FriezaCudaP0 from JSON; return (new_text_or_None_if_empty, found)."""
    data = json.loads(existing_text)
    if not isinstance(data, dict):
        return existing_text, False
    profiles = list(data.get("profiles") or [])
    rules = list(data.get("rules") or [])
    new_profiles = [p for p in profiles if not (isinstance(p, dict) and p.get("name") == "FriezaCudaP0")]
    new_rules = [r for r in rules if not (isinstance(r, dict) and r.get("profile") == "FriezaCudaP0")]
    found = len(new_profiles) != len(profiles) or len(new_rules) != len(rules)
    if not new_profiles and not new_rules:
        return None, found
    data["profiles"] = new_profiles
    data["rules"] = new_rules
    return json.dumps(data, indent=2) + "\n", found


def _initramfs_rebuild_cmd(initramfs: str) -> str:
    if initramfs == "mkinitcpio":
        return "sudo mkinitcpio -P"
    if initramfs == "dracut":
        return "sudo dracut --regenerate-all --force"
    if initramfs == "initramfs-tools":
        return "sudo update-initramfs -u -k $(uname -r)"
    if initramfs == "declarative":
        return "# NixOS: rebuild declaratively with sudo nixos-rebuild switch"
    return "# Rebuild your distro initramfs before rebooting"


def apply_p0_unlock(system: bool = False, dry_run: bool = True, revert: bool = False) -> dict[str, Any]:
    target = (
        Path("/etc/nvidia/nvidia-application-profiles-rc")
        if system
        else (resolve_user_home() / ".nv/nvidia-application-profiles-rc")
    )
    docker_note = (
        "For Docker workloads, bind-mount this file read-only: -v /etc/nvidia/nvidia-application-profiles-rc:/etc/nvidia/nvidia-application-profiles-rc:ro"
        if system
        else "For Docker workloads, apply the system profile (`sudo frieza apply p0-unlock --system --yes`), then bind-mount: -v /etc/nvidia/nvidia-application-profiles-rc:/etc/nvidia/nvidia-application-profiles-rc:ro"
    )
    notes = [
        "CUDA P0 lifts memory base clock from P2 (9,501 MHz) to P0 (9,751 MHz) = +250 MHz real (+500 MHz effective).",
        "Reduce any existing P2 memory offset by 500 MHz before applying P0 (e.g., +2200 P2 -> +1700 P0).",
        docker_note,
    ]
    if revert:
        if system and not dry_run and not is_root():
            raise PermissionError("Reverting system-wide /etc/nvidia P0 profile requires root (sudo).")
        if dry_run:
            return {"status": "dry-run", "action": "remove FriezaCudaP0", "target": str(target), "notes": notes}
        if target.exists():
            txt = target.read_text(encoding="utf-8", errors="replace")
            try:
                remaining, found = _strip_p0_json(txt)
            except Exception as ex:
                raise ValueError(f"Could not parse {target} to safely remove only FriezaCudaP0: {ex}") from ex
            if found:
                ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
                shutil.copy2(target, target.with_suffix(f".{ts}.bak"))
                if remaining is None:
                    target.unlink()
                else:
                    target.write_text(remaining, encoding="utf-8")
        return {"status": "reverted", "target": str(target), "notes": notes}

    if system and not dry_run and not is_root():
        raise PermissionError("System-wide /etc/nvidia P0 profile requires root (run with sudo or omit --system).")

    existing_text = target.read_text(encoding="utf-8", errors="replace") if target.exists() else ""
    merged_json = _merge_p0_json(existing_text)

    if dry_run:
        return {
            "status": "dry-run",
            "target": str(target),
            "preview": merged_json,
            "requires_sudo": system,
            "notes": notes,
        }

    if target.exists():
        ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        shutil.copy2(target, target.with_suffix(f".{ts}.bak"))
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(merged_json, encoding="utf-8")
    if not system:
        from frieza.thermals import chown_to_invoking_user

        chown_to_invoking_user(target)
    return {"status": "unlocked", "target": str(target), "requires_sudo": system, "notes": notes}


def apply_rebar_modprobe(dry_run: bool = True, revert: bool = False) -> dict[str, Any]:
    distro = detect_distro("/")
    init_cmd = _initramfs_rebuild_cmd(distro.initramfs)
    if revert:
        if dry_run:
            return {
                "status": "dry-run",
                "action": "remove",
                "target": str(REBAR_MODPROBE_PATH),
                "notes": [f"Rebuild initramfs after removal: {init_cmd}"],
            }
        if not is_root():
            raise PermissionError("Removing modprobe config requires root.")
        if REBAR_MODPROBE_PATH.exists():
            REBAR_MODPROBE_PATH.unlink()
        return {
            "status": "reverted",
            "target": str(REBAR_MODPROBE_PATH),
            "notes": [f"Rebuild initramfs and reboot: {init_cmd}"],
        }

    if dry_run:
        return {
            "status": "dry-run",
            "target": str(REBAR_MODPROBE_PATH),
            "preview": REBAR_MODPROBE_CONTENT,
            "requires_reboot": True,
            "notes": [
                "Ensure Above 4G Decoding and Re-Size BAR are enabled in BIOS before rebooting.",
                f"Rebuild initramfs so early-load picks up the option: {init_cmd}",
            ],
        }
    if not is_root():
        raise PermissionError("Writing /etc/modprobe.d requires root.")
    backup_path = ""
    if REBAR_MODPROBE_PATH.exists():
        ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        bpath = REBAR_MODPROBE_PATH.with_name(f"{REBAR_MODPROBE_PATH.name}.{ts}.bak")
        shutil.copy2(REBAR_MODPROBE_PATH, bpath)
        backup_path = str(bpath)
    REBAR_MODPROBE_PATH.parent.mkdir(parents=True, exist_ok=True)
    REBAR_MODPROBE_PATH.write_text(REBAR_MODPROBE_CONTENT, encoding="utf-8")
    return {
        "status": "applied_reboot_required",
        "target": str(REBAR_MODPROBE_PATH),
        "backup": backup_path,
        "notes": [f"Run `{init_cmd}` and reboot to activate NVreg_EnableResizableBar=1."],
    }


def apply_cpu_governor(dry_run: bool = True, persist: bool = False, revert: bool = False) -> dict[str, Any]:
    gov_paths = sorted(Path("/sys/devices/system/cpu").glob("cpu[0-9]*/cpufreq/scaling_governor"))
    epp_paths = sorted(Path("/sys/devices/system/cpu").glob("cpu[0-9]*/cpufreq/energy_performance_preference"))
    if revert:
        if dry_run:
            return {
                "status": "dry-run",
                "action": "revert",
                "persist_unit": str(CPU_PERF_SERVICE_PATH),
                "preview": "Restore schedutil/powersave governor, balance_performance EPP, and remove frieza-cpu-performance.service.",
            }
        if not is_root():
            raise PermissionError("Reverting CPU scaling governor requires root.")
        if CPU_PERF_SERVICE_PATH.exists():
            subprocess.run(["systemctl", "disable", CPU_PERF_SERVICE_PATH.name], check=False)
            CPU_PERF_SERVICE_PATH.unlink()
            subprocess.run(["systemctl", "daemon-reload"], check=True)
        for p in gov_paths:
            avail_p = p.parent / "scaling_available_governors"
            avail = avail_p.read_text(encoding="utf-8", errors="replace").split() if avail_p.exists() else []
            choice = next((g for g in ("schedutil", "ondemand", "powersave") if g in avail), "")
            if choice:
                try:
                    p.write_text(choice + "\n", encoding="utf-8")
                except OSError:
                    pass
        for p in epp_paths:
            try:
                p.write_text("balance_performance\n", encoding="utf-8")
            except OSError:
                pass
        return {"status": "reverted", "governor_nodes": len(gov_paths), "epp_nodes": len(epp_paths)}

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
    if not is_root():
        raise PermissionError("Setting CPU scaling governor requires root.")
    written = 0
    for p in gov_paths:
        try:
            p.write_text("performance\n", encoding="utf-8")
            written += 1
        except OSError:
            pass
    for p in epp_paths:
        try:
            p.write_text("performance\n", encoding="utf-8")
            written += 1
        except OSError:
            pass
    if written == 0:
        raise RuntimeError("No writable CPU frequency governor nodes found (normal inside containers or VMs).")
    if persist:
        CPU_PERF_SERVICE_PATH.write_text(unit_text, encoding="utf-8")
        subprocess.run(["systemctl", "daemon-reload"], check=True)
        subprocess.run(["systemctl", "enable", "--now", CPU_PERF_SERVICE_PATH.name], check=True)
    return {"status": "unlocked", "governor_nodes": len(gov_paths), "epp_nodes": len(epp_paths), "persisted": persist}


def plan_or_apply_kernel_flags(
    dry_run: bool = True,
    include_pci_realloc: bool | None = None,
    revert: bool = False,
) -> dict[str, Any]:
    probe = run_probe()
    distro = detect_distro("/")
    bl = detect_bootloader("/", distro_family=distro.family, distro_id=distro.id)
    count_3090 = sum(1 for g in probe["gpus"] if g.get("is_3090"))
    params = ["iommu=pt", "pcie_aspm.policy=performance"]
    if include_pci_realloc is True or (include_pci_realloc is None and count_3090 >= 4) or revert:
        params.append("pci=realloc=on")

    if revert:
        # Strip both current pcie_aspm.policy=performance and legacy pcie_aspm=off on revert.
        revert_params = list(params) + ["pcie_aspm=off"]
        res = revert_kernel_params(bl, tuple(revert_params), dry_run=dry_run)
        res["bootloader"] = bl.kind
        res["params"] = revert_params
        return res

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
    explicit_targets = ",".join(f"{g['pci_bus_id']}:0x88888888:0x8" for g in g3090)
    mk_text = ""
    mk_path = Path("/etc/mkinitcpio.conf")
    if mk_path.exists():
        mk_text = mk_path.read_text(encoding="utf-8", errors="replace")
    init_plan = plan_gpu_unlock_initramfs(distro, mkinitcpio_text=mk_text)
    cmds = [
        build_prereqs_command(distro),
        "WORKDIR=$(mktemp -d) && git clone https://github.com/Zagitta/gpu-unlock.git \"$WORKDIR/gpu-unlock\"",
        "(cd \"$WORKDIR/gpu-unlock\" && sudo make install)  # Installs DKMS and early-load configuration per upstream README",
        "# Kernel parameter (recommended upstream): gpu_unlock.targets=all",
    ]
    if distro.initramfs == "initramfs-tools":
        cmds.append("grep -qxF gpu_unlock /etc/initramfs-tools/modules || echo gpu_unlock | sudo tee -a /etc/initramfs-tools/modules")
        cmds.append("sudo update-initramfs -u -k $(uname -r)")
    else:
        cmds.extend(init_plan.commands)
    cmds.append('rm -rf "$WORKDIR"')
    notes = list(init_plan.notes)
    if explicit_targets:
        notes.append(f"Per-BDF override alternative if restricting to 3090s only: gpu_unlock.targets={explicit_targets}")
    notes.append("External upstream build (not vendored in Frieza) to keep licensing cleanly separated.")
    return {
        "upstream_repo": "https://github.com/Zagitta/gpu-unlock",
        "targets_param": "gpu_unlock.targets=all",
        "explicit_targets_param": f"gpu_unlock.targets={explicit_targets}" if explicit_targets else "",
        "secure_boot": data.get("secure_boot", "unknown"),
        "initramfs_tool": init_plan.tool,
        "initramfs_config": init_plan.config_path,
        "initramfs_content": init_plan.new_content,
        "commands": cmds,
        "verify_commands": list(init_plan.verify_commands) + ["journalctl -k -b | grep 'gpu_unlock: unlocked'", "./frieza bench"],
        "notes": notes,
    }


def plan_p2p_driver(probe: dict[str, Any] | None = None) -> dict[str, Any]:
    data = probe or run_probe()
    distro = detect_distro("/")
    ver = data.get("driver", {}).get("version") or "<YOUR_DRIVER_VERSION>"
    init_cmd = _initramfs_rebuild_cmd(distro.initramfs)
    dkms_conf = (
        f'PACKAGE_NAME="nvidia-frieza-p2p"\n'
        f'PACKAGE_VERSION="{ver}"\n'
        'BUILT_MODULE_NAME[0]="nvidia"\n'
        'DEST_MODULE_LOCATION[0]="/updates/dkms"\n'
        'MAKE[0]="make -j$(nproc) modules KERNELRELEASE=${kernelver} NV_EXCLUDE_BUILD_MODULES=\'\'"\n'
        'AUTOINSTALL="yes"\n'
    )
    cmds = [
        build_prereqs_command(distro),
        f"WORKDIR=$(mktemp -d) && git clone --depth 1 --branch {ver} https://github.com/NVIDIA/open-gpu-kernel-modules.git \"$WORKDIR/nvidia-open-p2p\"",
        "# Fetch and apply the NVLink4 + BAR1-P2P patch matching your exact driver tag:",
        "# Upstream refs: https://github.com/aikitoria/open-gpu-kernel-modules  and  https://github.com/QuixiAI",
        "cd \"$WORKDIR/nvidia-open-p2p\" && git apply /path/to/<driver-matching-p2p>.patch",
        "make -j$(nproc) modules KERNELRELEASE=$(uname -r) NV_EXCLUDE_BUILD_MODULES=''",
        "sudo mkdir -p /lib/modules/$(uname -r)/updates/nvidia-frieza-p2p",
        "sudo cp kernel-open/*.ko /lib/modules/$(uname -r)/updates/nvidia-frieza-p2p/",
        f"sudo depmod -a && {init_cmd}",
        'rm -rf "$WORKDIR"',
    ]
    return {
        "driver_version": ver,
        "secure_boot": data.get("secure_boot", "unknown"),
        "dkms_template": dkms_conf,
        "commands": cmds,
        "notes": [
            "Installing into updates/nvidia-frieza-p2p/ (or /updates/dkms via DKMS) leaves stock distro kernel modules intact as a clean rollback.",
            "Optional DKMS rebuild on kernel updates: place dkms.conf in /usr/src/nvidia-frieza-p2p-<ver>/ with KERNELRELEASE=${kernelver}.",
            "On Secure Boot systems, enroll your MOK key (`mokutil --import`) before rebooting with unsigned custom modules.",
            "For multi-GPU vLLM/SGLang runs on P2P drivers, pass NCCL_P2P_LEVEL=SYS.",
        ],
    }


def _has_persistenced_user() -> bool:
    try:
        import pwd

        pwd.getpwnam("nvidia-persistenced")
        return True
    except (ImportError, KeyError):
        return False


def apply_persistence_mode(dry_run: bool = True, persist: bool = False, revert: bool = False) -> dict[str, Any]:
    user_flag = " --user nvidia-persistenced" if _has_persistenced_user() else ""
    dropin = (
        "[Service]\n"
        "ExecStart=\n"
        f"ExecStart=/usr/bin/nvidia-persistenced{user_flag} --persistence-mode --verbose\n"
    )
    if revert:
        if dry_run:
            return {
                "status": "dry-run",
                "action": "revert",
                "target": str(PERSISTENCED_DROPIN_PATH),
                "preview": "Remove 99-frieza-persistence.conf drop-in, restart nvidia-persistenced, and run nvidia-smi -pm 0.",
            }
        if not is_root():
            raise PermissionError("Reverting GPU persistence mode requires root.")
        if PERSISTENCED_DROPIN_PATH.exists():
            PERSISTENCED_DROPIN_PATH.unlink()
            subprocess.run(["systemctl", "daemon-reload"], check=True)
            subprocess.run(["systemctl", "restart", "nvidia-persistenced.service"], check=False)
        subprocess.run(["nvidia-smi", "-pm", "0"], check=False, stdout=subprocess.DEVNULL)
        return {"status": "reverted", "target": str(PERSISTENCED_DROPIN_PATH)}

    notes = [
        "Persistence mode keeps GPU clocks, fan curves, and power limits stable between short inference runs.",
        "If your distro runs nvidia-persistenced with --no-persistence-mode, --persist installs a systemd drop-in override.",
    ]
    if dry_run:
        return {
            "status": "dry-run",
            "target": str(PERSISTENCED_DROPIN_PATH) if persist else "nvidia-smi -pm 1",
            "preview": dropin if persist else "nvidia-smi -pm 1",
            "notes": notes,
        }
    if not is_root():
        raise PermissionError("Enabling GPU persistence mode requires root.")
    subprocess.run(["nvidia-smi", "-pm", "1"], check=True, stdout=subprocess.DEVNULL)
    if persist:
        PERSISTENCED_DROPIN_PATH.parent.mkdir(parents=True, exist_ok=True)
        PERSISTENCED_DROPIN_PATH.write_text(dropin, encoding="utf-8")
        subprocess.run(["systemctl", "daemon-reload"], check=True)
        subprocess.run(["systemctl", "enable", "--now", "nvidia-persistenced.service"], check=False)
        subprocess.run(["systemctl", "restart", "nvidia-persistenced.service"], check=False)
    return {"status": "unlocked", "target": str(PERSISTENCED_DROPIN_PATH) if persist else "nvidia-smi -pm 1", "persisted": persist, "notes": notes}


def apply_host_shm_memlock(dry_run: bool = True, persist: bool = False, revert: bool = False) -> dict[str, Any]:
    limits_txt = "* soft memlock unlimited\n* hard memlock unlimited\nroot soft memlock unlimited\nroot hard memlock unlimited\n"
    unit_text = (
        "[Unit]\n"
        "Description=Frieza /dev/shm 2 MiB transparent hugepages\n"
        "After=local-fs.target\n"
        "Before=docker.service\n\n"
        "[Service]\n"
        "Type=oneshot\n"
        "ExecStart=/bin/sh -c 'mount -o remount,huge=within_size /dev/shm'\n"
        "RemainAfterExit=yes\n\n"
        "[Install]\n"
        "WantedBy=multi-user.target\n"
    )
    if revert:
        if dry_run:
            return {
                "status": "dry-run",
                "action": "revert",
                "target": str(MEMLOCK_LIMITS_PATH),
                "persist_unit": str(SHM_HUGEPAGES_SERVICE_PATH),
                "preview": "Remove 99-frieza-memlock.conf, disable/remove frieza-shm-hugepages.service if present, and remount /dev/shm with huge=never.",
            }
        if not is_root():
            raise PermissionError("Reverting /dev/shm and memlock limits requires root.")
        if MEMLOCK_LIMITS_PATH.exists():
            MEMLOCK_LIMITS_PATH.unlink()
        if SHM_HUGEPAGES_SERVICE_PATH.exists():
            subprocess.run(["systemctl", "disable", SHM_HUGEPAGES_SERVICE_PATH.name], check=False)
            SHM_HUGEPAGES_SERVICE_PATH.unlink()
            subprocess.run(["systemctl", "daemon-reload"], check=True)
        subprocess.run(["mount", "-o", "remount,huge=never", "/dev/shm"], check=False)
        return {"status": "reverted", "target": str(MEMLOCK_LIMITS_PATH)}

    notes = [
        "Remounting /dev/shm with huge=within_size reduces TLB misses for pinned host IPC buffers (MADV_COLLAPSE/THP).",
        "Pass --persist to install frieza-shm-hugepages.service so huge=within_size survives reboots without editing /etc/fstab.",
        "memlock=unlimited prevents pinned UVA/SHM table allocation failures on large multi-GPU setups.",
        "Note: /etc/security/limits.d/ memlock changes take effect in new SSH/login sessions (your current shell keeps its old ulimit -l until you reconnect).",
    ]
    if dry_run:
        preview = f"mount -o remount,huge=within_size /dev/shm\n\n{limits_txt}"
        if persist:
            preview += f"\n# {SHM_HUGEPAGES_SERVICE_PATH}\n{unit_text}"
        return {
            "status": "dry-run",
            "target": str(MEMLOCK_LIMITS_PATH),
            "persist_unit": str(SHM_HUGEPAGES_SERVICE_PATH) if persist else "",
            "preview": preview,
            "notes": notes,
        }
    if not is_root():
        raise PermissionError("Configuring /dev/shm hugepages and memlock limits requires root.")
    MEMLOCK_LIMITS_PATH.parent.mkdir(parents=True, exist_ok=True)
    MEMLOCK_LIMITS_PATH.write_text(limits_txt, encoding="utf-8")
    subprocess.run(["mount", "-o", "remount,huge=within_size", "/dev/shm"], check=True)
    if persist:
        SHM_HUGEPAGES_SERVICE_PATH.parent.mkdir(parents=True, exist_ok=True)
        SHM_HUGEPAGES_SERVICE_PATH.write_text(unit_text, encoding="utf-8")
        subprocess.run(["systemctl", "daemon-reload"], check=True)
        subprocess.run(["systemctl", "enable", SHM_HUGEPAGES_SERVICE_PATH.name], check=True)
    return {
        "status": "unlocked",
        "target": str(SHM_HUGEPAGES_SERVICE_PATH) if persist else str(MEMLOCK_LIMITS_PATH),
        "persisted": persist,
        "notes": notes,
    }


def _is_virtualized() -> bool:
    for p in ("/sys/devices/virtual/dmi/id/sys_vendor", "/sys/devices/virtual/dmi/id/product_name"):
        try:
            txt = Path(p).read_text(encoding="utf-8", errors="replace").lower()
            if any(tok in txt for tok in ("qemu", "kvm", "vmware", "virtualbox", "xen", "microsoft corporation")):
                return True
        except OSError:
            pass
    return False


def apply_pcie_acs_disable(dry_run: bool = True, revert: bool = False) -> dict[str, Any]:
    if _is_virtualized():
        return {
            "status": "skipped_vm",
            "target": "PCIe ACS",
            "preview": "Virtual machine detected; skipping ACS disable to preserve IOMMU isolation.",
            "notes": ["Do not disable PCIe ACS inside virtualized guests or VFIO passthrough hosts."],
        }
    state_path = Path("/var/lib/frieza/acs_orig.json")
    saved: dict[str, str] = {}
    try:
        if state_path.is_file():
            raw = json.loads(state_path.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                saved = {str(k): str(v) for k, v in raw.items()}
    except Exception:
        saved = {}

    bdfs: list[str] = []
    if shutil.which("lspci"):
        try:
            r = subprocess.run(["lspci", "-d", "::0604"], capture_output=True, text=True, timeout=5, check=False)
            if r.returncode == 0:
                for ln in r.stdout.splitlines():
                    bdf = ln.split()[0] if ln.split() else ""
                    if bdf:
                        bdfs.append(bdf)
        except Exception:
            pass
    if revert:
        cmds = [f"sudo setpci -s {b} ECAP_ACS+0x6.w={saved[b]}" for b in bdfs if b in saved]
        if not cmds:
            cmds = [f"# No saved ACS register backup at {state_path}; reboot to restore BIOS defaults."]
    else:
        cmds = [f"sudo setpci -s {b} ECAP_ACS+0x6.w=0000" for b in bdfs] or ["sudo setpci -s <root-port-bdf> ECAP_ACS+0x6.w=0000"]

    notes = [
        "Live runtime tweak via setpci (takes effect immediately, resets on reboot).",
        "Uses symbolic ECAP_ACS+0x6.w register addressing and saves original values to /var/lib/frieza/acs_orig.json before changing.",
        "Prefer disabling ACS in motherboard BIOS for clean reboot persistence; leave ACS enabled for VM/VFIO GPU passthrough.",
    ]
    if dry_run:
        return {"status": "dry-run", "target": "PCIe ACS", "preview": "\n".join(cmds), "notes": notes}
    if not is_root():
        raise PermissionError("Modifying PCIe ACSCtl requires root (sudo).")
    if not shutil.which("setpci"):
        raise FileNotFoundError("setpci not found; install pciutils before modifying PCIe ACS.")
    applied = 0
    if revert:
        for b in bdfs:
            if b not in saved:
                continue
            rc = subprocess.run(
                ["setpci", "-s", b, f"ECAP_ACS+0x6.w={saved[b]}"],
                check=False,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            ).returncode
            if rc == 0:
                applied += 1
        return {"status": "reverted", "target": f"PCIe ACS ({applied} port(s) restored)", "notes": notes}

    new_saved = dict(saved)
    for b in bdfs:
        if b not in new_saved:
            rr = subprocess.run(["setpci", "-s", b, "ECAP_ACS+0x6.w"], capture_output=True, text=True, check=False)
            if rr.returncode == 0 and rr.stdout.strip():
                new_saved[b] = rr.stdout.strip().splitlines()[0].strip()
        rc = subprocess.run(
            ["setpci", "-s", b, "ECAP_ACS+0x6.w=0000"],
            check=False,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        ).returncode
        if rc == 0:
            applied += 1
    if new_saved:
        try:
            state_path.parent.mkdir(parents=True, exist_ok=True)
            state_path.write_text(json.dumps(new_saved, indent=2) + "\n", encoding="utf-8")
        except OSError:
            pass
    return {"status": "unlocked", "target": f"PCIe ACS ({applied} port(s))", "notes": notes}


def apply_pcie_relaxed_ordering(dry_run: bool = True, revert: bool = False) -> dict[str, Any]:
    distro = detect_distro("/")
    init_cmd = _initramfs_rebuild_cmd(distro.initramfs)
    if revert:
        if dry_run:
            return {
                "status": "dry-run",
                "action": "remove",
                "target": str(RELAXED_ORDERING_MODPROBE_PATH),
                "notes": [f"Rebuild initramfs and reboot: {init_cmd}"],
            }
        if not is_root():
            raise PermissionError("Removing modprobe config requires root.")
        if RELAXED_ORDERING_MODPROBE_PATH.exists():
            RELAXED_ORDERING_MODPROBE_PATH.unlink()
        return {"status": "reverted", "target": str(RELAXED_ORDERING_MODPROBE_PATH), "notes": [f"Rebuild initramfs: {init_cmd}"]}

    notes = [
        "Optional PCIe throughput tweak enabling NVreg_EnablePCIERelaxedOrderingMode=1 for cross-RC DMA/P2P.",
        "Warning: relaxed ordering may reorder peer writes alongside custom flag-polling BAR1-P2P communicators (TP4_HIERAR / TP6/TP8_PAIR_HIER); verify with verify_comm.py --jitter before production use.",
        f"Rebuild initramfs and reboot to activate: {init_cmd}",
    ]
    if dry_run:
        return {
            "status": "dry-run",
            "target": str(RELAXED_ORDERING_MODPROBE_PATH),
            "preview": RELAXED_ORDERING_CONTENT,
            "requires_reboot": True,
            "notes": notes,
        }
    if not is_root():
        raise PermissionError("Writing /etc/modprobe.d requires root.")
    RELAXED_ORDERING_MODPROBE_PATH.parent.mkdir(parents=True, exist_ok=True)
    RELAXED_ORDERING_MODPROBE_PATH.write_text(RELAXED_ORDERING_CONTENT, encoding="utf-8")
    return {"status": "applied_reboot_required", "target": str(RELAXED_ORDERING_MODPROBE_PATH), "notes": notes}


def plan_resize_bar1(probe: dict[str, Any] | None = None) -> dict[str, Any]:
    """Read-only BAR1 resize readiness check for BAR1-P2P stability."""
    data = probe or run_probe()
    cards = []
    for g in data["gpus"]:
        if not g.get("is_3090"):
            continue
        bdf = g["pci_bus_id"]
        bar1 = g.get("bar1_mib")
        res_p = Path("/sys/bus/pci/devices") / bdf / "resource1_resize"
        resize_mask = res_p.read_text(encoding="utf-8", errors="replace").strip() if res_p.exists() else ""
        cards.append(
            {
                "index": g["index"],
                "pci_bus_id": bdf,
                "bar1_mib": bar1,
                "resource1_resize": resize_mask,
                "hang_risk_with_p2p": (bar1 is not None and bar1 < 24576),
            }
        )
    return {
        "cards": cards,
        "notes": [
            "BAR1-P2P requires full 24+ GiB (32 GiB recommended) Resizable BAR1 on every participating RTX 3090.",
            "If BAR1 is < 24 GiB, enable Above 4G Decoding and Re-Size BAR in BIOS (and OEM ReBAR VBIOS) before installing P2P drivers.",
        ],
    }


class CpuDmaLatencyGuard:
    """Context manager holding /dev/cpu_dma_latency low to prevent deep C-state wake jitter."""

    def __init__(self, max_latency_us: int = 5, dev_path: str | Path = "/dev/cpu_dma_latency"):
        self.max_latency_us = max(0, int(max_latency_us))
        self.dev_path = Path(dev_path)
        self._fd: int | None = None
        self.active = False

    def __enter__(self) -> "CpuDmaLatencyGuard":
        import struct

        try:
            self._fd = os.open(str(self.dev_path), os.O_WRONLY)
            os.write(self._fd, struct.pack("<i", self.max_latency_us))
            self.active = True
        except OSError:
            if self._fd is not None:
                try:
                    os.close(self._fd)
                except OSError:
                    pass
                self._fd = None
            self.active = False
        return self

    def __exit__(self, *_: object) -> None:
        if self._fd is not None:
            try:
                os.close(self._fd)
            except OSError:
                pass
            self._fd = None
        self.active = False


def build_vbios_guide(probe: dict[str, Any] | None = None) -> dict[str, Any]:
    data = probe or run_probe()
    cards = []
    for g in data["gpus"]:
        if not g.get("is_3090"):
            continue
        bar1 = g.get("bar1_mib")
        bdf = g["pci_bus_id"]
        resize_mask = ""
        if bdf and bdf != "n/a":
            rp = Path("/sys/bus/pci/devices") / bdf / "resource1_resize"
            try:
                if rp.exists():
                    resize_mask = rp.read_text(encoding="utf-8", errors="replace").strip()
            except OSError:
                pass
        cards.append(
            {
                "index": g["index"],
                "pci_bus_id": bdf,
                "name": g["name"],
                "pci_id": g.get("pci_id", ""),
                "subsystem_id": g.get("subsystem_id", ""),
                "vbios": g.get("vbios", "unknown"),
                "bar1_mib": bar1,
                "resource1_resize": resize_mask,
                "needs_rebar_vbios": (bar1 is not None and bar1 <= 256),
            }
        )
    return {
        "read_only": True,
        "cards": cards,
        "steps": [
            "1. Frieza never executes nvflash or modifies GPU firmware automatically.",
            "2. First enable Above 4G Decoding and Re-Size BAR in motherboard BIOS (plus Native UEFI, Launch CSM Disabled, ACS Disabled).",
            "3. If resource1_resize is non-zero, your VBIOS already supports ReBAR (check BIOS + NVreg_EnableResizableBar=1 before considering a flash).",
            "4. Only if BAR1 remains 256 MiB after BIOS + NVreg_EnableResizableBar=1, back up each GPU's current ROM: sudo nvflash --index=<N> --save backup_gpu<N>.rom",
            "5. Vendor ReBAR update only: match exact PCI Subsystem ID shown above (never cross-flash another vendor's ROM). Keep stock backups on two drives.",
        ],
    }
