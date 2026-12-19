"""Cross-distro bootloader detection and reversible kernel parameter management."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
import re
import shutil
import subprocess


@dataclass(frozen=True)
class BootloaderInfo:
    kind: str  # grub2 | limine | systemd-boot | grubby | kernelstub | nixos | rpm-ostree | unknown
    config_path: str
    update_command: tuple[str, ...]
    has_btrfs_snapshots: bool = False
    declarative: bool = False


@dataclass(frozen=True)
class KernelParamPlan:
    bootloader: BootloaderInfo
    add_params: tuple[str, ...]
    target_file: str
    preview_content: str
    commands: tuple[str, ...]
    backup_note: str
    notes: tuple[str, ...] = ()


def detect_bootloader(root: str | Path = "/", distro_family: str = "", distro_id: str = "") -> BootloaderInfo:
    r = Path(root)
    is_live = str(root) == "/"
    has_snapper = (r / "etc/snapper/configs").exists() or (r / "usr/bin/snapper").exists()

    if distro_family == "nixos" or (r / "etc/nixos/configuration.nix").exists():
        return BootloaderInfo(
            kind="nixos",
            config_path="/etc/nixos/configuration.nix",
            update_command=("sudo", "nixos-rebuild", "switch"),
            has_btrfs_snapshots=has_snapper,
            declarative=True,
        )
    if distro_family == "immutable-fedora" or (r / "ostree").exists():
        return BootloaderInfo(
            kind="rpm-ostree",
            config_path="(rpm-ostree kargs)",
            update_command=("rpm-ostree", "kargs"),
            has_btrfs_snapshots=has_snapper,
            declarative=True,
        )
    if (
        (r / "boot/limine.conf").exists()
        or (r / "boot/limine/limine.conf").exists()
        or (r / "etc/default/limine").exists()
        or (r / "usr/bin/limine-mkinitcpio").exists()
        or (r / "usr/bin/limine-update").exists()
    ):
        if (r / "usr/bin/limine-mkinitcpio").exists():
            upd = ("sudo", "limine-mkinitcpio")
        else:
            upd = ("sudo", "limine-update")
        cfg = "/etc/kernel/cmdline" if (r / "etc/kernel/cmdline").exists() else "/etc/default/limine"
        return BootloaderInfo(
            kind="limine",
            config_path=cfg,
            update_command=upd,
            has_btrfs_snapshots=has_snapper,
        )
    if (r / "usr/bin/kernelstub").exists() or distro_id == "pop":
        return BootloaderInfo(
            kind="kernelstub",
            config_path="/etc/kernelstub/configuration",
            update_command=("sudo", "kernelstub"),
            has_btrfs_snapshots=has_snapper,
        )
    if (r / "boot/loader/loader.conf").exists():
        cfg = "/etc/kernel/cmdline" if (r / "etc/kernel/cmdline").exists() else "/boot/loader/entries"
        upd = ("sudo", "bootctl", "update") if (r / "etc/kernel/cmdline").exists() else ()
        return BootloaderInfo(
            kind="systemd-boot",
            config_path=cfg,
            update_command=upd,
            has_btrfs_snapshots=has_snapper,
        )
    if distro_family == "fedora" and ((r / "usr/sbin/grubby").exists() or (is_live and shutil.which("grubby"))):
        return BootloaderInfo(
            kind="grubby",
            config_path="/boot/loader/entries",
            update_command=("sudo", "grubby"),
            has_btrfs_snapshots=has_snapper,
        )
    if (r / "etc/default/grub").exists() or (r / "etc/default/grub.d").exists():
        if (r / "usr/sbin/update-grub").exists() or (is_live and shutil.which("update-grub")):
            upd = ("sudo", "update-grub")
        elif (r / "usr/bin/grub-mkconfig").exists():
            upd = ("sudo", "grub-mkconfig", "-o", "/boot/grub/grub.cfg")
        else:
            upd = ("sudo", "grub2-mkconfig", "-o", "/boot/grub2/grub.cfg")
        cfg = "/etc/default/grub.d/99-frieza.cfg" if (r / "etc/default/grub.d").exists() else "/etc/default/grub"
        return BootloaderInfo(
            kind="grub2",
            config_path=cfg,
            update_command=upd,
            has_btrfs_snapshots=has_snapper,
        )
    return BootloaderInfo(kind="unknown", config_path="(manual)", update_command=(), has_btrfs_snapshots=has_snapper)


def merge_cmdline_tokens(existing: str, add_params: tuple[str, ...]) -> str:
    """Merge kernel args idempotently, replacing matching key=... tokens."""
    tokens = existing.strip().split()
    keys_to_replace = {p.split("=", 1)[0] for p in add_params if "=" in p}
    out = [t for t in tokens if t.split("=", 1)[0] not in keys_to_replace and t not in add_params]
    out.extend(add_params)
    return " ".join(out)


def remove_cmdline_tokens(existing: str, params_to_remove: tuple[str, ...]) -> str:
    keys = {p.split("=", 1)[0] for p in params_to_remove if "=" in p}
    exact = set(params_to_remove)
    out = [t for t in existing.strip().split() if t not in exact and t.split("=", 1)[0] not in keys]
    return " ".join(out)


def patch_grub_default(text: str, add_params: tuple[str, ...]) -> str:
    m = re.search(r'^(GRUB_CMDLINE_LINUX_DEFAULT=)(["\'])(.*?)(\2)\s*$', text, re.MULTILINE)
    if not m:
        joined = " ".join(add_params)
        line = f'GRUB_CMDLINE_LINUX_DEFAULT="{joined}"\n'
        return text.rstrip() + "\n" + line if text.strip() else line
    merged = merge_cmdline_tokens(m.group(3), add_params)
    new_line = f"{m.group(1)}{m.group(2)}{merged}{m.group(4)}"
    return text[: m.start()] + new_line + text[m.end() :]


def patch_systemd_boot_entry(text: str, add_params: tuple[str, ...]) -> str:
    m = re.search(r"^(\s*options\s+)(.*)$", text, re.MULTILINE)
    if not m:
        return text.rstrip() + "\noptions " + " ".join(add_params) + "\n"
    merged = merge_cmdline_tokens(m.group(2), add_params)
    return text[: m.start()] + f"{m.group(1)}{merged}" + text[m.end() :]


def plan_kernel_params(
    bootloader: BootloaderInfo,
    current_cmdline: str,
    add_params: tuple[str, ...],
    existing_file_text: str = "",
) -> KernelParamPlan:
    missing = tuple(p for p in add_params if p not in current_cmdline.split())
    notes: list[str] = []

    if bootloader.kind == "nixos":
        params_nix = " ".join(f'"{p}"' for p in add_params)
        snippet = f"boot.kernelParams = [ {params_nix} ];\n"
        return KernelParamPlan(
            bootloader=bootloader,
            add_params=missing,
            target_file=bootloader.config_path,
            preview_content=snippet,
            commands=("# Add snippet above to /etc/nixos/configuration.nix and run: sudo nixos-rebuild switch",),
            backup_note="Declarative distro: Frieza emits a read-only snippet and never edits configuration.nix.",
        )

    if bootloader.kind == "rpm-ostree":
        args = " ".join(f"--append-if-missing={p}" for p in add_params)
        return KernelParamPlan(
            bootloader=bootloader,
            add_params=missing,
            target_file="(ostree deployment)",
            preview_content=f"rpm-ostree kargs {args}\n",
            commands=(f"rpm-ostree kargs {args}",),
            backup_note="OSTree retains the previous deployment as a rollback entry.",
        )

    if bootloader.kind == "limine":
        if bootloader.has_btrfs_snapshots:
            notes.append("Snapper/Btrfs snapshots detected: verify the previous snapshot remains selectable in Limine.")
        if bootloader.config_path == "/etc/kernel/cmdline":
            content = merge_cmdline_tokens(existing_file_text or current_cmdline, add_params) + "\n"
        else:
            merged = merge_cmdline_tokens("", add_params)
            content = (existing_file_text.rstrip() + "\n" if existing_file_text.strip() else "")
            content += f'KERNEL_CMDLINE[default]+=" {merged}"\n'
        return KernelParamPlan(
            bootloader=bootloader,
            add_params=missing,
            target_file=bootloader.config_path,
            preview_content=content,
            commands=(" ".join(bootloader.update_command),),
            backup_note="Backup saved with UTC timestamp before editing.",
            notes=tuple(notes),
        )

    if bootloader.kind == "grub2":
        if bootloader.config_path.endswith(".cfg") and "grub.d" in bootloader.config_path:
            joined = " ".join(add_params)
            content = f'GRUB_CMDLINE_LINUX_DEFAULT="$GRUB_CMDLINE_LINUX_DEFAULT {joined}"\n'
        else:
            content = patch_grub_default(existing_file_text, add_params)
        return KernelParamPlan(
            bootloader=bootloader,
            add_params=missing,
            target_file=bootloader.config_path,
            preview_content=content,
            commands=(" ".join(bootloader.update_command),),
            backup_note="Backup saved with UTC timestamp before editing.",
        )

    if bootloader.kind == "systemd-boot":
        if bootloader.config_path == "/etc/kernel/cmdline":
            content = merge_cmdline_tokens(existing_file_text or current_cmdline, add_params) + "\n"
            cmds = ("sudo reinstall-kernels  # or your distro UKI/systemd-boot rebuild command",)
        else:
            content = patch_systemd_boot_entry(existing_file_text, add_params)
            cmds = ("# Verify updated options line in /boot/loader/entries/*.conf before rebooting",)
        return KernelParamPlan(
            bootloader=bootloader,
            add_params=missing,
            target_file=bootloader.config_path,
            preview_content=content,
            commands=cmds,
            backup_note="Backup saved with UTC timestamp before editing.",
        )

    if bootloader.kind == "grubby":
        joined = " ".join(add_params)
        cmd = f'sudo grubby --update-kernel=ALL --args="{joined}"'
        return KernelParamPlan(
            bootloader=bootloader,
            add_params=missing,
            target_file="/boot/loader/entries",
            preview_content=cmd + "\n",
            commands=(cmd,),
            backup_note='Revert with: sudo grubby --update-kernel=ALL --remove-args="..."',
        )

    if bootloader.kind == "kernelstub":
        adds = " ".join(f'-a "{p}"' for p in add_params)
        cmd = f"sudo kernelstub {adds}"
        return KernelParamPlan(
            bootloader=bootloader,
            add_params=missing,
            target_file="/etc/kernelstub/configuration",
            preview_content=cmd + "\n",
            commands=(cmd,),
            backup_note='Revert with: sudo kernelstub -d "..."',
        )

    return KernelParamPlan(
        bootloader=bootloader,
        add_params=missing,
        target_file="(manual)",
        preview_content=" ".join(add_params) + "\n",
        commands=("# Add the parameters above to your bootloader kernel command line",),
        backup_note="Manual bootloader edit required.",
    )


def apply_kernel_params(
    plan: KernelParamPlan,
    dry_run: bool = True,
    backup_dir: str | Path = "/var/backups/frieza",
) -> dict[str, str]:
    """Write planned bootloader file with timestamped backup (never mutates declarative distros)."""
    if plan.bootloader.declarative or plan.bootloader.kind in ("grubby", "kernelstub", "unknown"):
        return {
            "status": "manual" if plan.bootloader.kind == "unknown" else "preview",
            "target": plan.target_file,
            "preview": plan.preview_content,
            "commands": " && ".join(plan.commands),
        }
    if dry_run:
        return {
            "status": "dry-run",
            "target": plan.target_file,
            "preview": plan.preview_content,
            "commands": " && ".join(plan.commands),
        }

    target = Path(plan.target_file)
    bdir = Path(backup_dir)
    bdir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    backup_path = ""
    if target.exists():
        bpath = bdir / f"{target.name}.{ts}.bak"
        shutil.copy2(target, bpath)
        backup_path = str(bpath)

    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(plan.preview_content, encoding="utf-8")

    if plan.bootloader.update_command:
        subprocess.run(list(plan.bootloader.update_command), check=True)

    return {"status": "applied", "target": str(target), "backup": backup_path}
