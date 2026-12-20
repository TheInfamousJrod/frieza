"""Cross-distro bootloader detection and reversible kernel parameter management."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
import re
import shutil
import subprocess

from frieza.thermals import is_root


def _strip_sudo(cmd: tuple[str, ...]) -> tuple[str, ...]:
    if is_root() and cmd and cmd[0] == "sudo":
        return cmd[1:]
    return cmd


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
    target_params: tuple[str, ...] = ()


def _safe_exists(path: Path) -> bool:
    """Return path.exists() while treating PermissionError/OSError on root-only mounts (e.g. 0700 /boot/efi) as False."""
    try:
        return path.exists()
    except OSError:
        return False


def detect_bootloader(root: str | Path = "/", distro_family: str = "", distro_id: str = "") -> BootloaderInfo:
    r = Path(root)
    is_live = str(root) == "/"
    has_snapper = _safe_exists(r / "etc/snapper/configs") or _safe_exists(r / "usr/bin/snapper")

    if distro_family == "nixos" or _safe_exists(r / "etc/nixos/configuration.nix"):
        return BootloaderInfo(
            kind="nixos",
            config_path="/etc/nixos/configuration.nix",
            update_command=("sudo", "nixos-rebuild", "switch"),
            has_btrfs_snapshots=has_snapper,
            declarative=True,
        )
    if distro_family == "immutable-fedora" or _safe_exists(r / "ostree"):
        return BootloaderInfo(
            kind="rpm-ostree",
            config_path="(rpm-ostree kargs)",
            update_command=("rpm-ostree", "kargs"),
            has_btrfs_snapshots=has_snapper,
            declarative=True,
        )
    if (
        _safe_exists(r / "boot/limine.conf")
        or _safe_exists(r / "boot/limine/limine.conf")
        or _safe_exists(r / "etc/default/limine")
        or _safe_exists(r / "usr/bin/limine-mkinitcpio")
        or _safe_exists(r / "usr/bin/limine-update")
    ):
        if _safe_exists(r / "usr/bin/limine-mkinitcpio") or (is_live and shutil.which("limine-mkinitcpio")):
            upd: tuple[str, ...] = ("sudo", "limine-mkinitcpio")
        elif _safe_exists(r / "usr/bin/limine-update") or (is_live and shutil.which("limine-update")):
            upd = ("sudo", "limine-update")
        else:
            upd = ()
        cfg = "/etc/kernel/cmdline" if _safe_exists(r / "etc/kernel/cmdline") else "/etc/default/limine"
        return BootloaderInfo(
            kind="limine",
            config_path=cfg,
            update_command=upd,
            has_btrfs_snapshots=has_snapper,
        )
    if _safe_exists(r / "usr/bin/kernelstub") or distro_id == "pop":
        return BootloaderInfo(
            kind="kernelstub",
            config_path="/etc/kernelstub/configuration",
            update_command=("sudo", "kernelstub"),
            has_btrfs_snapshots=has_snapper,
        )
    for loader_rel, entries_rel in (
        ("boot/loader/loader.conf", "/boot/loader/entries"),
        ("efi/loader/loader.conf", "/efi/loader/entries"),
        ("boot/efi/loader/loader.conf", "/boot/efi/loader/entries"),
    ):
        if _safe_exists(r / loader_rel):
            cfg = "/etc/kernel/cmdline" if _safe_exists(r / "etc/kernel/cmdline") else entries_rel
            return BootloaderInfo(
                kind="systemd-boot",
                config_path=cfg,
                update_command=(),
                has_btrfs_snapshots=has_snapper,
            )
    if distro_family == "fedora" and (_safe_exists(r / "usr/sbin/grubby") or (is_live and shutil.which("grubby"))):
        return BootloaderInfo(
            kind="grubby",
            config_path="/boot/loader/entries",
            update_command=("sudo", "grubby"),
            has_btrfs_snapshots=has_snapper,
        )
    if _safe_exists(r / "etc/default/grub") or _safe_exists(r / "etc/default/grub.d"):
        has_update_grub = _safe_exists(r / "usr/sbin/update-grub") or (is_live and bool(shutil.which("update-grub")))
        if has_update_grub:
            upd = ("sudo", "update-grub")
        elif _safe_exists(r / "usr/bin/grub-mkconfig"):
            upd = ("sudo", "grub-mkconfig", "-o", "/boot/grub/grub.cfg")
        else:
            upd = ("sudo", "grub2-mkconfig", "-o", "/boot/grub2/grub.cfg")
        use_grub_d = (distro_family == "ubuntu-debian" or has_update_grub) and _safe_exists(r / "etc/default/grub.d")
        cfg = "/etc/default/grub.d/99-frieza.cfg" if use_grub_d else "/etc/default/grub"
        return BootloaderInfo(
            kind="grub2",
            config_path=cfg,
            update_command=upd,
            has_btrfs_snapshots=has_snapper,
        )
    return BootloaderInfo(kind="unknown", config_path="(manual)", update_command=(), has_btrfs_snapshots=has_snapper)


def _cmdline_match_key(token: str) -> str:
    """Return replacement key, preserving unrelated subkeys on multi-'=' params like pci=realloc=on."""
    if token.count("=") >= 2:
        return token.rsplit("=", 1)[0]
    return token.split("=", 1)[0]


def merge_cmdline_tokens(existing: str, add_params: tuple[str, ...]) -> str:
    """Merge kernel args idempotently, replacing matching key=... (or subkey=...) tokens."""
    tokens = existing.strip().split()
    keys_to_replace = {_cmdline_match_key(p) for p in add_params if "=" in p}
    out = [t for t in tokens if _cmdline_match_key(t) not in keys_to_replace and t not in add_params]
    out.extend(add_params)
    return " ".join(out)


def remove_cmdline_tokens(existing: str, params_to_remove: tuple[str, ...]) -> str:
    keys = {_cmdline_match_key(p) for p in params_to_remove if "=" in p}
    exact = set(params_to_remove)
    out = [t for t in existing.strip().split() if t not in exact and _cmdline_match_key(t) not in keys]
    return " ".join(out)


def patch_grub_default(text: str, add_params: tuple[str, ...]) -> str:
    m = re.search(
        r'^(GRUB_CMDLINE_LINUX_DEFAULT=)(["\'])(.*?)(\2)(\s*(?:#.*)?)$',
        text,
        re.MULTILINE,
    )
    if not m:
        if re.search(r"^GRUB_CMDLINE_LINUX_DEFAULT=", text, re.MULTILINE):
            raise ValueError(
                "Existing GRUB_CMDLINE_LINUX_DEFAULT= line could not be parsed cleanly (multi-line or unusual quoting); "
                "refusing to append a duplicate overriding line."
            )
        joined = " ".join(add_params)
        line = f'GRUB_CMDLINE_LINUX_DEFAULT="{joined}"\n'
        return text.rstrip() + "\n" + line if text.strip() else line
    merged = merge_cmdline_tokens(m.group(3), add_params)
    new_line = f"{m.group(1)}{m.group(2)}{merged}{m.group(4)}{m.group(5)}"
    return text[: m.start()] + new_line + text[m.end() :]


def unpatch_grub_default(text: str, remove_params: tuple[str, ...]) -> str:
    m = re.search(
        r'^(GRUB_CMDLINE_LINUX_DEFAULT=)(["\'])(.*?)(\2)(\s*(?:#.*)?)$',
        text,
        re.MULTILINE,
    )
    if not m:
        return text
    cleaned = remove_cmdline_tokens(m.group(3), remove_params)
    new_line = f"{m.group(1)}{m.group(2)}{cleaned}{m.group(4)}{m.group(5)}"
    return text[: m.start()] + new_line + text[m.end() :]


def patch_limine_default(text: str, add_params: tuple[str, ...]) -> str:
    m = re.search(r'^(KERNEL_CMDLINE\[default\]\+?=\s*)(["\'])(.*?)(\2)(\s*(?:#.*)?)$', text, re.MULTILINE)
    if not m:
        merged = merge_cmdline_tokens("", add_params)
        base = text.rstrip() + "\n" if text.strip() else ""
        return base + f'KERNEL_CMDLINE[default]+=" {merged}"\n'
    merged = merge_cmdline_tokens(m.group(3), add_params)
    prefix = " " if m.group(1).strip().endswith("+=") and merged else ""
    new_line = f"{m.group(1)}{m.group(2)}{prefix}{merged}{m.group(4)}{m.group(5)}"
    return text[: m.start()] + new_line + text[m.end() :]


def unpatch_limine_default(text: str, remove_params: tuple[str, ...]) -> str:
    m = re.search(r'^(KERNEL_CMDLINE\[default\]\+?=\s*)(["\'])(.*?)(\2)(\s*(?:#.*)?)$', text, re.MULTILINE)
    if not m:
        return text
    cleaned = remove_cmdline_tokens(m.group(3), remove_params)
    prefix = " " if m.group(1).strip().endswith("+=") and cleaned else ""
    new_line = f"{m.group(1)}{m.group(2)}{prefix}{cleaned}{m.group(4)}{m.group(5)}"
    return text[: m.start()] + new_line + text[m.end() :]


def patch_systemd_boot_entry(text: str, add_params: tuple[str, ...]) -> str:
    m = re.search(r"^(\s*options\s+)(.*)$", text, re.MULTILINE)
    if not m:
        return text.rstrip() + "\noptions " + " ".join(add_params) + "\n"
    merged = merge_cmdline_tokens(m.group(2), add_params)
    return text[: m.start()] + f"{m.group(1)}{merged}" + text[m.end() :]


def unpatch_systemd_boot_entry(text: str, remove_params: tuple[str, ...]) -> str:
    m = re.search(r"^(\s*options\s+)(.*)$", text, re.MULTILINE)
    if not m:
        return text
    cleaned = remove_cmdline_tokens(m.group(2), remove_params)
    return text[: m.start()] + f"{m.group(1)}{cleaned}" + text[m.end() :]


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
            content = patch_limine_default(existing_file_text, add_params)
        cmds = (" ".join(bootloader.update_command),) if bootloader.update_command else ("# Rebuild your Limine UKI/boot entries before rebooting",)
        return KernelParamPlan(
            bootloader=bootloader,
            add_params=missing,
            target_file=bootloader.config_path,
            preview_content=content,
            commands=cmds,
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
            cmds = (f"# Verify updated options line in {bootloader.config_path}/*.conf before rebooting",)
        return KernelParamPlan(
            bootloader=bootloader,
            add_params=missing,
            target_file=bootloader.config_path,
            preview_content=content,
            commands=cmds,
            backup_note="Backup saved with UTC timestamp before editing.",
            target_params=add_params,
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
            target_params=add_params,
        )

    if bootloader.kind == "kernelstub":
        joined = " ".join(add_params)
        cmd = f'sudo kernelstub -a "{joined}"'
        return KernelParamPlan(
            bootloader=bootloader,
            add_params=missing,
            target_file="/etc/kernelstub/configuration",
            preview_content=cmd + "\n",
            commands=(cmd,),
            backup_note='Revert with: sudo kernelstub -d "..."',
            target_params=add_params,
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
    if not is_root():
        raise PermissionError("Modifying bootloader configuration requires root (sudo).")

    target = Path(plan.target_file)
    bdir = Path(backup_dir)
    bdir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")

    if plan.bootloader.kind == "systemd-boot" and target.is_dir():
        confs = sorted(target.glob("*.conf"))
        if not confs:
            raise FileNotFoundError(f"No *.conf boot entries found inside {target}")
        params_to_apply = plan.target_params or plan.add_params
        backups: list[str] = []
        for conf in confs:
            original = conf.read_text(encoding="utf-8", errors="replace")
            patched = patch_systemd_boot_entry(original, params_to_apply)
            if patched == original:
                continue
            bpath = bdir / f"{conf.name}.{ts}.bak"
            shutil.copy2(conf, bpath)
            backups.append(str(bpath))
            conf.write_text(patched, encoding="utf-8")
        return {"status": "applied", "target": str(target), "backup": ",".join(backups)}

    backup_path = ""
    if target.exists():
        bpath = bdir / f"{target.name}.{ts}.bak"
        shutil.copy2(target, bpath)
        backup_path = str(bpath)

    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(plan.preview_content, encoding="utf-8")

    if plan.bootloader.update_command:
        subprocess.run(list(_strip_sudo(plan.bootloader.update_command)), check=True)

    return {"status": "applied", "target": str(target), "backup": backup_path}


def revert_kernel_params(
    bootloader: BootloaderInfo,
    remove_params: tuple[str, ...],
    dry_run: bool = True,
    backup_dir: str | Path = "/var/backups/frieza",
) -> dict[str, str]:
    """Remove previously added kernel parameters cleanly (dry-run by default)."""
    if bootloader.declarative:
        return {
            "status": "preview",
            "target": bootloader.config_path,
            "preview": f"Remove {' '.join(remove_params)} from {bootloader.config_path}",
            "commands": " && ".join(bootloader.update_command),
        }
    if bootloader.kind == "grubby":
        joined = " ".join(remove_params)
        cmd = f'sudo grubby --update-kernel=ALL --remove-args="{joined}"'
        return {"status": "preview", "target": bootloader.config_path, "preview": cmd + "\n", "commands": cmd}
    if bootloader.kind == "kernelstub":
        joined = " ".join(remove_params)
        cmd = f'sudo kernelstub -d "{joined}"'
        return {"status": "preview", "target": bootloader.config_path, "preview": cmd + "\n", "commands": cmd}
    if bootloader.kind == "unknown":
        return {
            "status": "manual",
            "target": bootloader.config_path,
            "preview": f"Remove {' '.join(remove_params)} from your bootloader config.",
            "commands": "",
        }

    target = Path(bootloader.config_path)
    if bootloader.kind == "grub2" and target.name == "99-frieza.cfg":
        if dry_run:
            return {
                "status": "dry-run",
                "target": str(target),
                "preview": f"# Remove {target} and rebuild GRUB config",
                "commands": " ".join(bootloader.update_command),
            }
        if not is_root():
            raise PermissionError("Reverting bootloader configuration requires root (sudo).")
        if target.exists():
            target.unlink()
        if bootloader.update_command:
            subprocess.run(list(_strip_sudo(bootloader.update_command)), check=True)
        return {"status": "reverted", "target": str(target)}

    if dry_run:
        return {
            "status": "dry-run",
            "target": str(target),
            "preview": f"# Remove {' '.join(remove_params)} from {target}",
            "commands": " ".join(bootloader.update_command),
        }
    if not is_root():
        raise PermissionError("Reverting bootloader configuration requires root (sudo).")

    bdir = Path(backup_dir)
    bdir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    if bootloader.kind == "systemd-boot" and target.is_dir():
        for conf in sorted(target.glob("*.conf")):
            shutil.copy2(conf, bdir / f"{conf.name}.{ts}.bak")
            cleaned = unpatch_systemd_boot_entry(conf.read_text(encoding="utf-8", errors="replace"), remove_params)
            conf.write_text(cleaned, encoding="utf-8")
        return {"status": "reverted", "target": str(target)}

    if not target.exists():
        return {"status": "not_found", "target": str(target)}
    txt = target.read_text(encoding="utf-8", errors="replace")
    shutil.copy2(target, bdir / f"{target.name}.{ts}.bak")
    if bootloader.kind == "grub2":
        new_txt = unpatch_grub_default(txt, remove_params)
    elif bootloader.kind == "limine" and target.name != "cmdline":
        new_txt = unpatch_limine_default(txt, remove_params)
    else:
        new_txt = remove_cmdline_tokens(txt, remove_params) + "\n"
    target.write_text(new_txt, encoding="utf-8")
    if bootloader.update_command:
        subprocess.run(list(_strip_sudo(bootloader.update_command)), check=True)
    return {"status": "reverted", "target": str(target)}
