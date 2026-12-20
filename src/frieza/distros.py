"""Linux distribution, initramfs, and package-manager adapter."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re
import shutil


NVIDIA_KMS_MODULES = ("nvidia", "nvidia_modeset", "nvidia_uvm", "nvidia_drm")


@dataclass(frozen=True)
class DistroInfo:
    id: str
    id_like: tuple[str, ...]
    name: str
    version_id: str
    family: str  # ubuntu-debian | arch | omarchy | fedora | nixos | immutable-fedora | other
    is_omarchy: bool
    is_immutable: bool
    initramfs: str  # initramfs-tools | mkinitcpio | dracut | declarative | unknown
    pkg_manager: str  # apt | pacman | dnf | nix | rpm-ostree | unknown


@dataclass(frozen=True)
class InitramfsPlan:
    tool: str
    description: str
    config_path: str
    new_content: str | None
    commands: tuple[str, ...]
    verify_commands: tuple[str, ...]
    revert_commands: tuple[str, ...]
    notes: tuple[str, ...] = ()


def parse_os_release(text: str) -> dict[str, str]:
    data: dict[str, str] = {}
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        data[k.strip()] = v.strip().strip('"').strip("'")
    return data


def detect_initramfs(root: str | Path = "/", distro_id: str = "", family: str = "") -> str:
    r = Path(root)
    is_live = str(root) == "/"
    if family == "nixos" or distro_id == "nixos":
        return "declarative"
    if (r / "etc/mkinitcpio.conf").exists() or (is_live and shutil.which("mkinitcpio")):
        return "mkinitcpio"
    if (r / "etc/initramfs-tools").exists() or (is_live and shutil.which("update-initramfs")):
        return "initramfs-tools"
    if (
        (r / "etc/dracut.conf").exists()
        or (r / "etc/dracut.conf.d").exists()
        or (is_live and shutil.which("dracut"))
    ):
        return "dracut"
    return "unknown"


def detect_distro(root: str | Path = "/") -> DistroInfo:
    r = Path(root)
    os_release_path = r / "etc/os-release"
    if not os_release_path.exists():
        os_release_path = r / "usr/lib/os-release"
    raw = os_release_path.read_text(encoding="utf-8", errors="replace") if os_release_path.exists() else ""
    kv = parse_os_release(raw)

    did = kv.get("ID", "unknown").lower()
    id_like = tuple(x.lower() for x in kv.get("ID_LIKE", "").split() if x)
    name = kv.get("PRETTY_NAME") or kv.get("NAME") or did
    version_id = kv.get("VERSION_ID", "")
    variant_id = kv.get("VARIANT_ID", "").lower()

    is_omarchy = (
        did == "omarchy"
        or "omarchy" in name.lower()
        or (r / "etc/omarchy").exists()
        or (r / "usr/share/omarchy").exists()
    )

    is_immutable = did == "nixos" or (
        did in ("fedora", "bazzite", "silverblue", "kinoite")
        and (
            variant_id in ("silverblue", "kinoite", "sericea", "onyx", "coreos")
            or (r / "ostree").exists()
            or did == "bazzite"
        )
    )

    if did == "nixos":
        family, pkg = "nixos", "nix"
    elif is_omarchy:
        family, pkg = "omarchy", "pacman"
    elif did in ("arch", "endeavouros", "cachyos", "manjaro", "garuda") or "arch" in id_like:
        family, pkg = "arch", "pacman"
    elif did in ("ubuntu", "debian", "pop", "linuxmint", "zorin") or "debian" in id_like or "ubuntu" in id_like:
        family, pkg = "ubuntu-debian", "apt"
    elif is_immutable:
        family, pkg = "immutable-fedora", "rpm-ostree"
    elif did in ("fedora", "rhel", "rocky", "almalinux", "centos") or "fedora" in id_like or "rhel" in id_like:
        family, pkg = "fedora", "dnf"
    else:
        family, pkg = "other", "unknown"

    initramfs = detect_initramfs(root=r, distro_id=did, family=family)
    return DistroInfo(
        id=did,
        id_like=id_like,
        name=name,
        version_id=version_id,
        family=family,
        is_omarchy=is_omarchy,
        is_immutable=is_immutable,
        initramfs=initramfs,
        pkg_manager=pkg,
    )


def build_prereqs_command(distro: DistroInfo) -> str:
    if distro.pkg_manager == "apt":
        return "sudo apt-get update && sudo apt-get install -y build-essential dkms linux-headers-$(uname -r) git pciutils"
    if distro.pkg_manager == "pacman":
        return "sudo pacman -S --needed base-devel dkms linux-headers git pciutils"
    if distro.pkg_manager == "dnf":
        return "sudo dnf install -y gcc make dkms kernel-devel kernel-headers git pciutils"
    if distro.pkg_manager == "nix":
        return "# Add linuxPackages.nvidia_x11 / kernel headers and build tools declaratively in configuration.nix"
    if distro.pkg_manager == "rpm-ostree":
        return "# Use a build container or inspect ostree layering compatibility for kernel module tooling"
    return "# Install gcc, make, dkms, matching kernel headers, git, and pciutils with your package manager"


def _parse_mkinitcpio_tokens(body: str) -> list[str]:
    """Extract module tokens from single- or multi-line MODULES=(...) stripping # comments."""
    tokens: list[str] = []
    for line in body.splitlines():
        clean = line.split("#", 1)[0].strip()
        if clean:
            tokens.extend(clean.split())
    return tokens


def _find_mkinitcpio_modules_span(conf_text: str) -> tuple[int, int, str, str, str] | None:
    """Locate MODULES=(...) allowing ')' inside # comments on single- or multi-line blocks."""
    m = re.search(r"^([ \t]*MODULES=\()", conf_text, re.MULTILINE)
    if not m:
        return None
    pos = m.end()
    n = len(conf_text)
    in_comment = False
    while pos < n:
        ch = conf_text[pos]
        if in_comment:
            if ch == "\n":
                in_comment = False
        elif ch == "#":
            in_comment = True
        elif ch == ")":
            line_end = conf_text.find("\n", pos)
            if line_end == -1:
                line_end = n
            return m.start(), line_end, m.group(1), conf_text[m.end() : pos], conf_text[pos:line_end]
        pos += 1
    return None


def patch_mkinitcpio_modules(conf_text: str, module: str = "gpu_unlock") -> str:
    """Insert `module` strictly before any nvidia KMS modules in MODULES=(...)."""
    span = _find_mkinitcpio_modules_span(conf_text)
    if span is None:
        addition = f"MODULES=({module})\n"
        return conf_text.rstrip() + "\n" + addition if conf_text.strip() else addition

    start, end, prefix, body, suffix = span
    existing = [tok for tok in _parse_mkinitcpio_tokens(body) if tok != module]
    first_nvidia = next((i for i, tok in enumerate(existing) if tok in NVIDIA_KMS_MODULES), None)
    if first_nvidia is None:
        updated = existing + [module]
    else:
        updated = existing[:first_nvidia] + [module] + existing[first_nvidia:]
    new_line = f"{prefix}{' '.join(updated)}{suffix}"
    return conf_text[:start] + new_line + conf_text[end:]


def remove_mkinitcpio_module(conf_text: str, module: str = "gpu_unlock") -> str:
    span = _find_mkinitcpio_modules_span(conf_text)
    if span is None:
        return conf_text
    start, end, prefix, body, suffix = span
    filtered = [tok for tok in _parse_mkinitcpio_tokens(body) if tok != module]
    new_line = f"{prefix}{' '.join(filtered)}{suffix}"
    return conf_text[:start] + new_line + conf_text[end:]


def plan_gpu_unlock_initramfs(
    distro: DistroInfo,
    mkinitcpio_text: str = "",
) -> InitramfsPlan:
    if distro.initramfs == "mkinitcpio":
        patched = patch_mkinitcpio_modules(mkinitcpio_text, "gpu_unlock") if mkinitcpio_text else None
        notes = [
            "gpu_unlock is placed strictly before nvidia/nvidia_modeset/nvidia_uvm/nvidia_drm so the fuse override runs before the driver binds.",
            "Confirm both `dkms status` and `mkinitcpio -P` exit 0 before rebooting to preserve Wayland early KMS.",
        ]
        if distro.is_omarchy:
            notes.append("On Omarchy with Limine + Btrfs snapshots, keep a pre-change snapshot as a boot fallback.")
        return InitramfsPlan(
            tool="mkinitcpio",
            description="Arch/Omarchy mkinitcpio early module ordering for gpu_unlock",
            config_path="/etc/mkinitcpio.conf",
            new_content=patched,
            commands=("sudo mkinitcpio -P",),
            verify_commands=("dkms status", "lsinitcpio -a /boot/initramfs-linux.img | grep -i gpu_unlock || true"),
            revert_commands=(
                "# Remove gpu_unlock from MODULES=(...) in /etc/mkinitcpio.conf",
                "sudo mkinitcpio -P",
            ),
            notes=tuple(notes),
        )
    if distro.initramfs == "initramfs-tools":
        hook_script = (
            "#!/bin/sh\n"
            "PREREQ=\"\"\n"
            "case $1 in prereqs) echo \"$PREREQ\"; exit 0;; esac\n"
            "modprobe gpu_unlock || true\n"
        )
        return InitramfsPlan(
            tool="initramfs-tools",
            description="Debian/Ubuntu initramfs-tools early-load hook for gpu_unlock",
            config_path="/etc/initramfs-tools/scripts/init-top/gpu-unlock",
            new_content=hook_script,
            commands=(
                "sudo chmod 0755 /etc/initramfs-tools/scripts/init-top/gpu-unlock",
                "sudo update-initramfs -u -k $(uname -r)",
            ),
            verify_commands=("dkms status", "lsinitramfs /boot/initrd.img-$(uname -r) | grep -i gpu_unlock"),
            revert_commands=(
                "sudo rm -f /etc/initramfs-tools/scripts/init-top/gpu-unlock",
                "sudo update-initramfs -u -k $(uname -r)",
            ),
            notes=("The upstream Zagitta/gpu-unlock Debian package installs its own init-top hook; avoid duplicate hooks.",),
        )
    if distro.initramfs == "dracut":
        return InitramfsPlan(
            tool="dracut",
            description="Fedora/RHEL dracut drop-in for gpu_unlock",
            config_path="/etc/dracut.conf.d/99-gpu-unlock.conf",
            new_content='force_drivers+=" gpu_unlock "\n',
            commands=(
                "sudo dracut --regenerate-all --force",
            ),
            verify_commands=("dkms status", "lsinitrd | grep -i gpu_unlock"),
            revert_commands=(
                "sudo rm -f /etc/dracut.conf.d/99-gpu-unlock.conf",
                "sudo dracut --regenerate-all --force",
            ),
            notes=(
                "Use force_drivers in dracut (avoid adding a second `softdep nvidia pre: gpu_unlock` line because kmod honors only the first softdep rule).",
                "Upstream Zagitta/gpu-unlock provides `sudo make install` to install DKMS and early-load configuration cleanly.",
                "Verify Secure Boot / MOK signing before rebooting if Secure Boot is enabled.",
            ),
        )
    if distro.initramfs == "declarative":
        return InitramfsPlan(
            tool="declarative",
            description="NixOS declarative initrd snippet for gpu_unlock",
            config_path="(print-only; edit /etc/nixos/configuration.nix)",
            new_content='boot.initrd.kernelModules = [ "gpu_unlock" ];\n',
            commands=("# Add snippet above to configuration.nix, then run: sudo nixos-rebuild switch",),
            verify_commands=("lsmod | grep gpu_unlock",),
            revert_commands=("# Remove gpu_unlock from boot.initrd.kernelModules and rebuild",),
            notes=("Community NixOS flake option: https://github.com/Sticzu/nixos-gpu-unlock",),
        )
    return InitramfsPlan(
        tool="unknown",
        description="Manual initramfs early-load setup",
        config_path="(manual)",
        new_content=None,
        commands=("# Load gpu_unlock before nvidia in your initramfs generator",),
        verify_commands=("lsmod | grep gpu_unlock",),
        revert_commands=("# Remove gpu_unlock early-load entry and rebuild initramfs",),
    )
