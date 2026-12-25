"""Read-only next-boot kernel, patched P2P module, and DKMS safety audit (`frieza guard`).

Compares the currently running kernel against the kernel that will boot next
(via GRUB2, systemd-boot, Limine, /boot/vmlinuz symlink, or explicit --kernel),
inspects modinfo paths for nvidia, nvidia-uvm, and gpu_unlock, checks DKMS
status, /var/run/reboot-required.pkgs, and apt-mark holds, and alerts before a
reboot silently drops custom BAR1-P2P or Tensor Core unlock kernel modules.

Strictly read-only: never reboots, never modifies files, and never mutates
system packages or bootloader configs.
"""
from __future__ import annotations

import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
from typing import Any, Callable

from frieza.bootloaders import detect_bootloader
from frieza.distros import detect_distro

GUARD_MODULES: tuple[str, ...] = ("nvidia", "nvidia-uvm", "gpu_unlock")


def _read_text(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""


def _running_kernel() -> str:
    if hasattr(os, "uname"):
        return str(os.uname().release)
    return platform.release()


def _extract_kver_from_vmlinuz(path_token: str) -> str:
    name = Path(path_token.strip().strip("'\"")).name
    for prefix in ("vmlinuz-", "vmlinux-", "kernel-"):
        if name.startswith(prefix) and len(name) > len(prefix):
            cand = name[len(prefix) :]
            # Require a version-like digit so generic names like 'vmlinuz-linux' are treated as unversioned.
            if any(ch.isdigit() for ch in cand):
                return cand
    return ""


def _parse_grub_default_setting(root: Path) -> str:
    """Read effective GRUB_DEFAULT value across /etc/default/grub and /etc/default/grub.d/*.cfg."""
    val = "0"
    files: list[Path] = []
    main_grub = root / "etc/default/grub"
    if main_grub.is_file():
        files.append(main_grub)
    grub_d = root / "etc/default/grub.d"
    if grub_d.is_dir():
        try:
            files.extend(sorted(grub_d.glob("*.cfg")))
        except OSError:
            pass
    for fp in files:
        txt = _read_text(fp)
        for ln in txt.splitlines():
            s = ln.strip()
            if not s or s.startswith("#"):
                continue
            m = re.match(r'^GRUB_DEFAULT=(?:"([^"]*)"|\'([^\']*)\'|([^\s#]+))', s)
            if m:
                val = next(g for g in m.groups() if g is not None)
    return val


def _parse_grub_entries(grub_cfg_text: str) -> list[dict[str, Any]]:
    """Extract top-level GRUB menuentry and submenu blocks (including nested children)."""
    top_entries: list[dict[str, Any]] = []
    depth = 0
    cur_sub: dict[str, Any] | None = None
    sub_depth = 0
    cur_ent: dict[str, str] | None = None
    ent_depth = 0

    for raw in grub_cfg_text.splitlines():
        s = raw.strip()
        if not s or s.startswith("#"):
            continue
        if cur_ent is not None:
            if not cur_ent["linux"]:
                lm = re.match(r"^(?:linux|linuxefi|linux16)\s+(\S+)", s)
                if lm:
                    cur_ent["linux"] = lm.group(1)
            depth = max(0, depth + s.count("{") - s.count("}"))
            if depth < ent_depth:
                if cur_sub is not None:
                    cur_sub["children"].append(cur_ent)
                else:
                    top_entries.append(cur_ent)
                cur_ent = None
            if cur_sub is not None and depth < sub_depth:
                top_entries.append(cur_sub)
                cur_sub = None
            continue

        if cur_sub is None and s.startswith("submenu "):
            tm = re.match(r"""^submenu\s+(['"])(.*?)\1""", s)
            title = tm.group(2) if tm else ""
            id_m = re.search(r"""--id\s+(['"]?)([^\s'"{]+)\1""", s)
            sub_id = id_m.group(2) if id_m else ""
            opens = s.count("{")
            closes = s.count("}")
            depth = max(0, depth + opens - closes)
            if opens > closes:
                cur_sub = {"kind": "submenu", "title": title, "id": sub_id, "children": []}
                sub_depth = depth
            continue

        if s.startswith("menuentry "):
            tm = re.match(r"""^menuentry\s+(['"])(.*?)\1""", s)
            title = tm.group(2) if tm else ""
            id_m = re.search(r"""--id\s+(['"]?)([^\s'"{]+)\1""", s)
            entry_id = id_m.group(2) if id_m else ""
            opens = s.count("{")
            closes = s.count("}")
            depth = max(0, depth + opens - closes)
            if opens > closes:
                cur_ent = {"kind": "entry", "title": title, "id": entry_id, "linux": ""}
                ent_depth = depth
            continue

        depth = max(0, depth + s.count("{") - s.count("}"))
        if cur_sub is not None and depth < sub_depth:
            top_entries.append(cur_sub)
            cur_sub = None
    return top_entries


def _select_grub_entry(entries: list[dict[str, Any]], selector: str) -> dict[str, Any] | None:
    """Resolve a GRUB_DEFAULT / saved_entry selector ('0', '1>2', 'id', or 'sub>entry')."""
    sel = (selector or "").strip()
    if not sel:
        sel = "0"
    parts = [p.strip() for p in sel.split(">")]
    cur_list: list[dict[str, Any]] = entries
    chosen: dict[str, Any] | None = None
    for part in parts:
        chosen = None
        if part.isdigit():
            idx = int(part)
            if 0 <= idx < len(cur_list):
                chosen = cur_list[idx]
        else:
            for item in cur_list:
                if item.get("id") == part or item.get("title") == part:
                    chosen = item
                    break
        if chosen is None:
            return None
        cur_list = chosen.get("children") or []
    return chosen if (chosen and chosen.get("kind") == "entry") else None


def _read_grubenv_saved_entry(root: Path) -> str:
    for rel in ("boot/grub/grubenv", "boot/grub2/grubenv"):
        p = root / rel
        if p.is_file():
            for ln in _read_text(p).splitlines():
                if ln.startswith("saved_entry="):
                    return ln.split("=", 1)[1].strip()
    return ""


def _resolve_vmlinuz_symlink(root: Path) -> tuple[str, str]:
    for rel in ("boot/vmlinuz", "vmlinuz"):
        p = root / rel
        try:
            if p.is_symlink():
                target = os.readlink(p)
                kver = _extract_kver_from_vmlinuz(target)
                if kver:
                    return kver, f"symlink:/{rel}->{target}"
        except OSError:
            continue
    return "", ""


def _resolve_systemd_boot_kernel(root: Path) -> tuple[str, str]:
    for loader_rel, entries_rel in (
        ("boot/loader/loader.conf", "boot/loader/entries"),
        ("efi/loader/loader.conf", "efi/loader/entries"),
        ("boot/efi/loader/loader.conf", "boot/efi/loader/entries"),
    ):
        lp = root / loader_rel
        ep = root / entries_rel
        if not lp.is_file() or not ep.is_dir():
            continue
        default_pat = ""
        for ln in _read_text(lp).splitlines():
            s = ln.strip()
            if s.startswith("default "):
                default_pat = s.split(None, 1)[1].strip()
        try:
            confs = sorted(ep.glob("*.conf"))
        except OSError:
            confs = []
        if not confs:
            continue
        chosen = None
        if default_pat:
            import fnmatch

            matched = [c for c in confs if fnmatch.fnmatch(c.name, default_pat) or c.stem == default_pat]
            if matched:
                chosen = matched[-1]
        if chosen is None and len(confs) == 1:
            chosen = confs[0]
        if chosen is None:
            return "unknown", "systemd-boot:ambiguous"
        for ln in _read_text(chosen).splitlines():
            s = ln.strip()
            if s.startswith("linux "):
                kver = _extract_kver_from_vmlinuz(s.split(None, 1)[1].split()[0])
                if kver:
                    return kver, f"systemd-boot:{chosen.name}"
        return "unknown", f"systemd-boot:{chosen.name}(unversioned)"
    return "unknown", "unresolvable"


def _resolve_limine_kernel(root: Path) -> tuple[str, str]:
    for rel in ("boot/limine.conf", "boot/limine/limine.conf"):
        p = root / rel
        if not p.is_file():
            continue
        for ln in _read_text(p).splitlines():
            s = ln.strip()
            if s.lower().startswith("kernel_path:"):
                raw = s.split(":", 1)[1].strip()
                kver = _extract_kver_from_vmlinuz(raw.rsplit("/", 1)[-1])
                if kver:
                    return kver, f"limine:/{rel}"
    return "unknown", "unresolvable"


def resolve_next_boot_kernel(
    root: str | Path = "/",
    *,
    bootloader_kind: str | None = None,
) -> tuple[str, str]:
    """Resolve the kernel release version that will boot next, or ('unknown', reason)."""
    r = Path(root)
    bl_kind = bootloader_kind
    if bl_kind is None:
        distro = detect_distro(r)
        bl_kind = detect_bootloader(r, distro_family=distro.family, distro_id=distro.id).kind

    if bl_kind == "grub2":
        grub_def = _parse_grub_default_setting(r)
        target_sel = _read_grubenv_saved_entry(r) if grub_def == "saved" else grub_def
        grub_cfg_text = ""
        grub_cfg_src = ""
        for rel in ("boot/grub/grub.cfg", "boot/grub2/grub.cfg"):
            gp = r / rel
            if gp.is_file():
                grub_cfg_text = _read_text(gp)
                if grub_cfg_text:
                    grub_cfg_src = f"/{rel}"
                    break
        if grub_cfg_text:
            entries = _parse_grub_entries(grub_cfg_text)
            chosen = _select_grub_entry(entries, target_sel)
            if chosen and chosen.get("linux"):
                kver = _extract_kver_from_vmlinuz(chosen["linux"])
                if kver:
                    return kver, f"grub2:{grub_cfg_src}[GRUB_DEFAULT={grub_def}]"
        if grub_def in ("0", ""):
            sym_kver, sym_src = _resolve_vmlinuz_symlink(r)
            if sym_kver:
                return sym_kver, f"grub2:{sym_src}"
        return "unknown", f"grub2:unresolvable(GRUB_DEFAULT={grub_def})"

    if bl_kind == "systemd-boot":
        return _resolve_systemd_boot_kernel(r)

    if bl_kind == "limine":
        return _resolve_limine_kernel(r)

    return "unknown", f"{bl_kind or 'unknown'}:unresolvable"


def classify_module_path(path: str) -> str:
    """Classify a modinfo -n path as patched_override, stock, or missing."""
    s = (path or "").strip()
    if not s:
        return "missing"
    low = s.replace("\\", "/").lower()
    if "/updates/" in low or "/extra/" in low or "/weak-updates/" in low or "p2p" in low or "/dkms/" in low:
        return "patched_override"
    if "/kernel/" in low:
        return "stock"
    return "custom"


def _default_modinfo(kver: str, module: str) -> str:
    if not kver or kver == "unknown":
        return ""
    if not shutil.which("modinfo"):
        return ""
    try:
        r = subprocess.run(
            ["modinfo", "-k", kver, "-n", module],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if r.returncode == 0:
            lines = [ln.strip() for ln in r.stdout.splitlines() if ln.strip()]
            return lines[0] if lines else ""
    except Exception:
        pass
    return ""


def parse_dkms_status(text: str) -> list[dict[str, str]]:
    """Parse `dkms status` output into structured module/version/kernel/state records."""
    rows: list[dict[str, str]] = []
    for raw in text.splitlines():
        ln = raw.strip()
        if not ln:
            continue
        # Handles both modern `mod/ver, kver, arch: state` and legacy `mod, ver, kver, arch: state`.
        if ":" in ln:
            left, state = ln.rsplit(":", 1)
            state = state.strip()
        else:
            left, state = ln, ""
        parts = [p.strip() for p in left.split(",") if p.strip()]
        if not parts:
            continue
        if "/" in parts[0]:
            mod, ver = parts[0].split("/", 1)
            kver = parts[1] if len(parts) >= 2 else ""
            arch = parts[2] if len(parts) >= 3 else ""
        else:
            mod = parts[0]
            ver = parts[1] if len(parts) >= 2 else ""
            kver = parts[2] if len(parts) >= 3 else ""
            arch = parts[3] if len(parts) >= 4 else ""
        rows.append({"module": mod.strip(), "version": ver.strip(), "kernel": kver.strip(), "arch": arch.strip(), "state": state})
    return rows


def _default_dkms_status() -> list[dict[str, str]]:
    if not shutil.which("dkms"):
        return []
    try:
        r = subprocess.run(["dkms", "status"], capture_output=True, text=True, timeout=8, check=False)
        if r.returncode == 0 and r.stdout:
            return parse_dkms_status(r.stdout)
    except Exception:
        pass
    return []


def _default_apt_holds() -> list[str]:
    if not shutil.which("apt-mark"):
        return []
    try:
        r = subprocess.run(["apt-mark", "showhold"], capture_output=True, text=True, timeout=5, check=False)
        if r.returncode == 0:
            return [ln.strip() for ln in r.stdout.splitlines() if ln.strip()]
    except Exception:
        pass
    return []


def inspect_kernel_modules(
    kver: str,
    modinfo_fn: Callable[[str, str], str] = _default_modinfo,
) -> dict[str, dict[str, str]]:
    out: dict[str, dict[str, str]] = {}
    for mod in GUARD_MODULES:
        path = modinfo_fn(kver, mod) if (kver and kver != "unknown") else ""
        out[mod] = {"path": path, "kind": classify_module_path(path)}
    return out


def run_guard(
    target_kernel: str = "",
    *,
    root: str | Path = "/",
    running_kernel: str | None = None,
    bootloader_kind: str | None = None,
    modinfo_fn: Callable[[str, str], str] | None = None,
    dkms_fn: Callable[[], list[dict[str, str]]] | None = None,
    holds_fn: Callable[[], list[str]] | None = None,
) -> dict[str, Any]:
    """Audit running vs next-boot kernel modules, DKMS, reboot-required, and package holds (read-only)."""
    r = Path(root)
    run_k = running_kernel if running_kernel is not None else _running_kernel()
    distro = detect_distro(r)
    bl_info = detect_bootloader(r, distro_family=distro.family, distro_id=distro.id)
    bl_kind = bootloader_kind if bootloader_kind is not None else bl_info.kind

    if target_kernel and target_kernel.strip():
        next_k = target_kernel.strip()
        next_src = "cli:--kernel"
    else:
        next_k, next_src = resolve_next_boot_kernel(r, bootloader_kind=bl_kind)

    reboot_req_file = r / "var/run/reboot-required"
    reboot_pkgs_file = r / "var/run/reboot-required.pkgs"
    reboot_required = reboot_req_file.is_file() or reboot_pkgs_file.is_file()
    reboot_pkgs = [ln.strip() for ln in _read_text(reboot_pkgs_file).splitlines() if ln.strip()] if reboot_pkgs_file.is_file() else []

    mi = modinfo_fn or _default_modinfo
    run_mods = inspect_kernel_modules(run_k, modinfo_fn=mi)
    next_mods = inspect_kernel_modules(next_k, modinfo_fn=mi) if next_k != "unknown" else {
        m: {"path": "", "kind": "unknown"} for m in GUARD_MODULES
    }

    dkms_rows = (dkms_fn or _default_dkms_status)()
    holds = (holds_fn or _default_apt_holds)()
    next_headers_present = (r / "lib/modules" / next_k / "build").exists() if (next_k and next_k != "unknown") else False

    regressions: list[str] = []
    warnings: list[str] = []
    remediations: list[str] = []

    if next_k == "unknown":
        warnings.append(
            f"Could not resolve next-boot kernel automatically ({next_src}); pass `--kernel <VER>` to audit a specific installed kernel."
        )
    else:
        for mod in ("nvidia", "nvidia-uvm"):
            rk = run_mods[mod]["kind"]
            nk = next_mods[mod]["kind"]
            if rk == "patched_override" and nk != "patched_override":
                regressions.append(
                    f"Next-boot kernel {next_k} drops patched {mod} module "
                    f"(running: {run_mods[mod]['path']} -> next: {next_mods[mod]['path'] or 'MISSING'})."
                )
            elif rk != "missing" and nk == "missing":
                regressions.append(
                    f"Next-boot kernel {next_k} is missing the {mod} kernel module (running: {run_mods[mod]['path']})."
                )

        if run_mods["gpu_unlock"]["kind"] != "missing" and next_mods["gpu_unlock"]["kind"] == "missing":
            regressions.append(
                f"Next-boot kernel {next_k} is missing gpu_unlock (Tensor Core unlock active on {run_k} at {run_mods['gpu_unlock']['path']})."
            )

        if next_k != run_k and not regressions:
            warnings.append(f"Next boot will switch kernel from {run_k} to {next_k}; all tracked GPU modules are present.")

    has_any_patched = any(run_mods[m]["kind"] == "patched_override" for m in ("nvidia", "nvidia-uvm"))
    kernel_holds = [h for h in holds if "linux-image" in h or "linux-headers" in h or "nvidia" in h]
    if has_any_patched and not kernel_holds and distro.family == "ubuntu-debian":
        warnings.append(
            "Patched nvidia override modules are active with no APT kernel holds (`apt-mark showhold` has no linux-image hold); "
            "use `sudo apt update && sudo apt install --only-upgrade <pkg>` instead of `apt upgrade`."
        )

    if regressions:
        if any("nvidia" in msg for msg in regressions):
            remediations.append(
                f"Do NOT reboot yet: rebuild your patched open-gpu-kernel-modules (BAR1-P2P) for {next_k}, "
                f"or pin {run_k} as your default bootloader entry first."
            )
            remediations.append("To upgrade individual packages safely on Ubuntu/Debian, use `sudo apt update && sudo apt install --only-upgrade <pkg>`.")
        if any("gpu_unlock" in msg for msg in regressions):
            if next_headers_present:
                remediations.append(f"Build gpu_unlock for {next_k}: `sudo dkms autoinstall -k {next_k}`.")
            else:
                remediations.append(f"Install kernel headers for {next_k} (missing /lib/modules/{next_k}/build), then run `sudo dkms autoinstall -k {next_k}`.")

    if regressions:
        status = "DANGER_NEXT_BOOT_REGRESSION"
        headline = regressions[0]
    elif next_k == "unknown":
        status = "UNKNOWN"
        headline = f"Running {run_k}; next-boot kernel could not be resolved automatically ({next_src})."
    elif warnings:
        status = "WARN"
        headline = warnings[0]
    else:
        status = "OK"
        headline = f"Running {run_k} matches next-boot kernel {next_k}; all tracked GPU modules intact."

    return {
        "status": status,
        "safe_to_reboot": len(regressions) == 0 and next_k != "unknown",
        "headline": headline,
        "bootloader": bl_kind,
        "running_kernel": run_k,
        "next_kernel": next_k,
        "next_kernel_source": next_src,
        "kernel_mismatch": (next_k != "unknown" and next_k != run_k),
        "reboot_required": reboot_required,
        "reboot_required_pkgs": reboot_pkgs,
        "next_kernel_headers_present": next_headers_present,
        "running_modules": run_mods,
        "next_modules": next_mods,
        "dkms": dkms_rows,
        "apt_holds": holds,
        "regressions": regressions,
        "warnings": warnings,
        "remediations": remediations,
    }
