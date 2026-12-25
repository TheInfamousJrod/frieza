"""Read-only RTX 3090 hardware, topology, driver, and eligibility auditor."""
from __future__ import annotations

import importlib.util
import os
from pathlib import Path
import re
import shutil
import subprocess
from typing import Any

from frieza.bootloaders import detect_bootloader
from frieza.distros import detect_distro
from frieza.nvml import NVMLClient
from frieza.profiles import file_enables_p0
from frieza.thermals import RTX_3090_PCI_ID, is_root, is_rtx_3090, normalize_bdf, query_gpus, read_xid_count, resolve_user_home

P0_PROFILE_TOKEN = "0x166c5e"


def _read_text(path: str | Path) -> str:
    try:
        return Path(path).read_text(encoding="utf-8", errors="replace").strip()
    except OSError:
        return ""


def _read_sysfs_pci(bdf: str) -> dict[str, Any]:
    base = Path("/sys/bus/pci/devices") / bdf
    if not base.exists():
        return {}
    vendor = _read_text(base / "vendor")
    device = _read_text(base / "device")
    sub_v = _read_text(base / "subsystem_vendor")
    sub_d = _read_text(base / "subsystem_device")
    bar1_mib = None
    res_path = base / "resource"
    if res_path.exists():
        try:
            lines = res_path.read_text(encoding="utf-8").splitlines()
            if len(lines) >= 2:
                parts = lines[1].split()
                start, end = int(parts[0], 16), int(parts[1], 16)
                if end > start:
                    bar1_mib = (end - start + 1) // (1024 * 1024)
        except Exception:
            pass
    return {
        "pci_id": f"{vendor.replace('0x', '')}:{device.replace('0x', '')}".lower() if vendor and device else "",
        "subsystem_id": f"{sub_v.replace('0x', '')}:{sub_d.replace('0x', '')}".lower() if sub_v and sub_d else "",
        "bar1_mib": bar1_mib,
    }


def _decode_pci_pair_hex(raw_hex: str) -> str:
    """Decode nvidia-smi 32-bit PCI ID hex (0xDDDVVVV -> vvvv:dddd)."""
    s = raw_hex.strip().lower().replace("0x", "")
    if len(s) == 8 and all(ch in "0123456789abcdef" for ch in s):
        return f"{s[4:]}:{s[:4]}"
    return s


def parse_nvidia_smi_q_details(text: str) -> dict[str, dict[str, Any]]:
    """Extract VBIOS, BAR1 size, and PCIe link details per GPU index from `nvidia-smi -q`."""
    details: dict[str, dict[str, Any]] = {}
    cur_bdf = ""
    cur: dict[str, Any] = {}
    section = ""
    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            continue
        indent = len(raw) - len(raw.lstrip(" "))
        if raw.startswith("GPU ") and ":" in line:
            if cur_bdf:
                details[cur_bdf] = cur
            cur_bdf = normalize_bdf(line.split(None, 1)[1])
            cur = {}
            section = ""
        elif line.startswith("VBIOS Version"):
            cur["vbios"] = line.split(":", 1)[1].strip()
        elif line == "BAR1 Memory Usage":
            section = "bar1"
        elif line == "GPU Link Info":
            section = "pcie"
        elif line == "PCI":
            section = "pci"
        elif line.startswith("PCIe Generation"):
            section = "pcie_gen"
        elif line.startswith("Link Width"):
            section = "pcie_width"
        elif ":" not in line and indent <= 8:
            # Entering an unrelated subsection resets context so keys never leak across sections.
            section = ""
        elif line.startswith("Total") and section == "bar1":
            m = re.search(r"(\d+)\s*MiB", line)
            if m:
                cur["bar1_mib"] = int(m.group(1))
        elif line.startswith("Sub System Id") and section == "pci":
            cur["subsys_raw"] = _decode_pci_pair_hex(line.split(":", 1)[1])
        elif line.startswith("Device Id") and section == "pci":
            cur["devid_raw"] = _decode_pci_pair_hex(line.split(":", 1)[1])
        elif line.startswith("Current") and section == "pcie_gen":
            cur["pcie_gen_cur"] = line.split(":", 1)[1].strip()
        elif line.startswith("Max") and section == "pcie_gen":
            cur["pcie_gen_max"] = line.split(":", 1)[1].strip()
        elif line.startswith("Current") and section == "pcie_width":
            cur["pcie_width_cur"] = line.split(":", 1)[1].strip()
        elif line.startswith("Max") and section == "pcie_width":
            cur["pcie_width_max"] = line.split(":", 1)[1].strip()
    if cur_bdf:
        details[cur_bdf] = cur
    return details


def parse_topo_nvlink_pairs(text: str) -> list[tuple[int, int]]:
    pairs: set[tuple[int, int]] = set()
    col_indices: list[int] = []
    for raw in text.splitlines():
        ln = raw.strip()
        if not ln:
            continue
        parts = ln.split()
        if not col_indices and len(parts) >= 2 and parts[0].startswith("GPU") and parts[1].startswith("GPU"):
            col_indices = [int(p[3:]) for p in parts if p.startswith("GPU") and p[3:].isdigit()]
            continue
        if not parts[0].startswith("GPU") or not parts[0][3:].isdigit():
            continue
        if len(parts) > 1 and parts[1].startswith("GPU"):
            continue
        row_idx = int(parts[0][3:])
        for pos, tok in enumerate(parts[1:]):
            if pos >= len(col_indices) and col_indices:
                break
            col_idx = col_indices[pos] if col_indices else pos
            if tok.startswith("NV") and col_idx != row_idx:
                a, b = min(row_idx, col_idx), max(row_idx, col_idx)
                pairs.add((a, b))
    return sorted(pairs)


def parse_p2p_matrix(text: str, target_indices: set[int]) -> tuple[int, int]:
    ok = 0
    total = 0
    col_indices: list[int] = []
    for raw in text.splitlines():
        s = raw.strip()
        if not s:
            continue
        parts = s.split()
        if not col_indices and len(parts) >= 2 and parts[0].startswith("GPU") and parts[1].startswith("GPU"):
            col_indices = [int(p[3:]) for p in parts if p.startswith("GPU") and p[3:].isdigit()]
            continue
        if not parts[0].startswith("GPU") or not parts[0][3:].isdigit():
            continue
        if len(parts) > 1 and parts[1].startswith("GPU"):
            continue
        row_idx = int(parts[0][3:])
        if row_idx not in target_indices:
            continue
        for pos, tok in enumerate(parts[1:]):
            if pos >= len(col_indices) and col_indices:
                break
            col_idx = col_indices[pos] if col_indices else pos
            if col_idx in target_indices and col_idx != row_idx:
                total += 1
                if tok == "OK":
                    ok += 1
    return ok, total


def _detect_driver() -> dict[str, Any]:
    ver = ""
    try:
        r = subprocess.run(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if r.returncode == 0 and r.stdout.strip():
            ver = r.stdout.strip().splitlines()[0].strip()
    except Exception:
        pass
    is_open = False
    try:
        r = subprocess.run(["modinfo", "-F", "license", "nvidia"], capture_output=True, text=True, timeout=5, check=False)
        if r.returncode == 0:
            is_open = "mit" in r.stdout.lower() or "gpl" in r.stdout.lower()
    except Exception:
        pass
    params_text = _read_text("/proc/driver/nvidia/params")
    rebar_param = None
    m = re.search(r"^EnableResizableBar:\s*(\d+)", params_text, re.MULTILINE)
    if m:
        rebar_param = int(m.group(1))
    rebar_cfg = Path("/etc/modprobe.d/99-frieza-rebar.conf").is_file()
    return {
        "version": ver,
        "open_kernel_module": is_open,
        "rebar_param": rebar_param,
        "rebar_modprobe_configured": rebar_cfg,
    }


def _detect_secure_boot() -> str:
    if shutil.which("mokutil"):
        try:
            r = subprocess.run(["mokutil", "--sb-state"], capture_output=True, text=True, timeout=5, check=False)
            out = (r.stdout + r.stderr).lower()
            if "secureboot enabled" in out:
                return "enabled"
            if "secureboot disabled" in out:
                return "disabled"
        except Exception:
            pass
    efivars = Path("/sys/firmware/efi/efivars")
    if efivars.exists():
        matches = list(efivars.glob("SecureBoot-*"))
        if matches:
            try:
                raw = matches[0].read_bytes()
                if len(raw) >= 5:
                    return "enabled" if raw[4] == 1 else "disabled"
            except OSError:
                pass
    return "unknown"


def _detect_p0_profile(driver_version: str = "") -> dict[str, Any]:
    sys_rc = Path("/etc/nvidia/nvidia-application-profiles-rc")
    usr_rc = resolve_user_home() / ".nv/nvidia-application-profiles-rc"
    sys_ok = file_enables_p0(sys_rc)
    usr_ok = file_enables_p0(usr_rc)
    ver_ok = True
    if driver_version:
        from frieza.profiles import _parse_driver_tuple
        parsed = _parse_driver_tuple(driver_version)
        if parsed is not None and parsed < (595, 45, 4):
            ver_ok = False
    return {
        "system_active": sys_ok and ver_ok,
        "user_active": usr_ok and ver_ok,
        "active": (sys_ok or usr_ok) and ver_ok,
        "driver_supported": ver_ok,
    }


def parse_gpu_unlock_bdfs(journal_text: str) -> set[str]:
    found: set[str] = set()
    for m in re.finditer(r"pci\s+([0-9a-fA-F:.]+):\s+gpu_unlock:\s+unlocked", journal_text):
        found.add(normalize_bdf(m.group(1)))
    return found


def _detect_gpu_unlock(g3090_bdfs: list[str] | None = None) -> dict[str, Any]:
    loaded = Path("/sys/module/gpu_unlock").exists()
    if not loaded:
        try:
            r = subprocess.run(["lsmod"], capture_output=True, text=True, timeout=5, check=False)
            loaded = any(ln.startswith("gpu_unlock ") for ln in r.stdout.splitlines())
        except Exception:
            pass
    targets_param = _read_text("/sys/module/gpu_unlock/parameters/targets")
    unlocked_bdfs: list[str] = []
    if loaded:
        try:
            rj = subprocess.run(
                ["journalctl", "-k", "-b", "--no-pager"],
                capture_output=True,
                text=True,
                timeout=8,
                check=False,
            )
            if rj.returncode == 0 and rj.stdout:
                unlocked_bdfs = sorted(parse_gpu_unlock_bdfs(rj.stdout))
        except Exception:
            pass
    expected = sorted(normalize_bdf(b) for b in (g3090_bdfs or []) if b and b != "n/a")
    missing_bdfs = [b for b in expected if b not in unlocked_bdfs] if unlocked_bdfs else []
    return {
        "loaded": loaded,
        "targets_param": targets_param,
        "unlocked_bdfs": unlocked_bdfs,
        "missing_bdfs": missing_bdfs,
        "query_tool_present": shutil.which("query-tensor-rates") is not None,
    }


def _read_aer_sum(path: Path) -> dict[str, int] | None:
    if not path.exists():
        return None
    txt = _read_text(path)
    if not txt:
        return None
    out: dict[str, int] = {}
    for ln in txt.splitlines():
        parts = ln.split()
        if len(parts) == 2 and parts[1].isdigit():
            val = int(parts[1])
            if val > 0 or parts[0] in ("RxErr", "BadTLP", "BadDLLP", "TOTAL_ERR_COR", "TOTAL_ERR_NONFATAL"):
                out[parts[0]] = val
    return out


def _parse_humming_tuple(ver: str) -> tuple[int, int, int, int] | None:
    """Parse humming-kernels version including PEP 440 .postN (e.g. '0.1.21.post1')."""
    s = ver.strip()
    m = re.match(r"^(\d+)\.(\d+)\.(\d+)(?:\.post(\d+))?", s)
    if not m:
        return None
    return (int(m.group(1)), int(m.group(2)), int(m.group(3)), int(m.group(4) or 0))


def detect_humming_version(target_vllm_dir: Path | None = None) -> dict[str, Any]:
    """Detect installed humming-kernels version in active env or next to target_vllm_dir."""
    min_rec = "0.1.21.post1"
    min_tup = (0, 1, 21, 1)
    ver: str | None = None

    if target_vllm_dir is not None:
        site_dir = target_vllm_dir.parent
        vp = site_dir / "humming" / "_version.py"
        if vp.is_file():
            txt = _read_text(vp)
            m = re.search(r'__version__\s*=\s*[\'"]([^\'"]+)[\'"]', txt)
            if m:
                ver = m.group(1).strip()
        if ver is None:
            for meta in sorted(site_dir.glob("humming_kernels-*.dist-info/METADATA")):
                txt = _read_text(meta)
                m = re.search(r"^Version:\s*(.+)$", txt, re.MULTILINE)
                if m:
                    ver = m.group(1).strip()
                    break
    else:
        import importlib.metadata

        for pkg in ("humming-kernels", "humming"):
            try:
                ver = importlib.metadata.version(pkg)
                if ver:
                    break
            except Exception:
                continue

    parsed = _parse_humming_tuple(ver) if ver else None
    source_build = parsed == (0, 0, 0, 0)
    needs_upgrade = parsed is not None and not source_build and parsed < min_tup
    return {
        "installed": ver is not None,
        "version": ver,
        "source_build": source_build,
        "needs_upgrade": needs_upgrade,
        "min_recommended": min_rec,
    }


def _memlock_configured_on_disk(
    limits_dir: Path = Path("/etc/security/limits.d"),
    limits_conf: Path = Path("/etc/security/limits.conf"),
) -> bool:
    """Return True if '* soft/hard/- memlock unlimited' is configured on disk."""
    candidates: list[Path] = []
    try:
        if limits_dir.is_dir():
            candidates.extend(sorted(limits_dir.glob("*.conf")))
    except OSError:
        pass
    try:
        if limits_conf.is_file():
            candidates.append(limits_conf)
    except OSError:
        pass
    for p in candidates:
        txt = _read_text(p)
        for ln in txt.splitlines():
            line = ln.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            if (
                len(parts) >= 4
                and parts[0] == "*"
                and parts[1] in ("soft", "hard", "-")
                and parts[2] == "memlock"
                and parts[3].lower() == "unlimited"
            ):
                return True
    return False


def detect_inference_engines(
    search_roots: list[Path] | None = None,
    check_docker: bool = True,
) -> dict[str, Any]:
    """Read-only bounded scan for host vLLM/SGLang packages and Docker containers."""
    specs = {
        "vllm": Path("distributed/device_communicators/cuda_communicator.py"),
        "sglang": Path("srt/distributed/parallel_state.py"),
    }
    marker = "# >>> frieza-comm"
    seen: set[Path] = set()
    installs: list[dict[str, Any]] = []

    def _record(eng: str, pkg_dir: Path, source: str) -> None:
        anchor = pkg_dir / specs[eng]
        try:
            if not anchor.is_file():
                return
            resolved = pkg_dir.resolve()
        except OSError:
            return
        if resolved in seen:
            return
        seen.add(resolved)
        patched = marker in _read_text(anchor)
        humming = detect_humming_version(resolved) if eng == "vllm" else None
        installs.append(
            {
                "engine": eng,
                "path": str(resolved),
                "patched": patched,
                "humming": humming,
                "source": source,
            }
        )

    roots = search_roots if search_roots is not None else [resolve_user_home(), Path("/opt")]
    for eng in ("vllm", "sglang"):
        # 1. Active Python (only when using default system roots)
        if search_roots is None:
            try:
                sp = importlib.util.find_spec(eng)
                if sp and sp.submodule_search_locations:
                    for loc in sp.submodule_search_locations:
                        _record(eng, Path(loc), "active python")
            except Exception:
                pass
            # 2. Executable on PATH
            exe = shutil.which(eng)
            if exe:
                try:
                    bin_dir = Path(exe).resolve().parent
                    for cand in bin_dir.parent.glob(f"lib/python*/site-packages/{eng}"):
                        _record(eng, cand, "PATH")
                except OSError:
                    pass
            # 3. Active VIRTUAL_ENV / CONDA_PREFIX
            for env_key, src_lbl in (("VIRTUAL_ENV", "venv"), ("CONDA_PREFIX", "conda")):
                base = os.environ.get(env_key, "")
                if base:
                    try:
                        for cand in Path(base).glob(f"lib/python*/site-packages/{eng}"):
                            _record(eng, cand, src_lbl)
                    except OSError:
                        pass

        # 4. Bounded scan of common venv/conda layouts under search_roots
        patterns = (
            f"*venv*/lib/python*/site-packages/{eng}",
            f".*venv*/lib/python*/site-packages/{eng}",
            f"*/*venv*/lib/python*/site-packages/{eng}",
            f"*/.*venv*/lib/python*/site-packages/{eng}",
            f"miniconda*/envs/*/lib/python*/site-packages/{eng}",
            f"anaconda*/envs/*/lib/python*/site-packages/{eng}",
            f"mambaforge/envs/*/lib/python*/site-packages/{eng}",
            f"miniforge*/envs/*/lib/python*/site-packages/{eng}",
        )
        for root in roots:
            try:
                if not root.exists():
                    continue
            except OSError:
                continue
            for pat in patterns:
                try:
                    for cand in sorted(root.glob(pat)):
                        _record(eng, cand, "venv/conda")
                except OSError:
                    continue

    containers: list[dict[str, str]] = []
    if check_docker and shutil.which("docker"):
        try:
            rp = subprocess.run(
                ["docker", "ps", "--format", "{{.Names}}\t{{.Image}}\t{{.Command}}"],
                capture_output=True,
                text=True,
                timeout=3,
                check=False,
            )
            if rp.returncode == 0 and rp.stdout:
                for ln in rp.stdout.splitlines():
                    parts = ln.split("\t", 2)
                    if len(parts) < 2:
                        continue
                    name = parts[0].strip()
                    image = parts[1].strip()
                    cmd = parts[2].strip() if len(parts) > 2 else ""
                    hay = f"{image} {cmd}".lower()
                    for eng in ("vllm", "sglang"):
                        if eng in hay:
                            containers.append({"name": name, "image": image, "engine": eng})
                            break
        except Exception:
            pass

    return {"installs": installs, "docker_containers": containers}


def audit_host_env(
    gpus: list[dict[str, Any]],
    env: dict[str, str] | None = None,
    mounts_text: str | None = None,
    persistenced_args: str | None = None,
    numa_balancing_text: str | None = None,
    memlock_kib: int | str | None = None,
    humming_info: dict[str, Any] | None = None,
    memlock_configured: bool | None = None,
) -> dict[str, Any]:
    """Read-only audit of persistence mode, /dev/shm, memlock, IOMMU, NUMA, PCIe link, and env vars."""
    e = env if env is not None else dict(os.environ)
    g3090 = [g for g in gpus if g.get("is_3090")]
    warnings: list[str] = []
    notes: list[str] = []

    # Persistence mode check
    pm_disabled = [g["index"] for g in gpus if str(g.get("persistence_mode") or "").lower() == "disabled"]
    no_pm_flag = False
    if persistenced_args is not None:
        no_pm_flag = "--no-persistence-mode" in persistenced_args
    else:
        try:
            rp = subprocess.run(["ps", "-eo", "args"], capture_output=True, text=True, timeout=5, check=False)
            if rp.returncode == 0:
                no_pm_flag = any("nvidia-persistenced" in ln and "--no-persistence-mode" in ln for ln in rp.stdout.splitlines())
        except Exception:
            pass
    if pm_disabled or no_pm_flag:
        warnings.append(
            f"Persistence mode disabled on GPU(s) {pm_disabled or 'service'}"
            + (" (nvidia-persistenced uses --no-persistence-mode)." if no_pm_flag else ".")
        )

    # /dev/shm size and huge= option
    shm_gib = None
    shm_huge = "unknown"
    try:
        if hasattr(os, "statvfs"):
            st = os.statvfs("/dev/shm")
            shm_gib = round((st.f_frsize * st.f_blocks) / (1024**3), 1)
    except OSError:
        pass
    mtxt = mounts_text if mounts_text is not None else _read_text("/proc/mounts")
    for ln in mtxt.splitlines():
        parts = ln.split()
        if len(parts) >= 4 and parts[1] == "/dev/shm":
            opts = parts[3].split(",")
            shm_huge = next((o.split("=", 1)[1] for o in opts if o.startswith("huge=")), "never")
            break
    if shm_huge == "never":
        warnings.append("/dev/shm lacks huge=within_size (run `frieza apply shm-hugepages --persist --yes` to reduce IPC TLB misses).")

    # RLIMIT_MEMLOCK
    memlock_val: int | str = "unknown"
    if memlock_kib is not None:
        memlock_val = memlock_kib
    else:
        try:
            import resource  # Linux only

            soft, _ = resource.getrlimit(resource.RLIMIT_MEMLOCK)
            memlock_val = "unlimited" if soft == resource.RLIM_INFINITY else int(soft // 1024)
        except Exception:
            pass
    ml_cfg = memlock_configured if memlock_configured is not None else _memlock_configured_on_disk()
    memlock_relogin_needed = False
    if isinstance(memlock_val, int) and not isinstance(memlock_val, bool) and memlock_val < 65536:
        if ml_cfg:
            memlock_relogin_needed = True
            notes.append(
                f"RLIMIT_MEMLOCK is {memlock_val} KiB in this existing shell, but unlimited is configured in "
                "/etc/security/limits.d/; open a new SSH/login session to pick it up."
            )
        else:
            warnings.append(f"RLIMIT_MEMLOCK is low ({memlock_val} KiB); recommend unlimited for pinned UVA/SHM buffers.")

    # IOMMU group type and AER per 3090
    iommu_types: dict[str, str] = {}
    aer: dict[str, dict[str, Any]] = {}
    pcie_degraded: list[str] = []
    for g in g3090:
        bdf = g.get("pci_bus_id", "n/a")
        if bdf != "n/a":
            dev_dir = Path("/sys/bus/pci/devices") / bdf
            it = _read_text(dev_dir / "iommu_group" / "type")
            if it:
                iommu_types[bdf] = it
                if it != "identity":
                    warnings.append(f"GPU {g['index']} ({bdf}) IOMMU group type is '{it}' (expected 'identity' via iommu=pt).")
            cor = _read_aer_sum(dev_dir / "aer_dev_correctable")
            nf = _read_aer_sum(dev_dir / "aer_dev_nonfatal")
            parent_bdf = ""
            p_cor = None
            p_nf = None
            try:
                resolved = dev_dir.resolve()
                parent_dir = resolved.parent
                if parent_dir != resolved and (parent_dir / "aer_dev_correctable").exists():
                    parent_bdf = parent_dir.name
                    p_cor = _read_aer_sum(parent_dir / "aer_dev_correctable")
                    p_nf = _read_aer_sum(parent_dir / "aer_dev_nonfatal")
            except OSError:
                pass
            if cor is not None or nf is not None or p_cor is not None or p_nf is not None:
                entry: dict[str, Any] = {"correctable": cor or {}, "nonfatal": nf or {}}
                if parent_bdf:
                    entry["parent_bdf"] = parent_bdf
                    entry["parent_correctable"] = p_cor or {}
                    entry["parent_nonfatal"] = p_nf or {}
                aer[bdf] = entry
            p_cor_tot = sum(int(v) for v in (p_cor or {}).values())
            p_nf_tot = sum(int(v) for v in (p_nf or {}).values())
            if p_nf_tot > 0:
                warnings.append(f"GPU {g['index']} upstream PCIe port {parent_bdf} logged {p_nf_tot} nonfatal AER error(s).")
            elif p_cor_tot >= 10:
                warnings.append(f"GPU {g['index']} upstream PCIe port {parent_bdf} logged {p_cor_tot} correctable AER error(s).")
        replays = g.get("pcie_replay_counter")
        if isinstance(replays, int) and replays >= 100:
            warnings.append(
                f"GPU {g['index']} ({bdf}) PCIe replay counter is {replays} (>= 100); inspect slot/riser seating if Xids occur."
            )
        gen_s = str(g.get("pcie_gen", "")).split("/")[0].strip()
        wid_s = str(g.get("pcie_width", "")).split("/")[0].strip().lstrip("x")
        if gen_s.isdigit() and int(gen_s) < 4 and (g.get("util_pct") or 0) >= 50:
            pcie_degraded.append(f"G{g['index']}: Gen{gen_s}")
        if wid_s.isdigit() and int(wid_s) < 16:
            pcie_degraded.append(f"G{g['index']}: x{wid_s}")
    if pcie_degraded:
        warnings.append(f"PCIe link below Gen4 x16 on RTX 3090(s): {', '.join(pcie_degraded)}.")

    # NUMA
    numa_nodes = len(list(Path("/sys/devices/system/node").glob("node[0-9]*"))) if Path("/sys/devices/system/node").exists() else 0
    numa_bal = numa_balancing_text if numa_balancing_text is not None else _read_text("/proc/sys/kernel/numa_balancing")

    # PCIe ACSCtl (root only, multi-GPU P2P rigs only)
    acs_enabled_ports: list[str] = []
    if len(g3090) >= 2 and is_root() and shutil.which("lspci"):
        try:
            ra = subprocess.run(["lspci", "-vvv", "-d", "::0604"], capture_output=True, text=True, timeout=5, check=False)
            if ra.returncode == 0:
                cur_p = ""
                for ln in ra.stdout.splitlines():
                    if ln and not ln[0].isspace():
                        cur_p = ln.split()[0]
                    elif "ACSCtl:" in ln and ("SrcValid+" in ln or "ReqRedir+" in ln or "CmpltRedir+" in ln):
                        if cur_p:
                            acs_enabled_ports.append(cur_p)
        except Exception:
            pass

    # Env var checks
    alloc_conf = e.get("PYTORCH_CUDA_ALLOC_CONF", "")
    if len(gpus) >= 2 and "expandable_segments:true" in alloc_conf.lower():
        warnings.append(
            "PYTORCH_CUDA_ALLOC_CONF contains expandable_segments:True with >=2 GPUs: "
            "avoid on SGLang or PyTorch-allocator CUDA IPC (safe on vLLM long-context with Frieza's raw cudaMalloc communicators)."
        )
    if e.get("CUDA_DEVICE_MAX_CONNECTIONS", "") == "1":
        warnings.append("CUDA_DEVICE_MAX_CONNECTIONS=1 serializes Copy-Engine DMA streams; omit or set >= 4 for CE overlap.")

    # Legacy pcie_aspm=off & relaxed-ordering advisories
    cmdline_tokens = _read_text("/proc/cmdline").split()
    if "pcie_aspm=off" in cmdline_tokens and "pcie_aspm.policy=performance" not in cmdline_tokens:
        notes.append(
            "Kernel cmdline uses legacy pcie_aspm=off (leaves BIOS ASPM untouched and blocks ACPI _OSC OS control); "
            "switch to pcie_aspm.policy=performance at the next planned reboot."
        )
    ro_param = _read_text("/sys/module/nvidia/parameters/NVreg_EnablePCIERelaxedOrderingMode")
    ro_conf = _read_text("/etc/modprobe.d/99-frieza-relaxed-ordering.conf")
    if len(g3090) >= 2 and (ro_param == "1" or "NVreg_EnablePCIERelaxedOrderingMode=1" in ro_conf):
        warnings.append(
            "NVreg_EnablePCIERelaxedOrderingMode=1 is enabled with >= 2 RTX 3090s; "
            "verify custom flag-polling BAR1-P2P communicators with verify_comm.py --jitter."
        )

    h_info = humming_info if humming_info is not None else detect_humming_version()
    if h_info.get("needs_upgrade"):
        warnings.append(
            f"humming-kernels {h_info.get('version')} detected (< {h_info.get('min_recommended')}); "
            "upgrading to >= 0.1.21.post1 eliminates per-launch overhead (+1-4% SM86 decode, -35% prefill TTFT on vLLM)."
        )

    return {
        "persistence_mode_disabled_gpus": pm_disabled,
        "persistenced_no_pm_flag": no_pm_flag,
        "shm_gib": shm_gib,
        "shm_huge": shm_huge,
        "memlock_kib": memlock_val,
        "memlock_configured": ml_cfg,
        "memlock_relogin_needed": memlock_relogin_needed,
        "iommu_types": iommu_types,
        "aer": aer,
        "numa_nodes": numa_nodes,
        "numa_balancing": numa_bal or "unknown",
        "pcie_degraded": pcie_degraded,
        "acs_enabled_ports": acs_enabled_ports,
        "humming": h_info,
        "warnings": warnings,
        "notes": notes,
    }


def _detect_cpu() -> dict[str, Any]:
    gov_nodes = sorted(Path("/sys/devices/system/cpu").glob("cpu[0-9]*/cpufreq/scaling_governor"))
    gov_vals = [v for p in gov_nodes if (v := _read_text(p))]
    if not gov_vals:
        gov = _read_text("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor")
    elif len(set(gov_vals)) == 1:
        gov = gov_vals[0]
    else:
        uniq = ", ".join(sorted(set(gov_vals)))
        gov = f"mixed ({uniq})"
    epp = _read_text("/sys/devices/system/cpu/cpu0/cpufreq/energy_performance_preference")
    board_vendor = _read_text("/sys/devices/virtual/dmi/id/board_vendor")
    board_name = _read_text("/sys/devices/virtual/dmi/id/board_name")
    bios_version = _read_text("/sys/devices/virtual/dmi/id/bios_version")
    mem_gb = None
    meminfo = _read_text("/proc/meminfo")
    m = re.search(r"^MemTotal:\s*(\d+)\s*kB", meminfo, re.MULTILINE)
    if m:
        mem_gb = round(int(m.group(1)) / (1024 * 1024), 1)
    dmi_ram = None
    if is_root() and shutil.which("dmidecode"):
        try:
            r = subprocess.run(["dmidecode", "-t", "memory"], capture_output=True, text=True, timeout=8, check=False)
            if r.returncode == 0:
                populated = re.findall(r"Configured Memory Speed:\s*(\d+\s*MT/s)", r.stdout)
                types = re.findall(r"Type:\s*(DDR\d+)", r.stdout)
                if populated:
                    dmi_ram = {
                        "dimms": len(populated),
                        "type": types[0] if types else "",
                        "configured_speed": populated[0],
                    }
        except Exception:
            pass
    return {
        "governor": gov or "unknown",
        "epp": epp or "unknown",
        "board_vendor": board_vendor,
        "board_name": board_name,
        "bios_version": bios_version,
        "ram_gib": mem_gb,
        "dmi_ram": dmi_ram,
    }


def _detect_boot_info(distro_family: str, distro_id: str) -> dict[str, Any]:
    bl = detect_bootloader("/", distro_family=distro_family, distro_id=distro_id)
    cmdline = _read_text("/proc/cmdline")
    cfg_txt = ""
    if bl.config_path:
        cp = Path(bl.config_path)
        try:
            is_dir = cp.is_dir()
        except OSError:
            is_dir = False
        if is_dir:
            parts = []
            try:
                for conf in sorted(cp.glob("*.conf")):
                    parts.append(_read_text(str(conf)))
            except OSError:
                pass
            cfg_txt = "\n".join(parts)
        else:
            cfg_txt = _read_text(bl.config_path)
    pending_kflags = bool(cfg_txt) and ("iommu=pt" in cfg_txt) and (
        "pcie_aspm.policy=performance" in cfg_txt or "pcie_aspm=off" in cfg_txt
    )
    pending_realloc = bool(cfg_txt) and ("pci=realloc=on" in cfg_txt)
    try:
        is_uefi = Path("/sys/firmware/efi").exists()
    except OSError:
        is_uefi = False
    cmdline_tokens = cmdline.split()
    return {
        "kind": bl.kind,
        "config_path": bl.config_path,
        "update_command": " ".join(bl.update_command),
        "has_btrfs_snapshots": bl.has_btrfs_snapshots,
        "declarative": bl.declarative,
        "cmdline": cmdline,
        "has_iommu_pt": "iommu=pt" in cmdline_tokens,
        "has_pcie_aspm_perf": "pcie_aspm.policy=performance" in cmdline_tokens,
        "has_pcie_aspm_off": "pcie_aspm=off" in cmdline_tokens,
        "has_pci_realloc": "pci=realloc=on" in cmdline_tokens,
        "pending_kflags": pending_kflags,
        "pending_realloc": pending_realloc,
        "uefi": is_uefi,
    }


def build_eligibility_matrix(
    gpus: list[dict[str, Any]],
    topology: dict[str, Any],
    driver: dict[str, Any],
    p0: dict[str, Any],
    gpu_unlock: dict[str, Any],
    cpu: dict[str, Any],
    boot: dict[str, Any],
    nccl_graph: dict[str, Any] | None = None,
    boot_guard: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Classify every RTX 3090 optimization into clear sudo/reboot/manual tiers."""
    g3090 = [g for g in gpus if g.get("is_3090")]
    count = len(g3090)
    all_rebar = bool(g3090) and all((g.get("bar1_mib") or 0) >= 24576 for g in g3090)
    any_256 = any((g.get("bar1_mib") or 0) <= 256 for g in g3090 if g.get("bar1_mib") is not None)
    p2p_ok = topology.get("p2p_ok_3090_pairs", 0)
    p2p_tot = topology.get("p2p_total_3090_pairs", 0)
    nvl_pairs = topology.get("nvlink_pairs_count", 0)

    items: list[dict[str, Any]] = []

    if boot_guard and boot_guard.get("status") == "DANGER_NEXT_BOOT_REGRESSION":
        items.append(
            {
                "id": "boot_guard",
                "title": "Next-Boot Kernel / Module Safety",
                "status": "WARNING_NEXT_BOOT_REGRESSION",
                "summary": str(boot_guard.get("headline") or "Next-boot kernel drops active GPU override/DKMS modules."),
                "command": "./frieza guard",
            }
        )

    if p0.get("driver_supported") is False:
        p0_status = "UNSUPPORTED_DRIVER"
        p0_sum = f"Requires NVIDIA driver >= 595.45.4 (detected {driver.get('version') or 'older'}); upgrade driver to unlock CUDA P0."
    elif p0.get("active"):
        p0_status = "ALREADY_ACTIVE"
        p0_sum = "Active (CudaNoStablePerfLimit 0x166c5e=0)."
    else:
        p0_status = "ELIGIBLE_NO_SUDO"
        p0_sum = "User-level ~/.nv profile lifts CUDA from P2 (9,501 MHz) to P0 (9,751 MHz) without root."
    items.append(
        {
            "id": "p0_unlock",
            "title": "CUDA P0 Memory Lock",
            "status": p0_status,
            "summary": p0_sum,
            "command": "./frieza apply p0-unlock",
        }
    )

    if count >= 2:
        comm_note = (
            f"Biggest speedup on your {nvl_pairs} NVLink4 pair(s) (TP2/TP4 hierarchical); also supports bridgeless PCIe mode."
            if nvl_pairs > 0
            else "No NVLink detected: use bridgeless PCIe Copy-Engine mode (VLLM_PCIE_COMM=1 / SGLANG_PCIE_COMM=1, zero bridges needed)."
        )
        items.append(
            {
                "id": "comm_patch",
                "title": "Multi-GPU Comm (vLLM / SGLang)",
                "status": "OPTIONAL_ENGINE",
                "summary": comm_note,
                "command": "./frieza comm install --engine vllm --target-dir <path>",
            }
        )
        if nccl_graph:
            dev_csv = ",".join(str(d) for d in nccl_graph.get("devs") or [])
            items.append(
                {
                    "id": "nccl_tune",
                    "title": "NCCL Tree AllReduce Graph",
                    "status": "ALREADY_ACTIVE",
                    "summary": (
                        f"Tuned NCCL graph active for TP={nccl_graph.get('world_size')} (GPUs {dev_csv}; "
                        f"Ring speed {nccl_graph.get('ring_speedintra'):g}/{nccl_graph.get('ring_speedinter'):g}, "
                        "Ring kept legal for int8 AllGather/Broadcast)."
                    ),
                    "command": "./frieza tune-nccl --revert",
                }
            )
        else:
            items.append(
                {
                    "id": "nccl_tune",
                    "title": "NCCL Tree AllReduce Graph",
                    "status": "OPTIONAL_ENGINE",
                    "summary": (
                        "Non-root PyTorch probe testing Ring vs Tree large-message AllReduce "
                        "(writes ~/.config/frieza/nccl_graph.xml only if Tree wins and int8 AllGather passes)."
                    ),
                    "command": "./frieza tune-nccl",
                }
            )

    gov_ok = cpu.get("governor") == "performance"
    items.append(
        {
            "id": "cpu_governor",
            "title": "CPU Performance Governor",
            "status": "ALREADY_ACTIVE" if gov_ok else "ELIGIBLE_RUNTIME_SUDO",
            "summary": f"Current governor: {cpu.get('governor', 'unknown')} / EPP: {cpu.get('epp', 'unknown')}.",
            "command": "./frieza apply cpu-governor",
        }
    )

    tuned_3090 = [
        g for g in g3090 if (g.get("gpc_offset_mhz") or 0) > 0 or (g.get("mem_offset_mhz") or 0) > 0
    ]
    if count == 0:
        items.append(
            {
                "id": "vf_profile",
                "title": "V/F Undervolt + Power Cap",
                "status": "NOT_APPLICABLE",
                "summary": "No RTX 3090 detected on this host.",
                "command": "./frieza doctor",
            }
        )
    elif tuned_3090:
        sample = ", ".join(
            f"G{g['index']}(+{g.get('gpc_offset_mhz') or 0}/+{g.get('mem_offset_mhz') or 0})"
            for g in tuned_3090[:4]
        )
        if len(tuned_3090) > 4:
            sample += f" +{len(tuned_3090) - 4} more"
        items.append(
            {
                "id": "vf_profile",
                "title": "V/F Undervolt + Power Cap",
                "status": "ALREADY_ACTIVE",
                "summary": f"Live NVML offsets detected on {len(tuned_3090)}/{count} RTX 3090(s): {sample}.",
                "command": "./frieza profile status",
            }
        )
    else:
        items.append(
            {
                "id": "vf_profile",
                "title": "V/F Undervolt + Power Cap",
                "status": "ELIGIBLE_RUNTIME_SUDO",
                "summary": "Apply a preset or run per-card binning, then verify stability with a 30-min soak.",
                "command": "./frieza wizard",
            }
        )

    has_aspm_perf = bool(boot.get("has_pcie_aspm_perf"))
    has_aspm_off = bool(boot.get("has_pcie_aspm_off"))
    kflags_ok = bool(boot.get("has_iommu_pt")) and (has_aspm_perf or has_aspm_off)
    need_realloc = count >= 4 and not boot.get("has_pci_realloc")
    if kflags_ok and not need_realloc:
        k_status = "ALREADY_ACTIVE"
        k_summary = (
            "iommu=pt and pcie_aspm.policy=performance active."
            if has_aspm_perf
            else "iommu=pt and legacy pcie_aspm=off active (recommend switching to pcie_aspm.policy=performance on next reboot to keep ACPI _OSC OS control)."
        )
    elif (not kflags_ok and boot.get("pending_kflags")) or (kflags_ok and need_realloc and boot.get("pending_realloc")):
        k_status = "PENDING_REBOOT"
        k_summary = (
            "Written to bootloader config; reboot to activate pci=realloc=on."
            if (kflags_ok and need_realloc)
            else "Written to bootloader config; reboot to activate iommu=pt and pcie_aspm.policy=performance."
        )
    else:
        k_status = "ELIGIBLE_REBOOT_REQUIRED"
        k_summary = "Adds iommu=pt and pcie_aspm.policy=performance" + (" (recommends pci=realloc=on for 4+ GPUs)." if need_realloc else ".")
    items.append(
        {
            "id": "kernel_flags",
            "title": "PCIe / IOMMU Kernel Flags",
            "status": k_status,
            "summary": k_summary,
            "command": "./frieza apply kernel-flags",
        }
    )

    if count == 0:
        items.append(
            {
                "id": "tensor_unlock",
                "title": "Tensor Core Unlock (71 -> 142 TFLOPS)",
                "status": "NOT_APPLICABLE",
                "summary": "No RTX 3090 detected on this host.",
                "command": "./frieza doctor",
            }
        )
    else:
        items.append(
            {
                "id": "tensor_unlock",
                "title": "Tensor Core Unlock (71 -> 142 TFLOPS)",
                "status": "ALREADY_ACTIVE" if (gpu_unlock.get("loaded") and not gpu_unlock.get("missing_bdfs")) else "ELIGIBLE_REBOOT_REQUIRED",
                "summary": (
                    (
                        f"gpu_unlock loaded (targets={gpu_unlock.get('targets_param') or 'n/a'}, {len(gpu_unlock.get('unlocked_bdfs') or [])} BDF(s) unlocked)."
                        if gpu_unlock.get("unlocked_bdfs")
                        else "gpu_unlock kernel module loaded."
                    )
                    if (gpu_unlock.get("loaded") and not gpu_unlock.get("missing_bdfs"))
                    else (
                        f"gpu_unlock loaded but missing unlock log for BDF(s): {', '.join(gpu_unlock.get('missing_bdfs') or [])}."
                        if gpu_unlock.get("loaded")
                        else "External Zagitta/gpu-unlock DKMS build for BF16/FP16-acc32 Tensor rate on Ampere."
                    )
                ),
                "command": "./frieza apply tensor-unlock",
            }
        )

    if count == 0:
        rb_status = "NOT_APPLICABLE"
        rb_summary = "No RTX 3090 detected on this host."
        rb_cmd = "./frieza doctor"
    elif all_rebar:
        rb_status = "ALREADY_ACTIVE"
        rb_summary = "Full Resizable BAR1 (>= 24 GiB) active across RTX 3090 cards."
        rb_cmd = "./frieza vbios-guide"
    elif any_256:
        rb_status = "MANUAL_BIOS_OR_VBIOS"
        rb_summary = "One or more cards show 256 MiB BAR1; enable Above 4G/ReBAR in BIOS or review OEM VBIOS."
        rb_cmd = "./frieza vbios-guide"
    elif driver.get("rebar_modprobe_configured"):
        rb_status = "PENDING_REBOOT"
        rb_summary = "NVreg_EnableResizableBar=1 written to /etc/modprobe.d/; rebuild initramfs and reboot."
        rb_cmd = "./frieza vbios-guide"
    else:
        rb_status = "ELIGIBLE_REBOOT_REQUIRED"
        rb_summary = "Set NVreg_EnableResizableBar=1 and reboot."
        rb_cmd = "./frieza apply rebar-modprobe"
    items.append(
        {
            "id": "rebar",
            "title": "32 GiB Resizable BAR1",
            "status": rb_status,
            "summary": rb_summary,
            "command": rb_cmd,
        }
    )

    if count >= 2:
        all_p2p = p2p_tot > 0 and p2p_ok == p2p_tot
        small_bar1_gpus = [g["index"] for g in g3090 if g.get("bar1_mib") is not None and g["bar1_mib"] < 24576]
        if all_p2p and small_bar1_gpus:
            p2p_status = "WARNING_SMALL_BAR1_HANG_RISK"
            p2p_summary = (
                f"P2P matrix {p2p_ok}/{p2p_tot} OK, BUT GPU(s) {small_bar1_gpus} have BAR1 < 24 GiB "
                "(risk of BAR1 exhaustion hangs under P2P; enable 32 GiB ReBAR)."
            )
            p2p_cmd = "./frieza vbios-guide"
        elif all_p2p:
            p2p_status = "ALREADY_ACTIVE"
            p2p_summary = f"P2P matrix {p2p_ok}/{p2p_tot} OK across RTX 3090s (BAR1 >= 24 GiB)."
            p2p_cmd = "./frieza apply p2p-driver"
        else:
            p2p_status = "ELIGIBLE_REBOOT_REQUIRED"
            p2p_summary = f"P2P matrix {p2p_ok}/{p2p_tot} OK. External patched open-gpu-kernel-modules enables BAR1-P2P + NVLink4."
            p2p_cmd = "./frieza apply p2p-driver"
        items.append(
            {
                "id": "p2p_driver",
                "title": "BAR1 PCIe P2P + NVLink4 Driver",
                "status": p2p_status,
                "summary": p2p_summary,
                "command": p2p_cmd,
            }
        )

    if not boot.get("uefi") and rb_status != "MANUAL_BIOS_OR_VBIOS":
        items.append(
            {
                "id": "bios_checklist",
                "title": "BIOS / VBIOS Checklist",
                "status": "MANUAL_BIOS_OR_VBIOS",
                "summary": "Check Native UEFI, Above 4G Decoding, Re-Size BAR, ACS Disabled, and OEM ReBAR VBIOS (manual only).",
                "command": "./frieza vbios-guide",
            }
        )

    return items


def run_probe(gddr6x_bin: str = "") -> dict[str, Any]:
    distro = detect_distro("/")
    driver = _detect_driver()
    p0 = _detect_p0_profile(driver_version=driver.get("version", ""))
    cpu = _detect_cpu()
    boot = _detect_boot_info(distro.family, distro.id)
    secure_boot = _detect_secure_boot()
    xids = read_xid_count()

    rows, _ = query_gpus(gddr6x_bin=gddr6x_bin, include_apps=True)
    q_details: dict[str, dict[str, Any]] = {}
    try:
        rq = subprocess.run(["nvidia-smi", "-q"], capture_output=True, text=True, timeout=10, check=False)
        if rq.returncode == 0:
            q_details = parse_nvidia_smi_q_details(rq.stdout)
    except Exception:
        pass

    nvml = None
    try:
        nvml = NVMLClient(tuple(g["index"] for g in rows if not g.get("needs_reset")))
    except Exception:
        nvml = None
    read_pstate = 0 if p0.get("active") else 2
    try:
        for g in rows:
            bdf = g["pci_bus_id"]
            sys_info = _read_sysfs_pci(bdf) if bdf != "n/a" else {}
            qd = q_details.get(bdf, {})
            pci_id = sys_info.get("pci_id") or qd.get("devid_raw", "")
            is_3090 = is_rtx_3090(name=g["name"], pci_id=pci_id)
            g["is_3090"] = is_3090
            g["pci_id"] = pci_id
            g["subsystem_id"] = sys_info.get("subsystem_id") or qd.get("subsys_raw", "")
            g["bar1_mib"] = qd.get("bar1_mib") or sys_info.get("bar1_mib")
            g["vbios"] = qd.get("vbios", "unknown")
            g["pcie_gen"] = f"{qd.get('pcie_gen_cur', '?')}/{qd.get('pcie_gen_max', '?')}"
            w_cur = str(qd.get("pcie_width_cur", "?")).lower().rstrip("x")
            w_max = str(qd.get("pcie_width_max", "?")).lower().rstrip("x")
            g["pcie_width"] = f"x{w_cur}/x{w_max}"
            if nvml is not None and not g.get("needs_reset"):
                go, mo, _ = nvml.read_offsets(g["index"], pstate=read_pstate)
                g["gpc_offset_mhz"] = go
                g["mem_offset_mhz"] = mo
                g["pcie_replay_counter"] = nvml.read_pcie_replay_counter(g["index"])
                g["nvlink_crc_errors"] = nvml.read_nvlink_crc_errors(g["index"])
                g["num_fans"] = nvml.read_num_fans(g["index"])
            else:
                g["gpc_offset_mhz"] = None
                g["mem_offset_mhz"] = None
                g["pcie_replay_counter"] = None
                g["nvlink_crc_errors"] = None
                g["num_fans"] = None
    finally:
        if nvml is not None:
            nvml.close()

    g3090_bdfs = [g["pci_bus_id"] for g in rows if g.get("is_3090")]
    gpu_unlock = _detect_gpu_unlock(g3090_bdfs)
    host_audit = audit_host_env(rows)

    g3090_indices = {g["index"] for g in rows if g.get("is_3090")}
    nvlink_pairs: list[tuple[int, int]] = []
    p2p_ok, p2p_tot = 0, 0
    p2p_r_ok, p2p_w_ok = 0, 0
    try:
        rt = subprocess.run(["nvidia-smi", "topo", "-m"], capture_output=True, text=True, timeout=8, check=False)
        if rt.returncode == 0:
            nvlink_pairs = [
                (a, b) for a, b in parse_topo_nvlink_pairs(rt.stdout)
                if a in g3090_indices and b in g3090_indices
            ]
    except Exception:
        pass
    if len(g3090_indices) >= 2:
        try:
            rr = subprocess.run(["nvidia-smi", "topo", "-p2p", "r"], capture_output=True, text=True, timeout=8, check=False)
            rw = subprocess.run(["nvidia-smi", "topo", "-p2p", "w"], capture_output=True, text=True, timeout=8, check=False)
            if rr.returncode == 0:
                p2p_r_ok, p2p_tot = parse_p2p_matrix(rr.stdout, g3090_indices)
            if rw.returncode == 0:
                p2p_w_ok, w_tot = parse_p2p_matrix(rw.stdout, g3090_indices)
                p2p_tot = max(p2p_tot, w_tot)
            p2p_ok = min(p2p_r_ok, p2p_w_ok) if (rr.returncode == 0 and rw.returncode == 0) else p2p_r_ok
        except Exception:
            pass

    topology = {
        "nvlink_pairs": [[a, b] for a, b in nvlink_pairs],
        "nvlink_pairs_count": len(nvlink_pairs),
        "p2p_ok_3090_pairs": p2p_ok,
        "p2p_read_ok_3090_pairs": p2p_r_ok,
        "p2p_write_ok_3090_pairs": p2p_w_ok,
        "p2p_total_3090_pairs": p2p_tot,
    }

    from frieza.guard import run_guard
    from frieza.nccl_tune import default_nccl_graph_path, inspect_nccl_graph_xml

    nccl_graph = inspect_nccl_graph_xml(default_nccl_graph_path())
    boot_guard = run_guard()
    if boot_guard.get("status") == "DANGER_NEXT_BOOT_REGRESSION":
        for reg in boot_guard.get("regressions") or []:
            host_audit.setdefault("warnings", []).append(f"[BOOT GUARD] {reg}")
    opts = build_eligibility_matrix(
        rows, topology, driver, p0, gpu_unlock, cpu, boot, nccl_graph=nccl_graph, boot_guard=boot_guard
    )
    return {
        "distro": {
            "id": distro.id,
            "name": distro.name,
            "family": distro.family,
            "is_omarchy": distro.is_omarchy,
            "is_immutable": distro.is_immutable,
            "initramfs": distro.initramfs,
            "pkg_manager": distro.pkg_manager,
        },
        "boot": boot,
        "boot_guard": boot_guard,
        "secure_boot": secure_boot,
        "cpu": cpu,
        "driver": driver,
        "p0_profile": p0,
        "gpu_unlock": gpu_unlock,
        "nccl_graph": nccl_graph,
        "host_audit": host_audit,
        "xid_count": xids,
        "gpus": rows,
        "topology": topology,
        "optimizations": opts,
        "is_root": is_root(),
    }
