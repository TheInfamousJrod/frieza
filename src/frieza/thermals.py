"""Rootless GeForce VRAM junction/hotspot telemetry and fault-tolerant nvidia-smi queries.

Primary VRAM temperature source uses read-only user-mode NvAPI thermal channels
exposed by libnvidia-api.so.1 so GeForce GDDR6X junction readings work without
root or BAR0 MMIO. Optional GA102 BAR0 helper fallback is used only when NvAPI
is unavailable and the caller runs as root with a compiled gddr6x_temp binary.
"""
from __future__ import annotations

from collections import Counter
import ctypes as c
import os
from pathlib import Path
import re
import subprocess
from typing import Any

try:
    import pwd
except ImportError:  # Windows
    pwd = None  # type: ignore[assignment]

RTX_3090_PCI_ID = "10de:2204"
RTX_3090_TI_PCI_ID = "10de:2203"

U32, Handle = c.c_uint32, c.c_void_p
CHANNELS = 32
HOTSPOT, MEMORY = 1, 3

NVAPI_INITIALIZE = 0x0150E828
NVAPI_UNLOAD = 0xD22BDD7E
NVAPI_ENUM_PHYSICAL_GPUS = 0xE5AC921F
NVAPI_GPU_GET_BUS_ID = 0x1BE0B8E5
NVAPI_GPU_THERMAL_SENSORS_INFO = 0x0BC8163D
NVAPI_GPU_THERMAL_SENSORS_STATUS = 0x65FE3AAD


class ChannelInfo(c.Structure):
    _fields_ = [
        ("version", U32),
        ("mask", U32),
        ("reserved", c.c_byte * 32),
        ("descriptors", c.c_byte * (84 * CHANNELS)),
        ("primary", c.c_uint8 * 5),
    ]


class Status(c.Structure):
    _fields_ = [
        ("version", U32),
        ("mask", U32),
        ("reserved", c.c_byte * 32),
        ("values", c.c_int32 * CHANNELS),
    ]


def is_root() -> bool:
    """Return True when running as effective UID 0 (always False on Windows)."""
    return hasattr(os, "geteuid") and os.geteuid() == 0


def resolve_user_home() -> Path:
    """Resolve the invoking user's home directory even when executed via sudo."""
    if is_root() and pwd is not None:
        sudo_user = os.environ.get("SUDO_USER", "").strip()
        if sudo_user and sudo_user != "root":
            try:
                return Path(pwd.getpwnam(sudo_user).pw_dir)
            except KeyError:
                pass
    return Path.home()


def chown_to_invoking_user(path: Path) -> None:
    """When running under sudo, return ownership of written files and root-owned user parents to SUDO_UID:SUDO_GID."""
    if not is_root() or not hasattr(os, "chown"):
        return
    uid_s = os.environ.get("SUDO_UID", "").strip()
    gid_s = os.environ.get("SUDO_GID", "").strip()
    if not (uid_s.isdigit() and gid_s.isdigit()):
        return
    uid, gid = int(uid_s), int(gid_s)
    if uid == 0:
        return
    try:
        user_home = resolve_user_home().resolve()
    except OSError:
        user_home = None
    try:
        os.chown(path, uid, gid)
    except OSError:
        return
    cur = path.parent
    for _ in range(5):
        if cur == cur.parent:
            break
        try:
            resolved = cur.resolve()
        except OSError:
            break
        in_home = user_home is not None and resolved != user_home and user_home in resolved.parents
        if not in_home and not (cur.name == "frieza" and cur.parent.name == ".config"):
            break
        try:
            if cur.stat().st_uid == 0:
                os.chown(cur, uid, gid)
        except OSError:
            break
        cur = cur.parent


def normalize_bdf(raw: str) -> str:
    """Normalize nvidia-smi 8-digit domain BDFs (00000000:01:00.0) to sysfs format."""
    parts = raw.strip().lower().split(":")
    if len(parts) == 3 and len(parts[0]) == 8:
        parts[0] = parts[0][-4:]
    return ":".join(parts)


def read_sysfs_pci_id(bdf: str) -> str:
    """Read normalized 'vvvv:dddd' PCI vendor:device ID from sysfs (empty string if unavailable)."""
    if not bdf or bdf == "n/a":
        return ""
    base = Path("/sys/bus/pci/devices") / normalize_bdf(bdf)
    try:
        v = (base / "vendor").read_text(encoding="utf-8", errors="replace").strip().lower().replace("0x", "")
        d = (base / "device").read_text(encoding="utf-8", errors="replace").strip().lower().replace("0x", "")
    except OSError:
        return ""
    return f"{v}:{d}" if (v and d) else ""


def is_rtx_3090(name: str = "", pci_id: str = "", bdf: str = "", *, strict_pci: bool = False) -> bool:
    """Return True strictly for RTX 3090 (10de:2204); excludes RTX 3090 Ti (10de:2203).

    Uses PCI ID (or sysfs lookup via BDF) whenever present; falls back to name
    matching ('3090' in name and 'ti' not in name.lower()) only when PCI ID is
    absent and strict_pci is False.
    """
    pid = (pci_id or "").strip().lower()
    if not pid and bdf and bdf != "n/a":
        pid = read_sysfs_pci_id(bdf)
    if pid:
        return pid == RTX_3090_PCI_ID
    if strict_pci:
        return False
    low = (name or "").lower()
    return ("3090" in low) and ("ti" not in low)


def safe_float(raw: str) -> float | None:
    s = raw.strip()
    if not s or s.startswith("["):
        return None
    try:
        return float(s)
    except ValueError:
        return None


def safe_int(raw: str) -> int | None:
    val = safe_float(raw)
    if val is None:
        return None
    return int(round(val))


def valid_channel(info: ChannelInfo, role: int) -> int | None:
    index = info.primary[role]
    if index < CHANNELS and (info.mask & (1 << index)) and index != info.primary[0]:
        return index
    return None


class MemoryChannels:
    """Read-only user-mode NvAPI thermal sensor reader (no root required)."""

    def __init__(self, lib_name: str = "libnvidia-api.so.1"):
        self._closed = False
        self._unload = None
        self.lib = c.CDLL(lib_name)
        query = self.lib.nvapi_QueryInterface
        query.restype = Handle
        query.argtypes = [U32]

        def resolve(key: int, *args: Any):
            address = query(key)
            if not address:
                raise RuntimeError("NvAPI thermal interface unavailable")
            return c.CFUNCTYPE(c.c_int, *args)(address)

        init = resolve(NVAPI_INITIALIZE)
        self._unload = resolve(NVAPI_UNLOAD)
        enumerate_gpus = resolve(NVAPI_ENUM_PHYSICAL_GPUS, c.POINTER(Handle), c.POINTER(U32))
        get_bus = resolve(NVAPI_GPU_GET_BUS_ID, Handle, c.POINTER(U32))
        get_info = resolve(NVAPI_GPU_THERMAL_SENSORS_INFO, Handle, c.POINTER(ChannelInfo))
        self.status = resolve(NVAPI_GPU_THERMAL_SENSORS_STATUS, Handle, c.POINTER(Status))

        if init():
            raise RuntimeError("NvAPI initialization failed")
        handles, count = (Handle * 64)(), U32()
        if enumerate_gpus(handles, c.byref(count)):
            self.close()
            raise RuntimeError("NvAPI enumeration failed")

        self.channels: dict[int, tuple[Any, int, int | None, int | None]] = {}
        seen: set[int] = set()
        for handle in handles[: count.value]:
            number = U32()
            if get_bus(handle, c.byref(number)):
                continue
            bus = number.value
            if bus in seen:
                # NvAPI exposes only an 8-bit bus number; drop ambiguous collisions.
                self.channels.pop(bus, None)
                continue
            seen.add(bus)
            info = ChannelInfo(version=(2 << 16) | c.sizeof(ChannelInfo))
            info.primary[:] = [255] * 5
            if get_info(handle, c.byref(info)):
                continue
            memory = valid_channel(info, MEMORY)
            hotspot = valid_channel(info, HOTSPOT)
            if memory is not None or hotspot is not None:
                self.channels[bus] = (handle, info.mask, memory, hotspot)

    def close(self) -> None:
        if not self._closed:
            self._closed = True
            if self._unload is not None:
                try:
                    self._unload()
                except Exception:
                    pass

    def __enter__(self) -> "MemoryChannels":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def fill(self, cards: list[dict[str, Any]]) -> None:
        if self._closed:
            return

        def bus_of(card: dict[str, Any]) -> int | None:
            raw = card.get("pci_bus_id") or card.get("bus") or ""
            try:
                return int(str(raw).split(":")[-2], 16)
            except (AttributeError, ValueError, IndexError):
                return None

        counts = Counter(map(bus_of, cards))
        for card in cards:
            bus = bus_of(card)
            if bus is None or counts[bus] != 1 or bus not in self.channels:
                continue
            handle, mask, memory, hotspot = self.channels[bus]
            data = Status(version=(2 << 16) | c.sizeof(Status), mask=mask)
            if self.status(handle, c.byref(data)):
                continue
            for key, index in (("junc_c", memory), ("hotspot_c", hotspot)):
                if index is None or card.get(key) is not None or not (data.mask & (1 << index)):
                    continue
                degrees = data.values[index] / 256.0
                if 0.0 < degrees < 255.0:
                    card[key] = round(degrees, 1)
                    if key == "junc_c":
                        card["junc_source"] = "NvAPI"


def read_bar0_gddr6x(gddr6x_bin: str, bdf_to_idx: dict[str, int]) -> dict[int, float]:
    """Optional root-only GA102 BAR0 GDDR6X junction fallback."""
    if not is_root() or not gddr6x_bin or not os.path.isfile(gddr6x_bin) or not bdf_to_idx:
        return {}
    try:
        p = subprocess.run(
            [gddr6x_bin] + list(bdf_to_idx.keys()),
            capture_output=True,
            text=True,
            timeout=3,
            check=False,
        )
    except Exception:
        return {}
    out: dict[int, float] = {}
    for line in p.stdout.splitlines():
        m = re.match(r"GPU \d+ \(([^)]+)\): GDDR6X_junction=([0-9.]+) C", line)
        if m:
            bdf = normalize_bdf(m.group(1))
            if bdf in bdf_to_idx:
                out[bdf_to_idx[bdf]] = float(m.group(2))
    return out


def read_compute_apps_by_uuid() -> dict[str, list[dict[str, str]]]:
    try:
        r = subprocess.run(
            [
                "nvidia-smi",
                "--query-compute-apps=gpu_uuid,pid,process_name,used_gpu_memory",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
    except Exception:
        return {}
    apps: dict[str, list[dict[str, str]]] = {}
    if r.returncode != 0:
        return apps
    for ln in r.stdout.strip().splitlines():
        if not ln.strip():
            continue
        p = [x.strip() for x in ln.split(",")]
        if len(p) >= 4:
            apps.setdefault(p[0], []).append({"pid": p[1], "name": p[2], "used_mib": p[3]})
    return apps


def read_xid_count() -> int | None:
    """Count NVIDIA Xid / SXid / bus-drop messages in the current boot kernel log."""
    def _count(stdout: str) -> int:
        return sum(
            1
            for ln in stdout.splitlines()
            if ("NVRM: Xid" in ln or "SXid" in ln or "fallen off the bus" in ln)
        )

    for cmd in (["journalctl", "-k", "-b", "--no-pager"], ["dmesg"]):
        try:
            r = subprocess.run(cmd, capture_output=True, text=True, timeout=10, check=False)
            if r.returncode == 0 and r.stdout.strip():
                return _count(r.stdout)
        except Exception:
            continue
    return None


def parse_nvidia_smi_rows(
    stdout: str,
    gpu_filter: set[int] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    rows: list[dict[str, Any]] = []
    bdf_to_idx: dict[str, int] = {}
    for ln in stdout.strip().splitlines():
        if not ln.strip():
            continue
        p = [x.strip() for x in ln.split(",")]
        if len(p) < 13:
            continue
        idx = safe_int(p[0])
        if idx is None or (gpu_filter is not None and idx not in gpu_filter):
            continue
        needs_reset = "requires reset" in ln.lower()
        raw_bdf = p[2]
        bdf = normalize_bdf(raw_bdf) if not raw_bdf.startswith("[") else ""
        if bdf and not needs_reset:
            bdf_to_idx[bdf] = idx
        pstate = p[12] if len(p) >= 13 and not p[12].startswith("[") else None
        rows.append(
            {
                "index": idx,
                "uuid": p[1] if not p[1].startswith("[") else "",
                "pci_bus_id": bdf or "n/a",
                "name": p[3],
                "needs_reset": needs_reset,
                "core_c": safe_int(p[4]),
                "fan_pct": safe_int(p[5]),
                "power_w": safe_float(p[6]),
                "power_limit_w": safe_int(p[7]),
                "gr_mhz": safe_int(p[8]),
                "mem_mhz": safe_int(p[9]),
                "util_pct": safe_int(p[10]),
                "pwr_cap_active": p[11] == "Active",
                "pstate": pstate,
                "hw_therm_thr": p[13] == "Active" if len(p) >= 14 else False,
                "sw_therm_thr": p[14] == "Active" if len(p) >= 15 else False,
                "hw_pwr_brake": p[15] == "Active" if len(p) >= 16 else False,
                "persistence_mode": p[16] if len(p) >= 17 and not p[16].startswith("[") else None,
                "vram_used_mib": safe_int(p[17]) if len(p) >= 18 else None,
                "clocks_event_active": p[18] if len(p) >= 19 and not p[18].startswith("[") else None,
                "junc_c": None,
                "junc_source": None,
                "hotspot_c": None,
            }
        )
    rows.sort(key=lambda r: r["index"])
    return rows, bdf_to_idx


def query_gpus(
    gpu_filter: set[int] | None = None,
    gddr6x_bin: str = "",
    channels: MemoryChannels | None = None,
    include_apps: bool = False,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    cmd = [
        "nvidia-smi",
        "--query-gpu=index,uuid,pci.bus_id,name,temperature.gpu,fan.speed,power.draw,"
        "power.limit,clocks.gr,clocks.mem,utilization.gpu,clocks_event_reasons.sw_power_cap,"
        "pstate,clocks_event_reasons.hw_thermal_slowdown,clocks_event_reasons.sw_thermal_slowdown,"
        "clocks_event_reasons.hw_power_brake_slowdown,persistence_mode,"
        "memory.used,clocks_event_reasons.active",
        "--format=csv,noheader,nounits",
    ]
    if gpu_filter:
        cmd[1:1] = ["-i", ",".join(str(g) for g in sorted(gpu_filter))]
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=5, check=False)
        if p.returncode != 0 and "not a valid field" in ((p.stdout or "") + (p.stderr or "")).lower():
            compat_cmd = [arg.replace("clocks_event_reasons.", "clocks_throttle_reasons.") for arg in cmd]
            p = subprocess.run(compat_cmd, capture_output=True, text=True, timeout=5, check=False)
    except Exception:
        return [], {}
    if p.returncode != 0:
        return [], {}

    rows, bdf_to_idx = parse_nvidia_smi_rows(p.stdout, gpu_filter=gpu_filter)
    for r in rows:
        if not r.get("pci_id") and r.get("pci_bus_id") and r["pci_bus_id"] != "n/a":
            pid = read_sysfs_pci_id(r["pci_bus_id"])
            if pid:
                r["pci_id"] = pid

    owned = False
    if channels is None:
        try:
            channels = MemoryChannels()
            owned = True
        except Exception:
            channels = None
    if channels is not None:
        try:
            channels.fill(rows)
        except Exception:
            pass
        finally:
            if owned:
                channels.close()

    # GA102 BAR0 GDDR6X fallback intentionally supports both RTX 3090 and RTX 3090 Ti.
    if any(r["junc_c"] is None and not r["needs_reset"] and "3090" in r["name"] for r in rows) and gddr6x_bin:
        missing = {
            r["pci_bus_id"]: r["index"]
            for r in rows
            if r["junc_c"] is None and not r["needs_reset"] and "3090" in r["name"] and r["pci_bus_id"] != "n/a"
        }
        bar0 = read_bar0_gddr6x(gddr6x_bin, missing)
        for r in rows:
            if r["junc_c"] is None and r["index"] in bar0:
                r["junc_c"] = bar0[r["index"]]
                r["junc_source"] = "BAR0"

    if include_apps:
        apps = read_compute_apps_by_uuid()
        for r in rows:
            r["compute_apps"] = apps.get(r["uuid"], [])

    return rows, bdf_to_idx
