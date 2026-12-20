"""Pure-ctypes NVML wrapper with CUDA 13.0+ clock-offset API support and legacy fallback."""
from __future__ import annotations

import ctypes as c
from typing import Any

NVML_SUCCESS = 0
NVML_ERROR_NOT_SUPPORTED = 3

NVML_CLOCK_GRAPHICS = 0
NVML_CLOCK_MEM = 2
NVML_PSTATE_0 = 0
NVML_PSTATE_2 = 2
NVML_P2P_CAPS_INDEX_NVLINK = 2
NVML_P2P_STATUS_OK = 0
NVML_NVLINK_MAX_LINKS = 6
NVML_NVLINK_ERROR_COUNT_TYPES = (0, 1, 2, 3)  # replay, recovery, crc_flit, crc_data


class NVMLClockOffset(c.Structure):
    """Matches nvmlClockOffset_t (version 1) in nvml.h."""

    _fields_ = [
        ("version", c.c_uint32),
        ("type", c.c_int),
        ("pstate", c.c_int),
        ("clockOffsetMHz", c.c_int),
        ("minClockOffsetMHz", c.c_int),
        ("maxClockOffsetMHz", c.c_int),
    ]


NVML_CLOCK_OFFSET_V1 = (1 << 24) | c.sizeof(NVMLClockOffset)


def make_clock_offset(clock_type: int, pstate: int = NVML_PSTATE_0, offset_mhz: int = 0) -> NVMLClockOffset:
    obj = NVMLClockOffset()
    obj.version = NVML_CLOCK_OFFSET_V1
    obj.type = clock_type
    obj.pstate = pstate
    obj.clockOffsetMHz = offset_mhz
    return obj


class NVMLPciInfoV3(c.Structure):
    _fields_ = [
        ("busIdLegacy", c.c_char * 16),
        ("domain", c.c_uint32),
        ("bus", c.c_uint32),
        ("device", c.c_uint32),
        ("pciDeviceId", c.c_uint32),
        ("pciSubSystemId", c.c_uint32),
        ("busId", c.c_char * 32),
    ]


class NVMLClient:
    """Thin NVML client supporting both modern nvmlDevice*ClockOffsets and legacy VF APIs."""

    def __init__(self, gpu_ids: tuple[int, ...] = (), lib_name: str = "libnvidia-ml.so.1"):
        self.lib = c.CDLL(lib_name)
        for fn_name in (
            "nvmlInit_v2",
            "nvmlShutdown",
            "nvmlDeviceGetHandleByIndex_v2",
            "nvmlDeviceGetPowerManagementLimit",
            "nvmlDeviceGetPowerManagementLimitConstraints",
            "nvmlDeviceSetPowerManagementLimit",
            "nvmlDeviceSetGpuLockedClocks",
            "nvmlDeviceResetGpuLockedClocks",
            "nvmlDeviceGetPerformanceState",
            "nvmlDeviceGetPciInfo_v3",
            "nvmlDeviceGetClockOffsets",
            "nvmlDeviceSetClockOffsets",
            "nvmlDeviceGetPowerManagementDefaultLimit",
            "nvmlDeviceGetGpcClkVfOffset",
            "nvmlDeviceSetGpcClkVfOffset",
            "nvmlDeviceGetMemClkVfOffset",
            "nvmlDeviceSetMemClkVfOffset",
            "nvmlDeviceGetPcieReplayCounter",
            "nvmlDeviceGetNvLinkErrorCounter",
            "nvmlDeviceGetP2PStatus",
            "nvmlDeviceGetNumFans",
            "nvmlDeviceGetMinMaxFanSpeed",
            "nvmlDeviceSetFanSpeed_v2",
            "nvmlDeviceSetDefaultFanSpeed_v2",
        ):
            fn = getattr(self.lib, fn_name, None)
            if fn is not None:
                fn.restype = c.c_int
        rc = self.lib.nvmlInit_v2()
        if rc != NVML_SUCCESS:
            raise RuntimeError(f"nvmlInit_v2 failed rc={rc}")
        self._has_modern_get = hasattr(self.lib, "nvmlDeviceGetClockOffsets")
        self._has_modern_set = hasattr(self.lib, "nvmlDeviceSetClockOffsets")
        self._has_legacy_get_gpc = hasattr(self.lib, "nvmlDeviceGetGpcClkVfOffset")
        self._has_legacy_set_gpc = hasattr(self.lib, "nvmlDeviceSetGpcClkVfOffset")
        self._has_legacy_get_mem = hasattr(self.lib, "nvmlDeviceGetMemClkVfOffset")
        self._has_legacy_set_mem = hasattr(self.lib, "nvmlDeviceSetMemClkVfOffset")
        self._closed = False
        self.handles: dict[int, c.c_void_p | None] = {}
        for g in gpu_ids:
            self.ensure_handle(g)

    def ensure_handle(self, gpu_idx: int) -> c.c_void_p | None:
        if gpu_idx not in self.handles:
            h = c.c_void_p()
            rc = self.lib.nvmlDeviceGetHandleByIndex_v2(gpu_idx, c.byref(h))
            self.handles[gpu_idx] = h if rc == NVML_SUCCESS else None
        return self.handles[gpu_idx]

    def read_power_limit_w(self, gpu_idx: int) -> int | None:
        h = self.ensure_handle(gpu_idx)
        if not h:
            return None
        pl = c.c_uint32()
        rc = self.lib.nvmlDeviceGetPowerManagementLimit(h, c.byref(pl))
        return int(round(pl.value / 1000.0)) if rc == NVML_SUCCESS else None

    def read_power_constraints_w(self, gpu_idx: int) -> tuple[int | None, int | None]:
        h = self.ensure_handle(gpu_idx)
        if not h or not hasattr(self.lib, "nvmlDeviceGetPowerManagementLimitConstraints"):
            return None, None
        lo, hi = c.c_uint32(), c.c_uint32()
        rc = self.lib.nvmlDeviceGetPowerManagementLimitConstraints(h, c.byref(lo), c.byref(hi))
        if rc != NVML_SUCCESS:
            return None, None
        return int(round(lo.value / 1000.0)), int(round(hi.value / 1000.0))

    def read_default_power_limit_w(self, gpu_idx: int) -> int | None:
        h = self.ensure_handle(gpu_idx)
        if not h or not hasattr(self.lib, "nvmlDeviceGetPowerManagementDefaultLimit"):
            return None
        pl = c.c_uint32()
        rc = self.lib.nvmlDeviceGetPowerManagementDefaultLimit(h, c.byref(pl))
        return int(round(pl.value / 1000.0)) if rc == NVML_SUCCESS else None

    def _rc_msg(self, rc: int) -> str:
        if rc == 4:
            return "rc=4 (permission denied; requires sudo)"
        return f"rc={rc}"

    def set_power_limit_w(self, gpu_idx: int, watts: int) -> None:
        h = self.ensure_handle(gpu_idx)
        if not h:
            raise RuntimeError(f"GPU {gpu_idx}: unavailable NVML handle (may require reset)")
        rc = self.lib.nvmlDeviceSetPowerManagementLimit(h, c.c_uint32(watts * 1000))
        if rc != NVML_SUCCESS:
            raise RuntimeError(f"GPU {gpu_idx}: nvmlDeviceSetPowerManagementLimit({watts}W) failed {self._rc_msg(rc)}")

    def set_locked_gpu_clocks(self, gpu_idx: int, min_mhz: int, max_mhz: int) -> None:
        h = self.ensure_handle(gpu_idx)
        if not h:
            raise RuntimeError(f"GPU {gpu_idx}: unavailable NVML handle")
        rc = self.lib.nvmlDeviceSetGpuLockedClocks(h, c.c_uint32(min_mhz), c.c_uint32(max_mhz))
        if rc != NVML_SUCCESS:
            raise RuntimeError(f"GPU {gpu_idx}: nvmlDeviceSetGpuLockedClocks({min_mhz},{max_mhz}) failed {self._rc_msg(rc)}")

    def reset_locked_gpu_clocks(self, gpu_idx: int) -> None:
        h = self.ensure_handle(gpu_idx)
        if not h:
            raise RuntimeError(f"GPU {gpu_idx}: unavailable NVML handle")
        rc = self.lib.nvmlDeviceResetGpuLockedClocks(h)
        if rc != NVML_SUCCESS:
            raise RuntimeError(f"GPU {gpu_idx}: nvmlDeviceResetGpuLockedClocks failed {self._rc_msg(rc)}")

    def read_pstate(self, gpu_idx: int) -> int | None:
        h = self.ensure_handle(gpu_idx)
        if not h or not hasattr(self.lib, "nvmlDeviceGetPerformanceState"):
            return None
        ps = c.c_int()
        rc = self.lib.nvmlDeviceGetPerformanceState(h, c.byref(ps))
        return ps.value if rc == NVML_SUCCESS else None

    def read_pci_info(self, gpu_idx: int) -> dict[str, Any] | None:
        h = self.ensure_handle(gpu_idx)
        if not h or not hasattr(self.lib, "nvmlDeviceGetPciInfo_v3"):
            return None
        info = NVMLPciInfoV3()
        rc = self.lib.nvmlDeviceGetPciInfo_v3(h, c.byref(info))
        if rc != NVML_SUCCESS:
            return None
        return {
            "bus_id": info.busId.decode("utf-8", errors="replace"),
            "pci_device_id": info.pciDeviceId,
            "pci_subsystem_id": info.pciSubSystemId,
        }

    def read_offsets(self, gpu_idx: int, pstate: int = NVML_PSTATE_0) -> tuple[int | None, int | None, int | None]:
        """Return (gpc_offset_mhz, mem_offset_mhz, power_limit_w)."""
        h = self.ensure_handle(gpu_idx)
        if not h:
            return None, None, None
        gpc_val: int | None = None
        mem_val: int | None = None

        if self._has_modern_get:
            g = make_clock_offset(NVML_CLOCK_GRAPHICS, pstate=pstate)
            m = make_clock_offset(NVML_CLOCK_MEM, pstate=pstate)
            rc_g = self.lib.nvmlDeviceGetClockOffsets(h, c.byref(g))
            rc_m = self.lib.nvmlDeviceGetClockOffsets(h, c.byref(m))
            if rc_g == NVML_SUCCESS:
                gpc_val = g.clockOffsetMHz
            if rc_m == NVML_SUCCESS:
                mem_val = m.clockOffsetMHz

        if gpc_val is None and self._has_legacy_get_gpc:
            gi = c.c_int()
            if self.lib.nvmlDeviceGetGpcClkVfOffset(h, c.byref(gi)) == NVML_SUCCESS:
                gpc_val = gi.value
        if mem_val is None and self._has_legacy_get_mem:
            mi = c.c_int()
            if self.lib.nvmlDeviceGetMemClkVfOffset(h, c.byref(mi)) == NVML_SUCCESS:
                mem_val = mi.value

        return gpc_val, mem_val, self.read_power_limit_w(gpu_idx)

    def set_offsets(
        self,
        gpu_idx: int,
        gpc_mhz: int,
        mem_mhz: int,
        pstate: int = NVML_PSTATE_0,
        also_pstate2: bool = False,
    ) -> str:
        """Apply GPC and MEM offsets using CUDA 13.0+ nvmlDeviceSetClockOffsets when supported.

        Returns 'modern' or 'legacy' depending on which NVML API path succeeded.
        """
        h = self.ensure_handle(gpu_idx)
        if not h:
            raise RuntimeError(f"GPU {gpu_idx}: unavailable NVML handle (may require reset)")

        if self._has_modern_set:
            g = make_clock_offset(NVML_CLOCK_GRAPHICS, pstate=pstate, offset_mhz=gpc_mhz)
            m = make_clock_offset(NVML_CLOCK_MEM, pstate=pstate, offset_mhz=mem_mhz)
            rc_g = self.lib.nvmlDeviceSetClockOffsets(h, c.byref(g))
            rc_m = self.lib.nvmlDeviceSetClockOffsets(h, c.byref(m))
            if rc_g == NVML_SUCCESS and rc_m == NVML_SUCCESS:
                if also_pstate2:
                    # On stock reset, clear the opposite P-state too (P2 when targeting P0, P0 when targeting P2).
                    alt_ps = NVML_PSTATE_2 if pstate != NVML_PSTATE_2 else NVML_PSTATE_0
                    g2 = make_clock_offset(NVML_CLOCK_GRAPHICS, pstate=alt_ps, offset_mhz=gpc_mhz)
                    m2 = make_clock_offset(NVML_CLOCK_MEM, pstate=alt_ps, offset_mhz=mem_mhz)
                    rc_g2 = self.lib.nvmlDeviceSetClockOffsets(h, c.byref(g2))
                    rc_m2 = self.lib.nvmlDeviceSetClockOffsets(h, c.byref(m2))
                    if rc_g2 not in (NVML_SUCCESS, NVML_ERROR_NOT_SUPPORTED) or rc_m2 not in (
                        NVML_SUCCESS,
                        NVML_ERROR_NOT_SUPPORTED,
                    ):
                        raise RuntimeError(
                            f"GPU {gpu_idx}: nvmlDeviceSetClockOffsets(P{alt_ps}) failed "
                            f"(gpc={self._rc_msg(rc_g2)}, mem={self._rc_msg(rc_m2)})"
                        )
                return "modern"
            # Handle partial or full NVML_ERROR_NOT_SUPPORTED by falling back cleanly to legacy API.
            g_ok_or_unsup = rc_g in (NVML_SUCCESS, NVML_ERROR_NOT_SUPPORTED)
            m_ok_or_unsup = rc_m in (NVML_SUCCESS, NVML_ERROR_NOT_SUPPORTED)
            if not (g_ok_or_unsup and m_ok_or_unsup):
                raise RuntimeError(
                    f"GPU {gpu_idx}: nvmlDeviceSetClockOffsets failed "
                    f"(gpc={self._rc_msg(rc_g)}, mem={self._rc_msg(rc_m)})"
                )
            if rc_g == NVML_ERROR_NOT_SUPPORTED and rc_m == NVML_SUCCESS and self._has_legacy_set_gpc:
                rc1 = self.lib.nvmlDeviceSetGpcClkVfOffset(h, c.c_int(gpc_mhz))
                if rc1 != NVML_SUCCESS:
                    raise RuntimeError(f"GPU {gpu_idx}: nvmlDeviceSetGpcClkVfOffset({gpc_mhz}) failed {self._rc_msg(rc1)}")
                return "mixed"
            if rc_m == NVML_ERROR_NOT_SUPPORTED and rc_g == NVML_SUCCESS and self._has_legacy_set_mem:
                rc2 = self.lib.nvmlDeviceSetMemClkVfOffset(h, c.c_int(mem_mhz))
                if rc2 != NVML_SUCCESS:
                    raise RuntimeError(f"GPU {gpu_idx}: nvmlDeviceSetMemClkVfOffset({mem_mhz}) failed {self._rc_msg(rc2)}")
                return "mixed"
            if not (rc_g == NVML_ERROR_NOT_SUPPORTED and rc_m == NVML_ERROR_NOT_SUPPORTED):
                raise RuntimeError(
                    f"GPU {gpu_idx}: nvmlDeviceSetClockOffsets partially unsupported "
                    f"(gpc={self._rc_msg(rc_g)}, mem={self._rc_msg(rc_m)})"
                )

        if self._has_legacy_set_gpc and self._has_legacy_set_mem:
            rc1 = self.lib.nvmlDeviceSetGpcClkVfOffset(h, c.c_int(gpc_mhz))
            if rc1 != NVML_SUCCESS:
                raise RuntimeError(f"GPU {gpu_idx}: nvmlDeviceSetGpcClkVfOffset({gpc_mhz}) failed {self._rc_msg(rc1)}")
            rc2 = self.lib.nvmlDeviceSetMemClkVfOffset(h, c.c_int(mem_mhz))
            if rc2 != NVML_SUCCESS:
                raise RuntimeError(f"GPU {gpu_idx}: nvmlDeviceSetMemClkVfOffset({mem_mhz}) failed {self._rc_msg(rc2)}")
            return "legacy"

        raise RuntimeError(f"GPU {gpu_idx}: no supported NVML clock offset API found in driver")

    def read_pcie_replay_counter(self, gpu_idx: int) -> int | None:
        h = self.ensure_handle(gpu_idx)
        if not h or not hasattr(self.lib, "nvmlDeviceGetPcieReplayCounter"):
            return None
        val = c.c_uint(0)
        rc = self.lib.nvmlDeviceGetPcieReplayCounter(h, c.byref(val))
        return int(val.value) if rc == NVML_SUCCESS else None

    def read_nvlink_crc_errors(self, gpu_idx: int, max_links: int = NVML_NVLINK_MAX_LINKS) -> int | None:
        h = self.ensure_handle(gpu_idx)
        if not h or not hasattr(self.lib, "nvmlDeviceGetNvLinkErrorCounter"):
            return None
        total = 0
        saw_any = False
        for link in range(max_links):
            for ctype in NVML_NVLINK_ERROR_COUNT_TYPES:
                val = c.c_ulonglong(0)
                rc = self.lib.nvmlDeviceGetNvLinkErrorCounter(h, c.c_uint(link), c.c_int(ctype), c.byref(val))
                if rc == NVML_SUCCESS:
                    saw_any = True
                    total += int(val.value)
        return total if saw_any else None

    def is_nvlink_pair(self, gpu_a: int, gpu_b: int) -> bool | None:
        ha = self.ensure_handle(gpu_a)
        hb = self.ensure_handle(gpu_b)
        if not ha or not hb or not hasattr(self.lib, "nvmlDeviceGetP2PStatus"):
            return None
        st = c.c_int(-1)
        rc = self.lib.nvmlDeviceGetP2PStatus(ha, hb, c.c_int(NVML_P2P_CAPS_INDEX_NVLINK), c.byref(st))
        if rc != NVML_SUCCESS:
            return None
        return st.value == NVML_P2P_STATUS_OK

    def read_num_fans(self, gpu_idx: int) -> int | None:
        h = self.ensure_handle(gpu_idx)
        if not h or not hasattr(self.lib, "nvmlDeviceGetNumFans"):
            return None
        num = c.c_uint(0)
        rc = self.lib.nvmlDeviceGetNumFans(h, c.byref(num))
        return int(num.value) if rc == NVML_SUCCESS else None

    def read_min_max_fan_speed(self, gpu_idx: int) -> tuple[int | None, int | None]:
        h = self.ensure_handle(gpu_idx)
        if not h or not hasattr(self.lib, "nvmlDeviceGetMinMaxFanSpeed"):
            return None, None
        lo, hi = c.c_uint(0), c.c_uint(0)
        rc = self.lib.nvmlDeviceGetMinMaxFanSpeed(h, c.byref(lo), c.byref(hi))
        if rc != NVML_SUCCESS:
            return None, None
        return int(lo.value), int(hi.value)

    def set_fan_speed_pct(self, gpu_idx: int, speed_pct: int, fan_idx: int | None = None) -> int:
        h = self.ensure_handle(gpu_idx)
        if not h or not hasattr(self.lib, "nvmlDeviceSetFanSpeed_v2"):
            raise RuntimeError(f"GPU {gpu_idx}: nvmlDeviceSetFanSpeed_v2 unavailable")
        pct = max(0, min(100, int(speed_pct)))
        lo, hi = self.read_min_max_fan_speed(gpu_idx)
        if lo is not None:
            pct = max(lo, pct)
        if hi is not None:
            pct = min(hi, pct)
        if fan_idx is not None:
            indices = [int(fan_idx)]
        else:
            nf = self.read_num_fans(gpu_idx)
            if nf is None or nf <= 0:
                return 0
            indices = list(range(nf))
        applied = 0
        for fi in indices:
            rc = self.lib.nvmlDeviceSetFanSpeed_v2(h, c.c_uint(fi), c.c_uint(pct))
            if rc != NVML_SUCCESS:
                raise RuntimeError(f"GPU {gpu_idx} fan {fi}: nvmlDeviceSetFanSpeed_v2({pct}%) failed {self._rc_msg(rc)}")
            applied += 1
        return applied

    def reset_fan_speed_default(self, gpu_idx: int, fan_idx: int | None = None) -> int:
        h = self.ensure_handle(gpu_idx)
        if not h or not hasattr(self.lib, "nvmlDeviceSetDefaultFanSpeed_v2"):
            return 0
        if fan_idx is not None:
            indices = [int(fan_idx)]
        else:
            nf = self.read_num_fans(gpu_idx)
            if nf is None or nf <= 0:
                return 0
            indices = list(range(nf))
        restored = 0
        for fi in indices:
            rc = self.lib.nvmlDeviceSetDefaultFanSpeed_v2(h, c.c_uint(fi))
            if rc == NVML_SUCCESS:
                restored += 1
        return restored

    def close(self) -> None:
        if not self._closed:
            self._closed = True
            try:
                self.lib.nvmlShutdown()
            except Exception:
                pass

    def __enter__(self) -> "NVMLClient":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()
