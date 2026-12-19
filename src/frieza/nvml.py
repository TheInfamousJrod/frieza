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
            "nvmlDeviceGetGpcClkVfOffset",
            "nvmlDeviceSetGpcClkVfOffset",
            "nvmlDeviceGetMemClkVfOffset",
            "nvmlDeviceSetMemClkVfOffset",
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

    def set_power_limit_w(self, gpu_idx: int, watts: int) -> None:
        h = self.ensure_handle(gpu_idx)
        if not h:
            raise RuntimeError(f"GPU {gpu_idx}: unavailable NVML handle (may require reset)")
        rc = self.lib.nvmlDeviceSetPowerManagementLimit(h, c.c_uint32(watts * 1000))
        if rc != NVML_SUCCESS:
            raise RuntimeError(f"GPU {gpu_idx}: nvmlDeviceSetPowerManagementLimit({watts}W) failed rc={rc}")

    def set_locked_gpu_clocks(self, gpu_idx: int, min_mhz: int, max_mhz: int) -> None:
        h = self.ensure_handle(gpu_idx)
        if not h:
            raise RuntimeError(f"GPU {gpu_idx}: unavailable NVML handle")
        rc = self.lib.nvmlDeviceSetGpuLockedClocks(h, c.c_uint32(min_mhz), c.c_uint32(max_mhz))
        if rc != NVML_SUCCESS:
            raise RuntimeError(f"GPU {gpu_idx}: nvmlDeviceSetGpuLockedClocks({min_mhz},{max_mhz}) failed rc={rc}")

    def reset_locked_gpu_clocks(self, gpu_idx: int) -> None:
        h = self.ensure_handle(gpu_idx)
        if not h:
            raise RuntimeError(f"GPU {gpu_idx}: unavailable NVML handle")
        rc = self.lib.nvmlDeviceResetGpuLockedClocks(h)
        if rc != NVML_SUCCESS:
            raise RuntimeError(f"GPU {gpu_idx}: nvmlDeviceResetGpuLockedClocks failed rc={rc}")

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
                if also_pstate2 and pstate != NVML_PSTATE_2:
                    g2 = make_clock_offset(NVML_CLOCK_GRAPHICS, pstate=NVML_PSTATE_2, offset_mhz=gpc_mhz)
                    m2 = make_clock_offset(NVML_CLOCK_MEM, pstate=NVML_PSTATE_2, offset_mhz=mem_mhz)
                    rc_g2 = self.lib.nvmlDeviceSetClockOffsets(h, c.byref(g2))
                    rc_m2 = self.lib.nvmlDeviceSetClockOffsets(h, c.byref(m2))
                    if rc_g2 not in (NVML_SUCCESS, NVML_ERROR_NOT_SUPPORTED) or rc_m2 not in (
                        NVML_SUCCESS,
                        NVML_ERROR_NOT_SUPPORTED,
                    ):
                        raise RuntimeError(
                            f"GPU {gpu_idx}: nvmlDeviceSetClockOffsets(P2) failed (gpc_rc={rc_g2}, mem_rc={rc_m2})"
                        )
                return "modern"
            # Fall back to legacy ONLY when the modern API itself is unsupported.
            if not (rc_g == NVML_ERROR_NOT_SUPPORTED and rc_m == NVML_ERROR_NOT_SUPPORTED):
                raise RuntimeError(
                    f"GPU {gpu_idx}: nvmlDeviceSetClockOffsets failed (gpc_rc={rc_g}, mem_rc={rc_m})"
                )

        if self._has_legacy_set_gpc and self._has_legacy_set_mem:
            rc1 = self.lib.nvmlDeviceSetGpcClkVfOffset(h, c.c_int(gpc_mhz))
            if rc1 != NVML_SUCCESS:
                raise RuntimeError(f"GPU {gpu_idx}: nvmlDeviceSetGpcClkVfOffset({gpc_mhz}) failed rc={rc1}")
            rc2 = self.lib.nvmlDeviceSetMemClkVfOffset(h, c.c_int(mem_mhz))
            if rc2 != NVML_SUCCESS:
                raise RuntimeError(f"GPU {gpu_idx}: nvmlDeviceSetMemClkVfOffset({mem_mhz}) failed rc={rc2}")
            return "legacy"

        raise RuntimeError(f"GPU {gpu_idx}: no supported NVML clock offset API found in driver")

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
