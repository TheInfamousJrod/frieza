"""Unit tests for SM86 profiles, safety guards, NVML structs, and nvidia-smi parsing."""
from __future__ import annotations

import ctypes as c
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from frieza.nvml import NVML_CLOCK_GRAPHICS, NVML_CLOCK_OFFSET_V1, NVMLClockOffset, make_clock_offset
from frieza.profiles import (
    GroupSpec,
    build_apply_steps,
    build_profiles,
    check_preapply_safety,
    validate_spec,
)
from frieza.thermals import parse_nvidia_smi_rows


class TestProfilesAndSafety(unittest.TestCase):
    def test_nvml_clock_offset_struct_version(self):
        obj = make_clock_offset(NVML_CLOCK_GRAPHICS, pstate=0, offset_mhz=120)
        self.assertEqual(obj.version, (1 << 24) | c.sizeof(NVMLClockOffset))
        self.assertEqual(obj.version, NVML_CLOCK_OFFSET_V1)
        self.assertEqual(obj.clockOffsetMHz, 120)

    def test_p0_minus_500_mhz_guard(self):
        profs_p0 = build_profiles(p0_active=True)
        profs_p2 = build_profiles(p0_active=False)
        self.assertEqual(profs_p0["balanced"].main.mem_mhz, 1700)
        self.assertEqual(profs_p2["balanced"].main.mem_mhz, 2200)
        with self.assertRaises(ValueError):
            validate_spec("main", GroupSpec(310, 120, 1950, 2200), False, p0_active=True)
        warns = validate_spec("main", GroupSpec(310, 120, 1950, 2000), False, p0_active=True, force_mem=True)
        self.assertTrue(warns)

    def test_260w_power_floor(self):
        with self.assertRaises(ValueError):
            validate_spec("main", GroupSpec(210, 120, 1950, 1700), False, p0_active=True)
        warns = validate_spec("main", GroupSpec(210, 120, 1950, 1700), False, p0_active=True, allow_low_power=True)
        self.assertTrue(warns)

    def test_cap_before_offset_ordering(self):
        steps = build_apply_steps((0,), GroupSpec(310, 120, 1950, 1700))
        self.assertEqual([s["op"] for s in steps], ["power_limit", "lock_clocks", "offsets"])

    def test_reset_and_thermal_refusals(self):
        prof = build_profiles(p0_active=True)["balanced"]
        rows_reset = [{"index": 0, "needs_reset": True, "core_c": 40, "junc_c": 50}]
        ok, msg = check_preapply_safety(rows_reset, (0,), (), prof)
        self.assertFalse(ok)
        self.assertIn("requires reset", msg)

        rows_hot_vram = [{"index": 0, "needs_reset": False, "core_c": 55, "junc_c": 94.0}]
        ok2, msg2 = check_preapply_safety(rows_hot_vram, (0,), (), prof)
        self.assertFalse(ok2)
        self.assertIn("VRAM junction", msg2)

    def test_parse_fault_tolerant_nvidia_smi(self):
        sample = (
            "0, GPU-aaa, 00000000:01:00.0, NVIDIA GeForce RTX 3090, 48, 60, 120.5, 310, 1950, 10601, 45, Not Active, P0, Not Active, Not Active\n"
            "1, [GPU requires reset], [GPU requires reset], NVIDIA GeForce RTX 3090, [N/A], [N/A], [N/A], [N/A], [N/A], [N/A], [N/A], [N/A], [N/A], [N/A], [N/A]\n"
        )
        rows, bdf_map = parse_nvidia_smi_rows(sample)
        self.assertEqual(len(rows), 2)
        self.assertFalse(rows[0]["needs_reset"])
        self.assertTrue(rows[1]["needs_reset"])
        self.assertEqual(rows[0]["pci_bus_id"], "0000:01:00.0")
        self.assertEqual(bdf_map, {"0000:01:00.0": 0})


if __name__ == "__main__":
    unittest.main()
