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
        from frieza.profiles import resolve_specs

        profs_p0 = build_profiles(p0_active=True)
        profs_p2 = build_profiles(p0_active=False)
        for name in ("eco", "balanced", "max", "sprint"):
            self.assertEqual(profs_p0[name].main.mem_mhz, 1000, name)
            self.assertEqual(profs_p2[name].main.mem_mhz, 1500, name)
        m_ov, w_ov = resolve_specs(profs_p0["balanced"], mem=1700)
        self.assertEqual(m_ov.mem_mhz, 1700)
        assert w_ov is not None
        self.assertEqual(w_ov.mem_mhz, 1700)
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
        rows_reset = [{"index": 0, "name": "NVIDIA GeForce RTX 3090", "needs_reset": True, "core_c": 40, "junc_c": 50}]
        ok, msg = check_preapply_safety(rows_reset, (0,), (), prof)
        self.assertFalse(ok)
        self.assertIn("requires reset", msg)

        rows_hot_vram = [{"index": 0, "name": "NVIDIA GeForce RTX 3090", "needs_reset": False, "core_c": 55, "junc_c": 94.0}]
        ok2, msg2 = check_preapply_safety(rows_hot_vram, (0,), (), prof)
        self.assertFalse(ok2)
        self.assertIn("VRAM junction", msg2)

        # Missing target GPU must fail closed.
        ok3, msg3 = check_preapply_safety([], (0,), (), prof)
        self.assertFalse(ok3)
        self.assertIn("missing", msg3.lower())

        # Non-3090 GPU must be refused unless allow_non_3090=True.
        rows_5090 = [{"index": 0, "name": "NVIDIA GeForce RTX 5090", "needs_reset": False, "core_c": 40, "junc_c": 50.0}]
        ok4, msg4 = check_preapply_safety(rows_5090, (0,), (), prof)
        self.assertFalse(ok4)
        self.assertIn("3090", msg4)
        ok5, _ = check_preapply_safety(rows_5090, (0,), (), prof, allow_non_3090=True)
        self.assertTrue(ok5)

    def test_unlocked_vf_guard_and_p0_json_parsing(self):
        import json
        import tempfile
        from frieza.profiles import file_enables_p0, generate_systemd_unit

        with self.assertRaises(ValueError):
            validate_spec("main", GroupSpec(310, 120, 0, 1700), False, p0_active=True)
        warns = validate_spec("main", GroupSpec(310, 120, 0, 1700), False, p0_active=True, force_unlocked_vf=True)
        self.assertTrue(warns)

        with tempfile.TemporaryDirectory() as td:
            p_bad = Path(td) / "bad.rc"
            p_bad.write_text(json.dumps({"profiles": [{"name": "X", "settings": [{"key": "0x166c5e", "value": 1}]}], "rules": [{"profile": "X"}]}), encoding="utf-8")
            self.assertFalse(file_enables_p0(p_bad))
            p_good = Path(td) / "good.rc"
            p_good.write_text(
                json.dumps({
                    "profiles": [{"name": "X", "settings": [{"key": "0x166c5e", "value": 0}]}],
                    "rules": [{"pattern": {"feature": "true", "matches": ""}, "profile": "X"}],
                }),
                encoding="utf-8",
            )
            self.assertTrue(file_enables_p0(p_good))
            p_str_true = Path(td) / "str_true.rc"
            p_str_true.write_text(
                json.dumps({
                    "profiles": [{"name": "X", "settings": [{"key": "0x166c5e", "value": 0}]}],
                    "rules": [{"pattern": "true", "profile": "X"}],
                }),
                encoding="utf-8",
            )
            self.assertTrue(file_enables_p0(p_str_true))
            p_wild = Path(td) / "wild.rc"
            p_wild.write_text(
                json.dumps({
                    "profiles": [{"name": "X", "settings": [{"key": "0x166c5e", "value": 0}]}],
                    "rules": [{"pattern": {"feature": "procname", "matches": ".*"}, "profile": "X"}],
                }),
                encoding="utf-8",
            )
            self.assertTrue(file_enables_p0(p_wild))
            for app in ("obs", "Discord", "wivrn-server"):
                pa = Path(td) / f"app_{app}.rc"
                pa.write_text(
                    json.dumps({
                        "profiles": [{"name": "X", "settings": [{"key": "0x166c5e", "value": 0}]}],
                        "rules": [{"pattern": {"feature": "procname", "matches": app}, "profile": "X"}],
                    }),
                    encoding="utf-8",
                )
                self.assertFalse(file_enables_p0(pa), f"Expected app-scoped rule {app} to be rejected")
            p_no_pat = Path(td) / "nopat.rc"
            p_no_pat.write_text(
                json.dumps({"profiles": [{"name": "X", "settings": [{"key": "0x166c5e", "value": 0}]}], "rules": [{"profile": "X"}]}),
                encoding="utf-8",
            )
            self.assertFalse(file_enables_p0(p_no_pat))
            p_bad_ref = Path(td) / "bad_ref.rc"
            p_bad_ref.write_text(
                json.dumps({
                    "reference": "https://docs.nvidia.com/XFree86/Linux-x86_64/",
                    "profiles": [{"name": "X", "settings": [{"key": "0x166c5e", "value": 0}]}],
                    "rules": [{"pattern": {"feature": "true", "matches": ""}, "profile": "X"}],
                }),
                encoding="utf-8",
            )
            self.assertFalse(file_enables_p0(p_bad_ref))
            p_comment = Path(td) / "comment.rc"
            p_comment.write_text("# 0x166c5e\n", encoding="utf-8")
            self.assertFalse(file_enables_p0(p_comment))

        with self.assertRaises(ValueError):
            generate_systemd_unit("/usr/local/bin/frieza", "sprint", (0,), ())
        unit = generate_systemd_unit(
            "/usr/local/bin/frieza", "balanced", (0, 5), (1, 6),
            main_mem=1700, worker_mem=1700, main_cap=1950, worker_cap=1830,
            main_pl=310, from_binning=True,
        )
        self.assertIn("Wants=nvidia-persistenced.service", unit)
        self.assertIn("--main-mem 1700", unit)
        self.assertIn("--main-cap 1950", unit)
        self.assertIn("--worker-cap 1830", unit)
        self.assertIn("--pl 310", unit)
        self.assertIn("--from-binning", unit)

    def test_driver_gate_main_per_gpu_validate_and_apply_group_nvml(self):
        from unittest.mock import MagicMock, patch
        from frieza.profiles import apply_group, detect_p0_active

        # Old driver (< 595.45.4) must report P0 inactive even if rc file exists.
        with patch("frieza.profiles.file_enables_p0", return_value=True):
            self.assertFalse(detect_p0_active(driver_version="590.48.01"))
            self.assertFalse(detect_p0_active(driver_version="595.45.3"))
            self.assertTrue(detect_p0_active(driver_version="595.112.07"))

        # Per-GPU main(G0) label must keep MAIN_SIMUL_MAX_W (330W), not fall back to worker 280W.
        self.assertEqual(validate_spec("main(G0)", GroupSpec(310, 120, 1950, 1700), False, True), [])

        fake_nvml = MagicMock()
        fake_nvml.read_power_constraints_w.return_value = (100, 350)
        fake_nvml.set_offsets.return_value = "modern"
        with patch("frieza.profiles.is_root", return_value=True):
            notes = apply_group(fake_nvml, (0,), GroupSpec(310, 120, 1950, 1700), dry_run=False)
        fake_nvml.set_power_limit_w.assert_called_once_with(0, 310)
        fake_nvml.set_locked_gpu_clocks.assert_called_once_with(0, 210, 1950)
        fake_nvml.set_offsets.assert_called_once_with(0, 120, 1700, also_pstate2=False)
        self.assertTrue(notes)

        fake_nvml.read_power_constraints_w.return_value = (100, 300)
        with patch("frieza.profiles.is_root", return_value=True):
            with self.assertRaises(ValueError):
                apply_group(fake_nvml, (0,), GroupSpec(310, 120, 1950, 1700), dry_run=False)

    def test_fan_curve_and_fanguard_skips_zero_fan(self):
        from unittest.mock import MagicMock
        from frieza.profiles import FanGuard, compute_fan_target_pct

        self.assertEqual(compute_fan_target_pct(40, 50), 45)
        self.assertGreaterEqual(compute_fan_target_pct(75, 50), 90)
        self.assertEqual(compute_fan_target_pct(60, 92), 100)
        self.assertEqual(compute_fan_target_pct(None, None), 40)

        fake_nvml = MagicMock()
        fake_nvml.read_num_fans.side_effect = lambda idx: 2 if idx == 0 else 0
        def fake_query(gpu_filter=None, gddr6x_bin=""):
            return ([{"index": 0, "core_c": 70, "junc_c": 88}, {"index": 1, "core_c": 70, "junc_c": 88}], {})

        with FanGuard((0, 1), interval_s=0.5, nvml_factory=lambda _ids: fake_nvml, query_fn=fake_query) as fg:
            self.assertEqual(fg.controlled_gpus, [0])
            import time as _t
            _t.sleep(0.1)
        fake_nvml.reset_fan_speed_default.assert_called_once_with(0)

    def test_soak_receipt_binding(self):
        import json
        import tempfile
        from frieza.profiles import has_valid_soak_receipt

        with tempfile.TemporaryDirectory() as td:
            rp = Path(td) / "soak_pass.json"
            rp.write_text(
                json.dumps({"passed": True, "duration_s": 1805.0, "new_xids": 0, "xid_verified": True, "target_gpus": [0, 5], "p0_active": True}),
                encoding="utf-8",
            )
            self.assertTrue(has_valid_soak_receipt(rp, target_gpus=(0, 5), p0_active=True)[0])
            self.assertFalse(has_valid_soak_receipt(rp, target_gpus=(0, 5, 7), p0_active=True)[0])
            self.assertFalse(has_valid_soak_receipt(rp, target_gpus=(0, 5), p0_active=False)[0])
            rp.write_text(json.dumps({"passed": True, "duration_s": 1805.0, "new_xids": None, "xid_verified": False}), encoding="utf-8")
            self.assertFalse(has_valid_soak_receipt(rp)[0])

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
        self.assertIsNone(rows[0]["vram_used_mib"])
        self.assertIsNone(rows[0]["clocks_event_active"])
        self.assertEqual(bdf_map, {"0000:01:00.0": 0})

        ext_sample = (
            "0, GPU-aaa, 00000000:01:00.0, NVIDIA GeForce RTX 3090, 48, 60, 120.5, 310, 1950, 10601, "
            "45, Not Active, P0, Not Active, Not Active, Not Active, Enabled, 21308, 0x0000000000000004\n"
        )
        rows_ext, _ = parse_nvidia_smi_rows(ext_sample)
        self.assertEqual(rows_ext[0]["persistence_mode"], "Enabled")
        self.assertEqual(rows_ext[0]["vram_used_mib"], 21308)
        self.assertEqual(rows_ext[0]["clocks_event_active"], "0x0000000000000004")

    def test_single_gpu_350w_keep_factory_pl_p2_pstate_and_receipt_offsets(self):
        import json
        import tempfile
        from unittest.mock import MagicMock, patch
        from frieza.nvml import NVML_PSTATE_2
        from frieza.profiles import apply_group, generate_systemd_unit, has_valid_soak_receipt

        # Single-GPU rigs allow up to 350W without requiring sprint mode.
        self.assertEqual(validate_spec("main", GroupSpec(350, 120, 1950, 1700), False, True, single_gpu=True), [])

        fake_nvml = MagicMock()
        fake_nvml.read_power_constraints_w.return_value = (100, 385)
        fake_nvml.read_default_power_limit_w.return_value = 350
        fake_nvml.set_offsets.return_value = "modern"

        # keep_pl leaves power limit untouched, p0_active=False targets NVML_PSTATE_2.
        with patch("frieza.profiles.is_root", return_value=True):
            notes_k = apply_group(fake_nvml, (0,), GroupSpec(310, 120, 1950, 2200), dry_run=False, p0_active=False, keep_pl=True)
        fake_nvml.set_power_limit_w.assert_not_called()
        fake_nvml.set_offsets.assert_called_once_with(0, 120, 2200, pstate=NVML_PSTATE_2, also_pstate2=False)
        self.assertIn("PL=keep", notes_k[0])

        # factory_pl queries NVML default PL and applies it.
        fake_nvml.reset_mock()
        with patch("frieza.profiles.is_root", return_value=True):
            notes_f = apply_group(fake_nvml, (0,), GroupSpec(330, 0, 0, 0), dry_run=False, factory_pl=True)
        fake_nvml.read_default_power_limit_w.assert_called_once_with(0)
        fake_nvml.set_power_limit_w.assert_called_once_with(0, 350)
        self.assertIn("350W (factory)", notes_f[0])

        # systemd unit carries --binning-path and --keep-pl (dropping --pl when --keep-pl).
        unit = generate_systemd_unit(
            "/usr/local/bin/frieza",
            "balanced",
            (0, 1),
            (),
            main_pl=310,
            from_binning=True,
            binning_path="/home/u/.config/frieza/binning.json",
            keep_pl=True,
        )
        self.assertIn("--keep-pl", unit)
        self.assertIn("--binning-path /home/u/.config/frieza/binning.json", unit)
        self.assertNotIn("--pl 310", unit)

        # Soak receipt rejects higher target offsets than what was soaked.
        with tempfile.TemporaryDirectory() as td:
            rp = Path(td) / "soak_pass.json"
            rp.write_text(
                json.dumps(
                    {
                        "passed": True,
                        "duration_s": 1805.0,
                        "new_xids": 0,
                        "xid_verified": True,
                        "target_gpus": [0],
                        "p0_active": True,
                        "applied_offsets": {"0": {"gpc_mhz": 0, "mem_mhz": 0}},
                    }
                ),
                encoding="utf-8",
            )
            ok_low, msg_low = has_valid_soak_receipt(rp, target_gpus=(0,), p0_active=True, expected_offsets={0: (120, 1700)})
            self.assertFalse(ok_low)
            self.assertIn("below requested", msg_low)
            self.assertTrue(has_valid_soak_receipt(rp, target_gpus=(0,), p0_active=True, expected_offsets={0: (0, 0)})[0])

    def test_open_driver_regex_nvml_fallback_nonroot_guards_and_stock_350w(self):
        import tempfile
        from unittest.mock import MagicMock, patch
        from frieza.nvml import (
            NVML_ERROR_NOT_SUPPORTED,
            NVML_PSTATE_0,
            NVML_PSTATE_2,
            NVML_SUCCESS,
            NVMLClient,
        )
        from frieza.profiles import FanGuard, _read_proc_driver_version, apply_group, validate_systemd_binary

        # Open Kernel Module regex match
        sample_proc = "NVRM version: NVIDIA UNIX Open Kernel Module for x86_64  570.124.06  Release Build\n"
        with patch.object(Path, "read_text", return_value=sample_proc), patch.object(Path, "exists", return_value=True):
            self.assertEqual(_read_proc_driver_version(), "570.124.06")

        # NVMLClient.set_offsets: P2->P0 reset + partial NOT_SUPPORTED fallback -> "mixed"
        client = object.__new__(NVMLClient)
        client.lib = MagicMock()
        client._has_modern_set = True
        client._has_legacy_set_gpc = True
        client._has_legacy_set_mem = True
        client.ensure_handle = MagicMock(return_value=1)
        client.lib.nvmlDeviceSetClockOffsets.side_effect = [NVML_SUCCESS, NVML_SUCCESS, NVML_SUCCESS, NVML_SUCCESS]
        self.assertEqual(client.set_offsets(0, 0, 0, pstate=NVML_PSTATE_2, also_pstate2=True), "modern")
        # Opposite P-state (P0) must be cleared.
        called_pstates = [call.args[1]._obj.pstate for call in client.lib.nvmlDeviceSetClockOffsets.call_args_list]
        self.assertIn(NVML_PSTATE_2, called_pstates)
        self.assertIn(NVML_PSTATE_0, called_pstates)

        client.lib.nvmlDeviceSetClockOffsets.side_effect = [NVML_ERROR_NOT_SUPPORTED, NVML_SUCCESS]
        client.lib.nvmlDeviceSetGpcClkVfOffset.return_value = NVML_SUCCESS
        self.assertEqual(client.set_offsets(0, 120, 1700, pstate=NVML_PSTATE_0, also_pstate2=False), "mixed")

        # apply_group refuses non-root when dry_run=False
        with patch("frieza.profiles.is_root", return_value=False):
            with self.assertRaises(PermissionError):
                apply_group(MagicMock(), (0,), GroupSpec(310, 120, 1950, 1700), dry_run=False)

        # FanGuard refuses non-root with default NVMLClient factory
        with patch("frieza.profiles.is_root", return_value=False):
            fg = FanGuard((0,))
            with self.assertRaises(PermissionError):
                fg.__enter__()

        # FanGuard signal handler only sets _stop and raises without calling _restore_all directly
        import signal as _sig

        fake_nvml_fg = MagicMock()
        fake_nvml_fg.read_num_fans.return_value = 2
        captured_handlers: dict[int, object] = {}
        fg2 = FanGuard((0,), interval_s=0.5, nvml_factory=lambda _ids: fake_nvml_fg, query_fn=lambda **kw: ([], {}))
        called_restore: list[bool] = []
        fg2._restore_all = lambda: called_restore.append(True)
        with (
            patch("frieza.profiles.signal.getsignal", return_value=_sig.SIG_DFL),
            patch("frieza.profiles.signal.signal", side_effect=lambda s, h: captured_handlers.__setitem__(int(s), h)),
        ):
            fg2.__enter__()
            try:
                handler = captured_handlers[int(_sig.SIGINT)]
                self.assertTrue(callable(handler))
                with self.assertRaises(KeyboardInterrupt):
                    handler(_sig.SIGINT, None)
                self.assertTrue(fg2._stop.is_set())
                self.assertEqual(called_restore, [])
            finally:
                fg2.__exit__(None, None, None)

        # validate_systemd_binary rejects non-executable cli.py (when no system frieza binary on PATH)
        with tempfile.TemporaryDirectory() as td:
            cli_py = Path(td) / "cli.py"
            cli_py.write_text("#!/usr/bin/env python3\n", encoding="utf-8")
            with patch("frieza.profiles.shutil.which", return_value=None), self.assertRaises(ValueError):
                validate_systemd_binary(str(cli_py))

        # stock preset uses pl_w=350 and multi-GPU >330W emits warning
        profs = build_profiles(p0_active=True)
        self.assertEqual(profs["stock"].main.pl_w, 350)
        warns = validate_spec("main", GroupSpec(350, 0, 0, 0), False, p0_active=True, single_gpu=False)
        self.assertTrue(any("330" in w or "thermal" in w.lower() for w in warns))


if __name__ == "__main__":
    unittest.main()
