"""Unit tests for P0 JSON merging/reverting, Xid fail-closed checks, and soak helpers."""
from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import MagicMock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from frieza.soak import parse_endpoint, run_soak
from frieza.stress import check_memory_retry_plateau, run_tune, torch_device_bdf
from frieza.thermals import read_xid_count
from frieza.unlocks import (
    CpuDmaLatencyGuard,
    _merge_p0_json,
    _strip_p0_json,
    apply_host_shm_memlock,
    apply_pcie_acs_disable,
    apply_pcie_relaxed_ordering,
    apply_persistence_mode,
    build_vbios_guide,
    plan_p2p_driver,
    plan_tensor_unlock,
)


class TestSoakAndUnlocks(unittest.TestCase):
    def test_p0_json_merge_and_targeted_revert(self):
        existing = json.dumps(
            {
                "reference": "user",
                "profiles": [{"name": "UserCustom", "settings": [{"key": "0x111111", "value": 42}]}],
                "rules": [{"pattern": {"feature": "procname", "matches": "app"}, "profile": "UserCustom"}],
            }
        )
        merged = _merge_p0_json(existing)
        data = json.loads(merged)
        self.assertNotIn("reference", data)
        names = {p["name"] for p in data["profiles"]}
        self.assertEqual(names, {"UserCustom", "FriezaCudaP0"})

        stripped, found = _strip_p0_json(merged)
        self.assertTrue(found)
        assert stripped is not None
        sdata = json.loads(stripped)
        self.assertEqual([p["name"] for p in sdata["profiles"]], ["UserCustom"])

        empty, found2 = _strip_p0_json(_merge_p0_json(""))
        self.assertTrue(found2)
        self.assertIsNone(empty)

    def test_read_xid_count_empty_stdout_is_none(self):
        fake = MagicMock(returncode=0, stdout="")
        with patch("frieza.thermals.subprocess.run", return_value=fake):
            self.assertIsNone(read_xid_count())
        fake_err = MagicMock(returncode=1, stdout="NVRM: Xid")
        with patch("frieza.thermals.subprocess.run", return_value=fake_err):
            self.assertIsNone(read_xid_count())
        fake_ok = MagicMock(returncode=0, stdout="Dec 18 kernel: Linux\nDec 18 kernel: NVRM: Xid 120\n")
        with patch("frieza.thermals.subprocess.run", return_value=fake_ok):
            self.assertEqual(read_xid_count(), 1)

    def test_torch_device_bdf_formats_int_properties(self):
        props = MagicMock(pci_domain_id=0, pci_bus_id=48, pci_device_id=0)
        fake_torch = MagicMock()
        fake_torch.cuda.get_device_properties.return_value = props
        self.assertEqual(torch_device_bdf(fake_torch, 0), "0000:30:00.0")

    def test_plan_tensor_unlock_uses_mktemp_and_includes_initramfs(self):
        fake_probe = {
            "gpus": [{"index": 0, "is_3090": True, "pci_bus_id": "0000:01:00.0"}],
            "secure_boot": "disabled",
        }
        plan = plan_tensor_unlock(fake_probe)
        joined = "\n".join(plan["commands"])
        self.assertIn("mktemp -d", joined)
        self.assertNotIn("/tmp/gpu-unlock", joined)
        self.assertEqual(plan["targets_param"], "gpu_unlock.targets=all")
        self.assertIn("sudo make install", joined)
        self.assertIn("initramfs_content", plan)
        self.assertIn("./frieza bench", plan["verify_commands"])
        self.assertNotIn("query-tensor-rates || true", "\n".join(plan["verify_commands"]))

        p2p = plan_p2p_driver({"driver": {"version": "595.112.07"}, "secure_boot": "enabled"})
        self.assertIn("KERNELRELEASE", p2p["dkms_template"])
        self.assertIn("git apply", "\n".join(p2p["commands"]))
        self.assertTrue(
            any(
                k in "\n".join(p2p["commands"])
                for k in ("update-initramfs", "mkinitcpio", "dracut", "nixos-rebuild", "Rebuild your distro initramfs")
            )
        )
        self.assertTrue(any("MOK" in n for n in p2p["notes"]))

    def test_memory_retry_plateau_detector(self):
        # Normal clean scaling passes.
        ok, _ = check_memory_retry_plateau(920.0, 0.4, 955.0, 0.8, 945.0, replay_delta=0)
        self.assertTrue(ok)
        # Bandwidth regression (>1% below best) rejects.
        ok_bw, msg_bw = check_memory_retry_plateau(920.0, 0.4, 930.0, 0.8, 950.0, replay_delta=0)
        self.assertFalse(ok_bw)
        self.assertIn("regressed", msg_bw)
        # Excessive IQR jitter rejects.
        ok_sp, msg_sp = check_memory_retry_plateau(920.0, 0.5, 955.0, 6.2, 950.0, replay_delta=0)
        self.assertFalse(ok_sp)
        self.assertIn("IQR spread", msg_sp)
        # Positive PCIe replay counter delta warns without rejecting pure VRAM copy tuning.
        ok_rp, msg_rp = check_memory_retry_plateau(920.0, 0.5, 955.0, 0.5, 950.0, replay_delta=2)
        self.assertTrue(ok_rp)
        self.assertIn("PCIe link warning", msg_rp)

    def test_new_host_unlock_dry_runs_and_cpu_dma_guard(self):
        from frieza.unlocks import apply_p0_unlock

        self.assertEqual(apply_persistence_mode(dry_run=True, persist=True)["status"], "dry-run")
        shm_prev = apply_host_shm_memlock(dry_run=True, persist=True)
        self.assertIn("huge=within_size", shm_prev["preview"])
        self.assertIn("frieza-shm-hugepages.service", shm_prev["persist_unit"])
        self.assertIn("ExecStart=", shm_prev["preview"])
        self.assertTrue(any("new SSH/login sessions" in n for n in shm_prev["notes"]))
        shm_rev = apply_host_shm_memlock(dry_run=True, revert=True)
        self.assertIn("frieza-shm-hugepages.service", shm_rev["preview"])
        p0_sys = apply_p0_unlock(system=True, dry_run=True)
        self.assertFalse(any("apply p0-unlock --system --yes" in n for n in p0_sys["notes"]))
        self.assertTrue(any("bind-mount" in n for n in p0_sys["notes"]))
        p0_usr = apply_p0_unlock(system=False, dry_run=True)
        self.assertTrue(any("apply p0-unlock --system --yes" in n for n in p0_usr["notes"]))
        acs = apply_pcie_acs_disable(dry_run=True)
        self.assertIn(acs["status"], ("dry-run", "skipped_vm"))
        ro = apply_pcie_relaxed_ordering(dry_run=True)
        self.assertIn("NVreg_EnablePCIERelaxedOrderingMode=1", ro["preview"])
        with CpuDmaLatencyGuard(5, dev_path=Path(tempfile.gettempdir()) / "nonexistent_dma_lat_guard") as g:
            self.assertFalse(g.active)

    def test_parse_endpoint_v1_and_colon_models(self):
        ep1 = parse_endpoint("main=http://localhost:8000/v1/=llama3:8b")
        self.assertEqual(ep1["url"], "http://localhost:8000")
        self.assertEqual(ep1["model"], "llama3:8b")
        self.assertEqual(ep1["workers"], 2)
        self.assertEqual(ep1["prefill_words"], 4500)

        ep2 = parse_endpoint("w=http://127.0.0.1:8001/v1=qwen:35b:4:3000")
        self.assertEqual(ep2["url"], "http://127.0.0.1:8001")
        self.assertEqual(ep2["model"], "qwen:35b")
        self.assertEqual(ep2["workers"], 4)
        self.assertEqual(ep2["prefill_words"], 3000)

        with self.assertRaises(ValueError):
            parse_endpoint("bad=http://localhost:8000=")

    def test_soak_therm_thr_and_drift_populate_fail_reasons(self):
        # Advance simulated clock across 1205s in 300s steps so mid/end windows exist.
        ticks = iter([0.0, 0.0, 350.0, 750.0, 1150.0, 1205.0, 1205.0])
        rows_seq = iter(
            [
                [{"index": 0, "core_c": 60, "junc_c": 76.0, "junc_source": "nvapi", "hotspot_c": 68.0, "fan_pct": 55, "power_w": 300.0, "power_limit_w": 310, "gr_mhz": 1950, "mem_mhz": 10601, "pstate": "P0", "util_pct": 99, "pwr_cap_active": False, "hw_therm_thr": True, "sw_therm_thr": False}],
                [{"index": 0, "core_c": 61, "junc_c": 77.0, "junc_source": "nvapi", "hotspot_c": 69.0, "fan_pct": 55, "power_w": 300.0, "power_limit_w": 310, "gr_mhz": 1950, "mem_mhz": 10601, "pstate": "P0", "util_pct": 99, "pwr_cap_active": False, "hw_therm_thr": False, "sw_therm_thr": False}],
                [{"index": 0, "core_c": 63, "junc_c": 79.0, "junc_source": "nvapi", "hotspot_c": 71.0, "fan_pct": 60, "power_w": 300.0, "power_limit_w": 310, "gr_mhz": 1950, "mem_mhz": 10601, "pstate": "P0", "util_pct": 99, "pwr_cap_active": False, "hw_therm_thr": False, "sw_therm_thr": False}],
                [{"index": 0, "core_c": 66, "junc_c": 82.0, "junc_source": "nvapi", "hotspot_c": 74.0, "fan_pct": 65, "power_w": 300.0, "power_limit_w": 310, "gr_mhz": 1950, "mem_mhz": 10601, "pstate": "P0", "util_pct": 99, "pwr_cap_active": False, "hw_therm_thr": False, "sw_therm_thr": False}],
            ]
        )
        with tempfile.TemporaryDirectory() as td:
            with (
                patch("frieza.soak.time.time", side_effect=lambda: next(ticks, 1205.0)),
                patch("frieza.soak.time.sleep"),
                patch("frieza.soak.query_gpus", side_effect=lambda **kw: (next(rows_seq), {})),
                patch("frieza.soak.read_xid_count", return_value=0),
                patch("frieza.soak._snapshot_hw_counters", return_value={}),
                patch("frieza.soak.NVMLClient") as mock_nvml_cls,
                patch("frieza.soak.detect_p0_active", return_value=True),
                patch("frieza.soak._wait_health", return_value=True),
                patch("frieza.soak.MemoryChannels", side_effect=OSError("no nvapi")),
            ):
                mock_nvml_cls.return_value.__enter__.return_value.read_offsets.return_value = (120, 1700, 310)
                ep = [{"name": "t", "url": "http://127.0.0.1:9999", "model": "m", "workers": 0, "prefill_words": 10}]
                summary = run_soak(gpu_ids=(0,), duration_s=1200, endpoints=ep, out_dir=td, standalone=False, print_fn=lambda _s: None)
            self.assertFalse(summary["passed"])
            joined = "\n".join(summary["fail_reasons"])
            self.assertIn("thermal-throttle", joined)
            self.assertIn("drifted", joined)
            self.assertEqual(summary["applied_offsets"]["0"]["gpc_mhz"], 120)
            self.assertTrue(Path(summary["summary_path"]).is_file())

    def test_run_tune_finally_clock_cap_restore_and_p2_pstate(self):
        from frieza.nvml import NVML_PSTATE_2

        with self.assertRaises(ValueError):
            run_tune((0,), p0_active=True, duration_per_step=0.0, dry_run=True)

        fake_rows = [{"index": 0, "name": "NVIDIA GeForce RTX 3090", "pci_bus_id": "0000:01:00.0", "pci_id": "10de:2204", "needs_reset": False, "core_c": 40, "junc_c": 50.0}]
        fake_stress = {"ok": True, "gpus": {"0": {"median_gb_s": 940.0, "iqr_pct": 0.4}}}
        fake_torch = MagicMock()

        for prior_og, expect_rgc in ((120, False), (0, True)):
            fake_nvml = MagicMock()
            fake_nvml.read_offsets.return_value = (prior_og, 1500, 310)
            fake_nvml.read_pcie_replay_counter.return_value = 0
            cmds: list[list[str]] = []

            def fake_subproc(cmd, **_kw):
                cmds.append(cmd)
                return MagicMock(returncode=0)

            with tempfile.TemporaryDirectory() as td:
                with (
                    patch("frieza.stress.is_root", return_value=True),
                    patch("frieza.stress._require_torch", return_value=fake_torch),
                    patch("frieza.stress.query_gpus", return_value=(fake_rows, {})),
                    patch("frieza.stress.read_xid_count", return_value=0),
                    patch("frieza.stress.map_nvml_to_torch_devices", return_value={0: 0}),
                    patch("frieza.stress.NVMLClient", return_value=fake_nvml),
                    patch("frieza.stress.run_stress", return_value=fake_stress),
                    patch("frieza.stress.resolve_user_home", return_value=Path(td)),
                    patch("subprocess.run", side_effect=fake_subproc),
                ):
                    rep = run_tune((0,), p0_active=False, duration_per_step=1.0, dry_run=False)
                self.assertIn("timestamp_utc", rep)
                self.assertEqual(rep["gpus"]["0"]["pci_bus_id"], "0000:01:00.0")
                self.assertEqual(any("-rgc" in c for c in cmds), expect_rgc)
                self.assertTrue(any(c.kwargs.get("pstate") == NVML_PSTATE_2 for c in fake_nvml.set_offsets.call_args_list))

    def test_acs_backup_notes_and_vbios_resource1_resize(self):
        with patch("frieza.unlocks._is_virtualized", return_value=False):
            acs = apply_pcie_acs_disable(dry_run=True)
        self.assertTrue(any("acs_orig.json" in n for n in acs["notes"]))
        self.assertTrue(any("resets on reboot" in n for n in acs["notes"]))

        with tempfile.TemporaryDirectory() as td:
            fake_probe = {
                "gpus": [{"index": 0, "is_3090": True, "pci_bus_id": "0000:01:00.0", "name": "RTX 3090", "bar1_mib": 256, "vbios": "94.02.26"}],
            }
            guide = build_vbios_guide(fake_probe)
            self.assertIn("resource1_resize", guide["cards"][0])
            self.assertTrue(any("resource1_resize" in s for s in guide["steps"]))

    def test_soak_tune_governor_and_acs_fail_fast_regressions(self):
        from frieza.unlocks import apply_cpu_governor

        # run_soak fails fast on xids_before is None and non-root fan_guard
        with patch("frieza.soak.read_xid_count", return_value=None):
            with self.assertRaises(RuntimeError):
                run_soak(gpu_ids=(0,), duration_s=10, endpoints=[], standalone=True)
        with patch("frieza.soak.is_root", return_value=False):
            with self.assertRaises(PermissionError):
                run_soak(gpu_ids=(0,), duration_s=10, endpoints=[], standalone=True, fan_guard=True)

        # run_tune fails fast on busy GPUs and skips GPC sweep when baseline memory fails
        busy_rows = [{"index": 0, "name": "NVIDIA GeForce RTX 3090", "pci_bus_id": "0000:01:00.0", "pci_id": "10de:2204", "needs_reset": False, "core_c": 40, "junc_c": 50.0, "compute_apps": [{"pid": 99}]}]
        with (
            patch("frieza.stress.is_root", return_value=True),
            patch("frieza.stress._require_torch", return_value=MagicMock()),
            patch("frieza.stress.query_gpus", return_value=(busy_rows, {})),
            patch("frieza.stress.read_xid_count", return_value=0),
            patch("frieza.stress.map_nvml_to_torch_devices", return_value={0: 0}),
        ):
            with self.assertRaises(RuntimeError):
                run_tune((0,), p0_active=True, duration_per_step=1.0, dry_run=False)

        idle_rows = [{"index": 0, "name": "NVIDIA GeForce RTX 3090", "pci_bus_id": "0000:01:00.0", "pci_id": "10de:2204", "needs_reset": False, "core_c": 40, "junc_c": 50.0, "compute_apps": []}]
        fake_nvml = MagicMock()
        fake_nvml.read_offsets.return_value = (0, 0, 310)
        with tempfile.TemporaryDirectory() as td:
            with (
                patch("frieza.stress.is_root", return_value=True),
                patch("frieza.stress._require_torch", return_value=MagicMock()),
                patch("frieza.stress.query_gpus", return_value=(idle_rows, {})),
                patch("frieza.stress.read_xid_count", return_value=0),
                patch("frieza.stress.map_nvml_to_torch_devices", return_value={0: 0}),
                patch("frieza.stress.NVMLClient", return_value=fake_nvml),
                patch("frieza.stress.run_stress", return_value={"ok": False, "gpus": {}, "error": "boom"}),
                patch("frieza.stress.resolve_user_home", return_value=Path(td)),
                patch("subprocess.run", return_value=MagicMock(returncode=0)),
            ):
                rep = run_tune((0,), p0_active=True, duration_per_step=1.0, dry_run=False)
            self.assertNotIn("0", rep["gpus"])

        # apply_cpu_governor raises if 0 nodes written
        with patch("frieza.unlocks.is_root", return_value=True), patch("frieza.unlocks.Path.glob", return_value=[]):
            with self.assertRaises(RuntimeError):
                apply_cpu_governor(dry_run=False, persist=False)

        # plan_tensor_unlock avoids broken chmod on initramfs-tools and uses subshell cd
        tplan = plan_tensor_unlock({"gpus": [{"index": 0, "is_3090": True, "pci_bus_id": "0000:01:00.0"}], "secure_boot": "disabled"})
        tjoined = "\n".join(tplan["commands"])
        self.assertIn('(cd "$WORKDIR/gpu-unlock" && sudo make install)', tjoined)
        self.assertNotIn("chmod", tjoined)

        # apply_pcie_acs_disable checks setpci
        with (
            patch("frieza.unlocks._is_virtualized", return_value=False),
            patch("frieza.unlocks.is_root", return_value=True),
            patch("frieza.unlocks.shutil.which", return_value=None),
        ):
            with self.assertRaises(FileNotFoundError):
                apply_pcie_acs_disable(dry_run=False)


if __name__ == "__main__":
    unittest.main()
