"""Unit tests for P0 JSON merging/reverting, Xid fail-closed checks, and soak helpers."""
from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import MagicMock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from frieza.stress import check_memory_retry_plateau, torch_device_bdf
from frieza.thermals import read_xid_count
from frieza.unlocks import (
    CpuDmaLatencyGuard,
    _merge_p0_json,
    _strip_p0_json,
    apply_host_shm_memlock,
    apply_pcie_acs_disable,
    apply_pcie_relaxed_ordering,
    apply_persistence_mode,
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

        p2p = plan_p2p_driver({"driver": {"version": "595.112.07"}, "secure_boot": "enabled"})
        self.assertIn("KERNELRELEASE", p2p["dkms_template"])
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
        # Positive PCIe replay counter delta rejects.
        ok_rp, msg_rp = check_memory_retry_plateau(920.0, 0.5, 955.0, 0.5, 950.0, replay_delta=2)
        self.assertFalse(ok_rp)
        self.assertIn("replay", msg_rp)

    def test_new_host_unlock_dry_runs_and_cpu_dma_guard(self):
        from frieza.unlocks import apply_p0_unlock

        self.assertEqual(apply_persistence_mode(dry_run=True, persist=True)["status"], "dry-run")
        shm_prev = apply_host_shm_memlock(dry_run=True)
        self.assertIn("huge=within_size", shm_prev["preview"])
        self.assertTrue(any("new SSH/login sessions" in n for n in shm_prev["notes"]))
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


if __name__ == "__main__":
    unittest.main()
