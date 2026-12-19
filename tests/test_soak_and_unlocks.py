"""Unit tests for P0 JSON merging/reverting, Xid fail-closed checks, and soak helpers."""
from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import MagicMock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from frieza.stress import torch_device_bdf
from frieza.thermals import read_xid_count
from frieza.unlocks import _merge_p0_json, _strip_p0_json, plan_tensor_unlock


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
        self.assertIn("initramfs_content", plan)


if __name__ == "__main__":
    unittest.main()
