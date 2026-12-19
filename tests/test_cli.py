"""Unit tests for CLI flag routing, sudo-mode enforcement, and dry-run paths."""
from __future__ import annotations

import io
import json
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from frieza.cli import main


class TestCLI(unittest.TestCase):
    def _run(self, argv: list[str]) -> tuple[int, str, str]:
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            rc = main(argv)
        return rc, out.getvalue(), err.getvalue()

    def test_sudo_mode_none_refuses_root_apply(self):
        rc, out, _ = self._run(["--json", "--sudo-mode", "none", "apply", "cpu-governor", "--yes"])
        self.assertEqual(rc, 2)
        self.assertIn("sudo-mode none", json.loads(out)["error"])

    def test_apply_revert_rejects_upstream_guides(self):
        rc, out, _ = self._run(["--json", "apply", "tensor-unlock", "--revert"])
        self.assertEqual(rc, 2)
        self.assertIn("not automated", json.loads(out)["error"])

    def test_sudo_policy_print_scoped(self):
        rc, out, _ = self._run(["sudo-policy", "--print-scoped"])
        self.assertEqual(rc, 0)
        self.assertIn("/etc/sudoers.d/", out)
        self.assertIn("systemd-run", out)

    def test_comm_dry_run_does_not_mutate(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            ps = root / "srt/distributed/parallel_state.py"
            ps.parent.mkdir(parents=True)
            src = (
                "class GroupCoordinator:\n"
                "    def __init__(self, group_name='tp'):\n"
                "        self.pcie_ipc_comm: Optional[Any] = None\n"
                "    def all_reduce(self, input_):\n"
                "        if (\n"
                "                self.ca_comm is None\n"
                "                and self.qr_comm is None\n"
                "                and self.pymscclpp_comm is None\n"
                "                and self.torch_symm_mem_comm is None\n"
                "                and pynccl_comm is None\n"
                "        ):\n"
                "            return input_\n"
                "    def _resolve_outplace_all_reduce_method(self, input_):\n"
                "        if (\n"
                "            self.ca_comm is not None\n"
                "            and not self.ca_comm.disabled\n"
                "            and not should_use_pymscclpp_allreduce\n"
                "            and self.ca_comm.should_custom_ar(input_)\n"
                "        ):\n"
                "            return 'ca'\n"
                "    def _all_reduce_out_place(self, input_, outplace_all_reduce_method):\n"
                "        assert any([qr_comm, ca_comm, pymscclpp_comm, torch_symm_mem_comm, pynccl_comm])\n"
                "    def _all_gather_into_tensor(self, output: torch.Tensor, input: torch.Tensor):\n"
                "        return None\n"
            )
            ps.write_text(src, encoding="utf-8")
            rc, out, _ = self._run(["--json", "--dry-run", "comm", "install", "--engine", "sglang", "--target-dir", str(root)])
            self.assertEqual(rc, 0)
            self.assertEqual(json.loads(out)["status"], "would_patch")
            self.assertEqual(ps.read_text(encoding="utf-8"), src)

    def test_profile_disjoint_and_auto_exclude_worker(self):
        rc, out, _ = self._run(["--json", "profile", "status", "--main-gpus", "0,1", "--worker-gpus", "1,6"])
        self.assertEqual(rc, 2)
        self.assertIn("disjoint", json.loads(out)["error"])

        fake_st = {"p0_active": True, "main_total_w": 0.0, "worker_total_w": 0.0, "total_w": 0.0, "gpus": [], "advisories": []}
        with patch("frieza.cli.auto_detect_3090_indices", return_value=(0, 1, 5, 6)), patch(
            "frieza.cli.collect_profile_status", return_value=fake_st
        ) as mock_col:
            rc2, _, _ = self._run(["--json", "profile", "status", "--worker-gpus", "1,6"])
            self.assertEqual(rc2, 0)
            mock_col.assert_called_once_with((0, 5), (1, 6), gddr6x_bin="")

    def test_soak_and_tune_dry_run(self):
        rc, out, _ = self._run(["--json", "--dry-run", "tune", "--gpus", "0"])
        self.assertEqual(rc, 0)
        self.assertEqual(json.loads(out)["status"], "dry-run")

        rc2, out2, _ = self._run(["--json", "--dry-run", "soak", "--gpus", "0", "--standalone", "--duration", "60"])
        self.assertEqual(rc2, 0)
        self.assertEqual(json.loads(out2)["status"], "dry-run")


if __name__ == "__main__":
    unittest.main()
