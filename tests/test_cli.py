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
        self.assertIn("removed for security", out)
        self.assertNotIn("/etc/sudoers.d/", out)
        self.assertNotIn("systemd-run", out)

        rc_j, out_j, _ = self._run(["--json", "sudo-policy", "--print-scoped"])
        self.assertEqual(rc_j, 0)
        self.assertTrue(json.loads(out_j)["removed"])

        rc_m, out_m, _ = self._run(["--json", "sudo-policy"])
        self.assertEqual(rc_m, 0)
        self.assertEqual(json.loads(out_m)["modes"], ["none", "prompt"])

        # Legacy --sudo-mode scoped stays accepted and behaves like prompt.
        rc_s, out_s, _ = self._run(["--json", "--sudo-mode", "scoped", "sudo-policy"])
        self.assertEqual(rc_s, 0)
        self.assertEqual(json.loads(out_s)["modes"], ["none", "prompt"])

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

    def test_env_and_docker_args_strip_expandable_segments(self):
        fake_probe = {
            "gpus": [{"index": i, "is_3090": True} for i in (0, 1, 5, 6, 7, 8)],
            "topology": {
                "nvlink_pairs": [[0, 5], [1, 6], [7, 8]],
                "nvlink_pairs_count": 3,
                "p2p_ok_3090_pairs": 30,
                "p2p_total_3090_pairs": 30,
            },
            "p0_profile": {"active": True, "system_active": True},
            "host_audit": {"humming": {"installed": True, "version": "0.1.20", "needs_upgrade": True, "min_recommended": "0.1.21.post1"}},
        }
        with patch("frieza.cli.run_probe", return_value=fake_probe):
            for eng, exp_key in (
                ("vllm", "VLLM_TP4_HIERAR"),
                ("sglang", "SGLANG_TP4_HIERAR"),
                ("llama.cpp", None),
                ("exllamav3", None),
            ):
                rc, out, _ = self._run(["--json", "env", "--engine", eng, "--tp", "4"])
                self.assertEqual(rc, 0)
                data = json.loads(out)
                self.assertEqual(data["env"]["CUDA_DEVICE_ORDER"], "PCI_BUS_ID")
                self.assertEqual(data["env"]["CUDA_VISIBLE_DEVICES"], "0,5,1,6")
                self.assertEqual(data["env"]["NCCL_P2P_LEVEL"], "SYS")
                if eng == "vllm":
                    self.assertNotIn("PYTORCH_CUDA_ALLOC_CONF", data["unset"])
                    self.assertEqual(data["env"]["VLLM_FORCE_CUSTOM_ALL_REDUCE"], "0")
                    self.assertTrue(any("0.1.21.post1" in n for n in data["notes"]))
                else:
                    self.assertIn("PYTORCH_CUDA_ALLOC_CONF", data["unset"])
                if exp_key:
                    self.assertEqual(data["env"][exp_key], "1")
            rc_d, out_d, _ = self._run(["--json", "docker-args", "--tp", "4"])
            self.assertEqual(rc_d, 0)
            dd = json.loads(out_d)
            self.assertTrue(any("NCCL_P2P_LEVEL=SYS" in f for f in dd["flags"]))
            self.assertTrue(any("nvidia-application-profiles-rc" in f for f in dd["flags"]))
            self.assertFalse(any("expandable_segments" in f for f in dd["flags"]))
            self.assertTrue(any("device=0,5,1,6" in n for n in dd["notes"]))
            self.assertTrue(any("0.1.21.post1" in n for n in dd["notes"]))

    def test_vllm_comm_install_emits_humming_advisory(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            vllm_dir = root / "vllm"
            cc = vllm_dir / "distributed/device_communicators/cuda_communicator.py"
            cc.parent.mkdir(parents=True)
            cc.write_text(
                "class CudaCommunicator:\n"
                "    def __init__(self):\n"
                "        enabled_ar_backends = []\n"
                '        logger.info_once(\n            "Using %s all-reduce backends",\n            enabled_ar_backends,\n        )\n'
                "    def all_reduce(self, input_):\n        return input_\n"
                "    def all_gather(self, input_, dim=-1):\n"
                "        if dim == 0 and should_nccl_symm_mem_ag_rs():\n            return input_\n"
                "        return input_\n",
                encoding="utf-8",
            )
            hum_v = root / "humming" / "_version.py"
            hum_v.parent.mkdir(parents=True)
            hum_v.write_text('__version__ = "0.1.20"\n', encoding="utf-8")
            rc, out, _ = self._run(["--json", "--dry-run", "comm", "install", "--engine", "vllm", "--target-dir", str(vllm_dir)])
            self.assertEqual(rc, 0)
            payload = json.loads(out)
            self.assertEqual(payload["status"], "would_patch")
            self.assertIn("0.1.21.post1", payload.get("humming_advisory", ""))

    def test_new_apply_targets_sudo_and_dry_run_and_plan_warning(self):
        for tgt in ("persistence-mode", "shm-hugepages", "pcie-acs", "pcie-relaxed-ordering"):
            rc, out, _ = self._run(["--json", "--sudo-mode", "none", "apply", tgt, "--yes"])
            self.assertEqual(rc, 2)
            self.assertIn("sudo-mode none", json.loads(out)["error"])
            rc2, out2, _ = self._run(["--json", "apply", tgt, "--dry-run"])
            self.assertEqual(rc2, 0)
            self.assertIn(json.loads(out2)["status"], ("dry-run", "skipped_vm"))

        from frieza.cli import _render_plan
        from frieza.ui import UI
        rendered = _render_plan(
            UI(color=False, ascii_only=True),
            {"optimizations": [{"id": "p2p_driver", "title": "BAR1 P2P", "status": "WARNING_SMALL_BAR1_HANG_RISK", "summary": "BAR1 < 24 GiB", "command": "frieza vbios-guide"}]},
        )
        self.assertIn("WARNING: ACTION REQUIRED", rendered)
        self.assertIn("BAR1 < 24 GiB", rendered)

    def test_render_tune_and_bench_new_xids_none_and_p2p(self):
        from frieza.cli import _render_bench_result, _render_tune_result
        from frieza.ui import UI

        ui = UI(color=False, ascii_only=True, width=100)
        dry_t = _render_tune_result(
            ui,
            {
                "status": "dry-run",
                "gpu_ids": [0],
                "p0_active": True,
                "gpc_steps_mhz": [90, 120],
                "mem_steps_mhz": [1200, 1500],
                "duration_per_step_s": 8.0,
                "estimated_total_s": 40.0,
            },
        )
        self.assertIn("TUNE DRY-RUN", dry_t)
        self.assertIn("40.0s", dry_t)

        done_t = _render_tune_result(
            ui,
            {"gpus": {"0": {"best_gpc_mhz": 120, "best_mem_mhz": 1500, "history": []}}},
        )
        self.assertIn("Per-Card Binning Complete", done_t)
        self.assertIn("+120 MHz", done_t)
        self.assertIn("+1500 MHz", done_t)

        fake_bench = {
            "gpus": {
                "0": {"bf16_tflops": 141.0, "fp16_tflops": 142.0, "d2d_gb_s": 941.0, "mid_pstate": "P0", "mid_mem_mhz": 10601, "junc_c": 62.0}
            },
            "pcie_dma": {"h2d_gb_s": 26.0, "d2h_gb_s": 25.8, "bidir_gb_s": 44.5},
            "p2p_pairs": {"0->1": 52.5, "1->0": 52.4},
            "new_xids": None,
        }
        rendered_b = _render_bench_result(ui, fake_bench)
        self.assertIn("P2P matrix (2 directed pair(s)): 52.4-52.5 GB/s", rendered_b)
        self.assertIn("Xid count unavailable", rendered_b)
        self.assertIn("Hardware Benchmark Complete", rendered_b)

        with patch("frieza.cli.run_bench", return_value=fake_bench):
            rc_none, _, _ = self._run(["bench", "--gpus", "0"])
        self.assertEqual(rc_none, 0)

        with patch("frieza.cli.run_bench", return_value=dict(fake_bench, new_xids=2)):
            rc_bad, out_bad, _ = self._run(["bench", "--gpus", "0"])
        self.assertEqual(rc_bad, 1)
        self.assertIn("NEW XIDS DETECTED", out_bad)

    def test_auto_tp_three_gpus_comm_default_and_share_four_file_bundle(self):
        from frieza.cli import build_env_profile, build_parser
        from frieza.share import capture_snapshot, save_snapshot

        ap = build_parser()
        ns = ap.parse_args(["comm", "install"])
        self.assertEqual(ns.engine, "vllm")

        probe3 = {
            "gpus": [{"index": i, "is_3090": True} for i in (0, 1, 2)],
            "topology": {"nvlink_pairs": [], "nvlink_pairs_count": 0, "p2p_ok_3090_pairs": 0, "p2p_total_3090_pairs": 6},
            "p0_profile": {"active": True, "system_active": True},
        }
        env3 = build_env_profile("vllm", probe3, tp=None)
        self.assertEqual(env3["tp"], 2)

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            after_p = root / "after.json"
            snap = capture_snapshot(
                {
                    "gpus": [{"index": 0, "is_3090": True, "bar1_mib": 32768, "core_c": 60, "junc_c": 78.0, "power_limit_w": 310, "pstate": "P0", "mem_mhz": 10601}],
                    "topology": {"nvlink_pairs_count": 0, "p2p_ok_3090_pairs": 0, "p2p_total_3090_pairs": 0},
                    "driver": {"version": "595.112.07"},
                    "distro": {"family": "ubuntu-debian"},
                    "xid_count": 0,
                    "optimizations": [{"id": "p0_unlock", "status": "ALREADY_ACTIVE"}],
                },
                label="after",
            )
            save_snapshot(snap, after_p)
            out_base = root / "bundle"
            with patch("frieza.cli.export_png", return_value=(False, "rasterizer unavailable")):
                rc, out, _ = self._run(["--json", "share", "--after", str(after_p), "--out", str(out_base)])
            self.assertEqual(rc, 0)
            payload = json.loads(out)
            self.assertTrue(Path(payload["svg"]).is_file())
            self.assertTrue(Path(payload["txt"]).is_file())
            self.assertTrue(Path(payload["diff_json"]).is_file())
            self.assertIn("Baseline: stock RTX 3090 reference defaults", Path(payload["txt"]).read_text(encoding="utf-8"))
            self.assertEqual(json.loads(Path(payload["diff_json"]).read_text(encoding="utf-8"))["reference_baseline"], True)


if __name__ == "__main__":
    unittest.main()
