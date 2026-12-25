"""Unit tests for Tier A1 Frieza communicator, verifier, stress, and soak hardening."""
from __future__ import annotations

import ast
from pathlib import Path
import re
import sys
import unittest
from unittest.mock import MagicMock, patch

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
COMM_DIR = SRC_DIR / "frieza/comm"
sys.path.insert(0, str(SRC_DIR))

from frieza.comm import verify_comm
from frieza.soak import _validate_standalone_cycle
from frieza.stress import compare_golden_checksum, run_bench, verify_buffer_copy


class _FakeTensor:
    def __init__(self, values):
        self.values = list(values)

    def double(self):
        return self

    def sum(self):
        return self

    def item(self):
        return float(sum(self.values))

    def view(self, *_args):
        return self


class _FakeTorch:
    @staticmethod
    def equal(a, b) -> bool:
        return a.values == b.values

    @staticmethod
    def isfinite(a):
        import math

        return _FakeBoolArray([math.isfinite(x) for x in a.values])


class _FakeBoolArray:
    def __init__(self, flags):
        self.flags = flags

    def all(self) -> bool:
        return all(self.flags)


def _load_clamp_fn(module_path: Path):
    """Extract and exec only pure-Python _clamp_blocks / MAX_BLOCKS without importing torch."""
    tree = ast.parse(module_path.read_text(encoding="utf-8"), filename=str(module_path))
    wanted = {}
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for tgt in node.targets:
                if isinstance(tgt, ast.Name) and tgt.id == "MAX_BLOCKS":
                    wanted["MAX_BLOCKS"] = ast.literal_eval(node.value)
        elif isinstance(node, ast.FunctionDef) and node.name == "_clamp_blocks":
            mod = ast.Module(body=[node], type_ignores=[])
            ns = dict(wanted)
            exec(compile(mod, str(module_path), "exec"), ns)
            return wanted["MAX_BLOCKS"], ns["_clamp_blocks"]
    raise AssertionError(f"Could not find MAX_BLOCKS/_clamp_blocks in {module_path}")


class TestCommHardeningInvariants(unittest.TestCase):
    MODULES = ("tp4_hierar.py", "pcie_comm.py", "tp2_nvlink.py", "tp_pair_hier.py")

    def test_blocks_clamping_helpers(self):
        expected = {
            "tp4_hierar.py": 128,
            "tp2_nvlink.py": 128,
            "tp_pair_hier.py": 128,
            "pcie_comm.py": 64,
        }
        for name, max_b in expected.items():
            got_max, clamp = _load_clamp_fn(COMM_DIR / name)
            self.assertEqual(got_max, max_b, name)
            self.assertEqual(clamp(0, "TEST", max_b, rank=1), 1, name)
            self.assertEqual(clamp(-9, "TEST", max_b, rank=1), 1, name)
            self.assertEqual(clamp(1, "TEST", max_b, rank=1), 1, name)
            self.assertEqual(clamp(max_b, "TEST", max_b, rank=1), max_b, name)
            self.assertEqual(clamp(max_b + 50, "TEST", max_b, rank=1), max_b, name)

    def test_cuda_error_checks_and_launch_guards(self):
        for name in self.MODULES:
            src = (COMM_DIR / name).read_text(encoding="utf-8")
            self.assertIn("#define FRIEZA_CUDA_CHECK(expr)", src, name)
            self.assertIn("#define FRIEZA_CUDA_CHECK_LAST(label)", src, name)
            self.assertIn("cudaGetLastError()", src, name)
            # Every kernel launch <<<...>>> must reach FRIEZA_CUDA_CHECK_LAST before the next function closes.
            launches = [m.start() for m in re.finditer(r"<<<[^>]+>>>", src)]
            self.assertGreater(len(launches), 0, f"{name} expected at least one kernel launch")
            for pos in launches:
                window = src[pos : pos + 950]
                self.assertIn("FRIEZA_CUDA_CHECK_LAST(", window, f"{name} launch missing error check near offset {pos}")
                chk_idx = window.index("FRIEZA_CUDA_CHECK_LAST(")
                self.assertNotIn("\n}", window[:chk_idx], f"{name} launch left function before FRIEZA_CUDA_CHECK_LAST near offset {pos}")
            # C++ blocks bounds check must exist.
            self.assertIn("blocks >= 1 && blocks <= MAXB", src, name)
            self.assertIn("seq.numel() >= blocks", src, name)

    def test_jitter_compile_gate_and_cache_isolation(self):
        for name in self.MODULES:
            src = (COMM_DIR / name).read_text(encoding="utf-8")
            self.assertIn("#ifdef FRIEZA_TEST_JITTER", src, name)
            self.assertIn("#define FRIEZA_JITTER_SPIN(", src, name)
            self.assertIn("__nanosleep(ns)", src, name)
            self.assertIn("clock64()", src, name)
            self.assertIn('"-DFRIEZA_TEST_JITTER"', src, name)
            self.assertIn('bdir = f"{bdir}_jitter"', src, name)
            self.assertIn("_jitter\" if jitter else", src, name)
            self.assertIn("_MOD_JITTER", src, name)

    def test_pcie_and_tp4_missing_checks_and_boundary_unified(self):
        pcie = (COMM_DIR / "pcie_comm.py").read_text(encoding="utf-8")
        tp4 = (COMM_DIR / "tp4_hierar.py").read_text(encoding="utf-8")
        # pcie_comm checks cap_ag, rem_buf, and out/x non-overlap in AG CE
        self.assertIn("s_len[k] <= cap_ag", pcie)
        self.assertIn("pcie_ar_ce rem_buf too small", pcie)
        self.assertIn("pcie_ag_ce input and output tensors must not overlap", pcie)
        # tp4_hierar checks rem_buf and out/x non-overlap in AG CE
        self.assertIn("hierar4_ce rem_buf too small", tp4)
        self.assertIn("hostag4_ce input and output tensors must not overlap", tp4)
        # Unified ce_min_bytes comparison: strict `>` in both tp4_hierar.py and pcie_comm.py
        self.assertIn("nbytes > self.ce_min_bytes", tp4)
        self.assertNotIn("nbytes >= self.ce_min_bytes", tp4)
        self.assertIn("nbytes > self.ce_min_bytes", pcie)
        self.assertNotIn("nbytes >= self.ce_min_bytes", pcie)

    def test_ipc_cleanup_and_safe_block_caps(self):
        for name in ("tp4_hierar.py", "tp2_nvlink.py", "tp_pair_hier.py"):
            src = (COMM_DIR / name).read_text(encoding="utf-8")
            self.assertIn("cudaIpcCloseMemHandle", src, name)
            self.assertIn("free_ipc_raw", src, name)
            self.assertIn("close_ipc_handle", src, name)
            self.assertIn("def close(self) -> None:", src, name)
            self.assertIn("def __del__(self) -> None:", src, name)
            self.assertIn("safe_blocks_cap", src, name)
        pcie = (COMM_DIR / "pcie_comm.py").read_text(encoding="utf-8")
        self.assertIn("def close(self) -> None:", pcie)
        self.assertIn("self.ptr_ar_sm = self.ptr_ag_sm = 0", pcie)


class TestStressAndSoakSDC(unittest.TestCase):
    def test_verify_buffer_copy_catches_tail_bit_flip(self):
        ft = _FakeTorch()
        a = _FakeTensor([float(i) for i in range(64)])
        b_ok = _FakeTensor([float(i) for i in range(64)])
        ok, chk, err = verify_buffer_copy(ft, a, b_ok)
        self.assertTrue(ok)
        self.assertIsNone(err)
        self.assertEqual(chk, sum(float(i) for i in range(64)))

        # Flip only the very last element (missed by old [:1048576] prefix sum!).
        b_bad = _FakeTensor([float(i) for i in range(64)])
        b_bad.values[-1] += 1.0
        ok2, _chk2, err2 = verify_buffer_copy(ft, a, b_bad)
        self.assertFalse(ok2)
        self.assertIn("mismatch", err2 or "")

        # NaN fails closed even when equal comparison somehow passes.
        b_nan = _FakeTensor([float("nan")])
        ok3, _chk3, err3 = verify_buffer_copy(ft, b_nan, b_nan)
        self.assertFalse(ok3)
        self.assertIn("Non-finite", err3 or "")

    def test_compare_golden_checksum(self):
        ok, err = compare_golden_checksum(1234.5, 1234.5, label="compute checksum")
        self.assertTrue(ok)
        self.assertIsNone(err)

        ok_bad, err_bad = compare_golden_checksum(1234.5, 1239.0, label="compute checksum")
        self.assertFalse(ok_bad)
        self.assertIn("mismatch", err_bad or "")

        ok_nan, err_nan = compare_golden_checksum(float("nan"), 1234.5, label="compute checksum")
        self.assertFalse(ok_nan)
        self.assertIn("Non-finite", err_nan or "")

    def test_run_bench_rejects_busy_gpu(self):
        fake_torch = MagicMock()
        fake_torch.cuda.is_available.return_value = True
        busy_rows = [{"index": 0, "compute_apps": [{"name": "vllm", "pid": 4242}]}]
        with (
            patch("frieza.stress._require_torch", return_value=fake_torch),
            patch("frieza.stress.map_nvml_to_torch_devices", return_value=[(0, 0)]),
            patch("frieza.stress.query_gpus", return_value=(busy_rows, {})) as mock_q,
        ):
            with self.assertRaises(RuntimeError) as ctx:
                run_bench((0,))
        self.assertIn("busy", str(ctx.exception))
        mock_q.assert_called_once_with(gpu_filter={0}, include_apps=True)

    def test_soak_standalone_cycle_catches_sdc(self):
        ft = _FakeTorch()
        a = _FakeTensor([1.0, 2.0, 3.0])
        b = _FakeTensor([1.0, 2.0, 3.0])
        gemm_ref = _FakeTensor([4.0, 5.0])
        gemm_out = _FakeTensor([4.0, 5.0])
        gather_out = _FakeTensor([6.0, 7.0])
        gather_ref = _FakeTensor([8.0, 9.0])
        bank = {0: _FakeTensor([8.0, 9.0])}
        ref_idx = _FakeTensor([0])

        class _FakeBank:
            def __init__(self, t):
                self.t = t

            def __getitem__(self, _idx):
                return self.t

        class _FakeIdx:
            def view(self, *_args):
                return 0

        self.assertIsNone(
            _validate_standalone_cycle(ft, a, b, gemm_out, gemm_ref, gather_out, _FakeBank(gather_ref), _FakeIdx(), gather_ref, 1)
        )
        # Copy mismatch caught
        b_bad = _FakeTensor([1.0, 2.0, 99.0])
        self.assertIn(
            "copy mismatch",
            _validate_standalone_cycle(ft, a, b_bad, gemm_out, gemm_ref, gather_out, _FakeBank(gather_ref), _FakeIdx(), gather_ref, 2) or "",
        )
        # GEMM NaN caught
        g_nan = _FakeTensor([4.0, float("nan")])
        self.assertIn(
            "non-finite GEMM",
            _validate_standalone_cycle(ft, a, b, g_nan, gemm_ref, gather_out, _FakeBank(gather_ref), _FakeIdx(), gather_ref, 3) or "",
        )
        # GEMM silent drift caught
        g_drift = _FakeTensor([4.0, 5.5])
        self.assertIn(
            "GEMM silent data corruption",
            _validate_standalone_cycle(ft, a, b, g_drift, gemm_ref, gather_out, _FakeBank(gather_ref), _FakeIdx(), gather_ref, 4) or "",
        )
        # Gather NaN caught
        k_nan = _FakeTensor([float("inf"), 7.0])
        self.assertIn(
            "non-finite sparse-gather",
            _validate_standalone_cycle(ft, a, b, gemm_out, gemm_ref, k_nan, _FakeBank(gather_ref), _FakeIdx(), gather_ref, 5) or "",
        )
        # Bank silent corruption caught
        bank_bad = _FakeBank(_FakeTensor([8.0, 9.25]))
        self.assertIn(
            "bank corruption",
            _validate_standalone_cycle(ft, a, b, gemm_out, gemm_ref, gather_out, bank_bad, _FakeIdx(), gather_ref, 6) or "",
        )


class TestVerifyCommCLI(unittest.TestCase):
    def test_parser_flags_and_modes(self):
        p = verify_comm.build_parser()
        args = p.parse_args(["--mode", "tp4", "--tp4-shm", "--jitter", "--graph-replays", "1000", "--verify-iters", "50"])
        self.assertEqual(args.mode, "tp4")
        self.assertTrue(args.tp4_shm)
        self.assertTrue(args.jitter)
        self.assertEqual(args.graph_replays, 1000)
        self.assertEqual(args.verify_iters, 50)
        self.assertEqual(verify_comm._effective_verify_iters(args), 50)

        args_default = p.parse_args(["--mode", "tp8"])
        self.assertEqual(args_default.mode, "tp8")
        self.assertEqual(args_default.graph_replays, 200)
        self.assertEqual(verify_comm._effective_verify_iters(args_default), 20)

        args_jit = p.parse_args(["--mode", "tp2-pcie", "--jitter"])
        self.assertEqual(verify_comm._effective_verify_iters(args_jit), 100)

    def test_boundary_sizes_are_aligned_and_cover_edges(self):
        names = {name for name, _ in verify_comm.BOUNDARY_AR_BYTES}
        for req in ("16B", "32B", "48B", "262128B", "262144B", "262160B", "512KB-16B", "512KB+16B", "4MB-16B", "4MB+16B", "20MB-16B", "20MB+16B", "40MB"):
            self.assertIn(req, names)
        for name, nbytes in verify_comm.BOUNDARY_AR_BYTES:
            self.assertGreater(nbytes, 0, name)
            self.assertEqual(nbytes % 16, 0, f"{name} ({nbytes}) must be 16-byte aligned")


class TestAudit29Fixes(unittest.TestCase):
    def test_patcher_revert_after_upgrade_never_overwrites(self):
        import tempfile
        from frieza.comm.patch_sglang import patch_sglang
        from frieza.comm.patch_vllm import LEGACY_MARKER, patch_vllm

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            # vLLM upgraded over patched file leaving stale .frieza_comm_orig + module
            cc = root / "distributed/device_communicators/cuda_communicator.py"
            cc.parent.mkdir(parents=True)
            upgraded_vllm = "class CudaCommunicator:\n    # upgraded vLLM 9.9\n    pass\n"
            cc.write_text(upgraded_vllm, encoding="utf-8")
            bak = cc.parent / "cuda_communicator.py.frieza_comm_orig"
            bak.write_text("OLD STALE FILE\n", encoding="utf-8")
            (cc.parent / "tp4_hierar.py").write_text("# stale\n", encoding="utf-8")
            res = patch_vllm(root, revert=True)
            self.assertEqual(res["status"], "cleaned_stale_backup")
            self.assertEqual(cc.read_text(encoding="utf-8"), upgraded_vllm)
            self.assertFalse(bak.exists())
            self.assertFalse((cc.parent / "tp4_hierar.py").exists())

            # Legacy marker blocks stacking
            cc.write_text(f"class CudaCommunicator:\n    {LEGACY_MARKER}\n    pass\n", encoding="utf-8")
            with self.assertRaises(RuntimeError) as ctx:
                patch_vllm(root)
            self.assertIn(LEGACY_MARKER, str(ctx.exception))

            # SGLang upgraded over patched file leaving stale .frieza_comm_orig + module
            ps = root / "srt/distributed/parallel_state.py"
            ps.parent.mkdir(parents=True)
            (ps.parent / "device_communicators").mkdir(parents=True)
            upgraded_sg = "class GroupCoordinator:\n    # upgraded SGLang 9.9\n    pass\n"
            ps.write_text(upgraded_sg, encoding="utf-8")
            sbak = ps.parent / "parallel_state.py.frieza_comm_orig"
            sbak.write_text("OLD STALE SG\n", encoding="utf-8")
            (ps.parent / "device_communicators/tp4_hierar.py").write_text("# stale\n", encoding="utf-8")
            sres = patch_sglang(root, revert=True)
            self.assertEqual(sres["status"], "cleaned_stale_backup")
            self.assertEqual(ps.read_text(encoding="utf-8"), upgraded_sg)
            self.assertFalse(sbak.exists())
            self.assertFalse((ps.parent / "device_communicators/tp4_hierar.py").exists())

    def test_patch_vllm_ep_etp_and_group_safe_cache(self):
        import tempfile
        from frieza.comm.patch_vllm import patch_vllm

        fake_vllm = (
            "class CudaCommunicator:\n"
            "    def __init__(self):\n"
            "        enabled_ar_backends = []\n"
            "        logger.info_once(\n"
            '            "Using %s all-reduce backends",\n'
            "            enabled_ar_backends,\n"
            "        )\n"
            "    def all_reduce(self, input_):\n"
            "        return input_\n"
            "    def all_gather(self, input_, dim=-1):\n"
            "        if dim == 0 and should_nccl_symm_mem_ag_rs():\n"
            "            return input_\n"
            "        return input_\n"
        )
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cc = root / "distributed/device_communicators/cuda_communicator.py"
            cc.parent.mkdir(parents=True)
            cc.write_text(fake_vllm, encoding="utf-8")
            patch_vllm(root)
            patched = cc.read_text(encoding="utf-8")
            self.assertIn('.startswith(("tp", "ep", "etp"))', patched)
            self.assertIn("_FRIEZA_TP4_CACHE", patched)
            self.assertIn("get_process_group_ranks", patched)
            self.assertIn("(_frz_dev_idx, self.world_size, _frz_rank, _frz_grp_ranks)", patched)

    def test_env_profile_sglang_tp2_and_full_p2p_gating(self):
        from frieza.cli import build_env_profile

        probe_2x_nvl = {
            "gpus": [{"index": 0, "is_3090": True}, {"index": 1, "is_3090": True}],
            "topology": {"nvlink_pairs": [[0, 1]], "nvlink_pairs_count": 1, "p2p_ok_3090_pairs": 2, "p2p_total_3090_pairs": 2},
            "p0_profile": {"active": True},
        }
        sg2 = build_env_profile("sglang", probe_2x_nvl, tp=2, gpus=(0, 1))
        self.assertNotIn("SGLANG_TP2_NVLINK", sg2["env"])
        self.assertTrue(any("CustomAR" in n for n in sg2["notes"]))

        vl2 = build_env_profile("vllm", probe_2x_nvl, tp=2, gpus=(0, 1))
        self.assertEqual(vl2["env"].get("VLLM_TP2_NVLINK"), "1")

        probe_full_p2p_no_nvl = {
            "gpus": [{"index": i, "is_3090": True} for i in range(4)],
            "topology": {"nvlink_pairs": [], "nvlink_pairs_count": 0, "p2p_ok_3090_pairs": 12, "p2p_total_3090_pairs": 12},
            "p0_profile": {"active": True},
        }
        vl4 = build_env_profile("vllm", probe_full_p2p_no_nvl, tp=4)
        sg4 = build_env_profile("sglang", probe_full_p2p_no_nvl, tp=4)
        self.assertNotIn("VLLM_PCIE_COMM", vl4["env"])
        self.assertNotIn("SGLANG_PCIE_COMM", sg4["env"])
        self.assertNotIn("VLLM_FORCE_CUSTOM_ALL_REDUCE", vl4["env"])

    def test_tune_lower_ladder_and_one_step_backoff(self):
        import tempfile
        from frieza.stress import _step_backoff, run_tune

        self.assertEqual(_step_backoff([]), 0)
        self.assertEqual(_step_backoff([800]), 0)
        self.assertEqual(_step_backoff([800, 1000]), 800)
        self.assertEqual(_step_backoff([800, 1000, 1200, 1500]), 1200)

        dry_p0 = run_tune((0,), p0_active=True, duration_per_step=1.0, dry_run=True)
        self.assertEqual(dry_p0["gpc_steps_mhz"], [60, 90, 120, 150])
        self.assertEqual(dry_p0["mem_steps_mhz"], [800, 1000, 1200, 1500, 1700])
        dry_p2 = run_tune((0,), p0_active=False, duration_per_step=1.0, dry_run=True)
        self.assertEqual(dry_p2["mem_steps_mhz"], [1300, 1500, 1700, 2000, 2200])

        # Simulate GPU passing +60/+90 GPC (failing +120) and +800/+1000/+1200 mem (failing +1500).
        def fake_stress(gpus, mode="combined", duration=1.0, golden_by_gpu=None):
            if mode == "compute":
                ok = fake_nvml.cur_gpc <= 90
                return {"ok": ok, "gpus": {"0": {"checksum": 10.0, "att_checksum": 20.0}}}
            ok = fake_nvml.cur_mem <= 1200
            return {"ok": ok, "gpus": {"0": {"median_gb_s": 940.0 + fake_nvml.cur_mem * 0.01, "iqr_spread_pct": 0.4, "checksum": 30.0, "gather_checksum": 40.0}}}

        fake_nvml = MagicMock()
        fake_nvml.cur_gpc = 0
        fake_nvml.cur_mem = 0
        fake_nvml.read_offsets.return_value = (0, 0, 310)
        fake_nvml.read_pcie_replay_counter.return_value = 0

        def fake_set(_g, goff, moff, pstate=0):
            fake_nvml.cur_gpc = goff
            fake_nvml.cur_mem = moff

        fake_nvml.set_offsets.side_effect = fake_set
        idle_rows = [{"index": 0, "name": "NVIDIA GeForce RTX 3090", "pci_bus_id": "0000:01:00.0", "pci_id": "10de:2204", "needs_reset": False, "core_c": 40, "junc_c": 50.0, "compute_apps": []}]
        with tempfile.TemporaryDirectory() as td:
            with (
                patch("frieza.stress.is_root", return_value=True),
                patch("frieza.stress._require_torch", return_value=MagicMock()),
                patch("frieza.stress.query_gpus", return_value=(idle_rows, {})),
                patch("frieza.stress.read_xid_count", return_value=0),
                patch("frieza.stress.map_nvml_to_torch_devices", return_value=[(0, 0)]),
                patch("frieza.stress.NVMLClient", return_value=fake_nvml),
                patch("frieza.stress.run_stress", side_effect=fake_stress),
                patch("frieza.stress.resolve_user_home", return_value=Path(td)),
                patch("subprocess.run", return_value=MagicMock(returncode=0)),
            ):
                rep = run_tune((0,), p0_active=True, duration_per_step=1.0, dry_run=False)
        g0 = rep["gpus"]["0"]
        self.assertEqual(g0["max_passed_gpc_mhz"], 90)
        self.assertEqual(g0["recommended_gpc_mhz"], 60)
        self.assertEqual(g0["best_gpc_mhz"], 60)
        self.assertEqual(g0["max_passed_mem_mhz"], 1200)
        self.assertEqual(g0["recommended_mem_mhz"], 1000)
        self.assertEqual(g0["best_mem_mhz"], 1000)

    def test_soak_receipt_enforces_pl_and_cap_with_legacy_compat(self):
        import json
        import tempfile
        from frieza.profiles import has_valid_soak_receipt
        from frieza.soak import _compute_group_clock_skew

        skew = _compute_group_clock_skew({"1": {"busy_med_sm_mhz": 1605.0}, "6": {"busy_med_sm_mhz": 1275.0}})
        assert skew is not None
        self.assertEqual(skew["slowest_gpu"], "6")
        self.assertEqual(skew["fastest_gpu"], "1")
        self.assertEqual(skew["skew_mhz"], 330.0)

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
                        "applied_offsets": {"0": {"gpc_mhz": 120, "mem_mhz": 1500, "pl_w": 280, "cap_mhz": 1830}},
                    }
                ),
                encoding="utf-8",
            )
            self.assertTrue(has_valid_soak_receipt(rp, target_gpus=(0,), p0_active=True, expected_pls={0: 280}, expected_caps={0: 1830})[0])
            self.assertFalse(has_valid_soak_receipt(rp, target_gpus=(0,), p0_active=True, expected_pls={0: 310})[0])
            self.assertFalse(has_valid_soak_receipt(rp, target_gpus=(0,), p0_active=True, expected_caps={0: 1950})[0])
            self.assertFalse(has_valid_soak_receipt(rp, target_gpus=(0,), p0_active=True, expected_caps={0: 0})[0])

            # Legacy receipt lacking cap_mhz passes <= 1950 and fails > 1950 or unlocked (0).
            rp.write_text(
                json.dumps(
                    {
                        "passed": True,
                        "duration_s": 1805.0,
                        "new_xids": 0,
                        "xid_verified": True,
                        "target_gpus": [0],
                        "p0_active": True,
                        "applied_offsets": {"0": {"gpc_mhz": 120, "mem_mhz": 1500, "pl_w": 310}},
                    }
                ),
                encoding="utf-8",
            )
            self.assertTrue(has_valid_soak_receipt(rp, target_gpus=(0,), p0_active=True, expected_caps={0: 1950})[0])
            self.assertFalse(has_valid_soak_receipt(rp, target_gpus=(0,), p0_active=True, expected_caps={0: 1980})[0])
            self.assertFalse(has_valid_soak_receipt(rp, target_gpus=(0,), p0_active=True, expected_caps={0: 0})[0])

    def test_aspm_policy_performance_and_relaxed_ordering_warnings(self):
        from frieza.probe import audit_host_env, build_eligibility_matrix
        from frieza.unlocks import apply_pcie_relaxed_ordering, plan_or_apply_kernel_flags

        with (
            patch("frieza.unlocks.run_probe", return_value={"gpus": [{"is_3090": True}], "boot": {"cmdline": ""}}),
            patch("frieza.unlocks.revert_kernel_params", return_value={"status": "dry-run"}) as mock_rev,
        ):
            res_add = plan_or_apply_kernel_flags(dry_run=True, revert=False)
            self.assertIn("pcie_aspm.policy=performance", res_add["params"])
            self.assertNotIn("pcie_aspm=off", res_add["params"])
            plan_or_apply_kernel_flags(dry_run=True, revert=True)
            rev_params = mock_rev.call_args[0][1]
            self.assertIn("pcie_aspm.policy=performance", rev_params)
            self.assertIn("pcie_aspm=off", rev_params)

        ro = apply_pcie_relaxed_ordering(dry_run=True)
        self.assertTrue(any("BAR1-P2P" in n for n in ro["notes"]))

        gpus = [
            {"index": 0, "is_3090": True, "pci_bus_id": "0000:01:00.0", "persistence_mode": "Enabled", "pcie_replay_counter": 0},
            {"index": 1, "is_3090": True, "pci_bus_id": "0000:62:00.0", "persistence_mode": "Enabled", "pcie_replay_counter": 33402},
        ]
        with patch("frieza.probe._read_text", side_effect=lambda p: "pcie_aspm=off" if str(p) == "/proc/cmdline" else ("1" if "RelaxedOrdering" in str(p) else "")):
            ha = audit_host_env(gpus, env={}, mounts_text="", persistenced_args="", numa_balancing_text="0", memlock_kib="unlimited", memlock_configured=True)
        self.assertTrue(any("33402" in w for w in ha["warnings"]))
        self.assertTrue(any("RelaxedOrdering" in w for w in ha["warnings"]))
        self.assertTrue(any("pcie_aspm.policy=performance" in n for n in ha["notes"]))

        opts_perf = build_eligibility_matrix(
            [{"index": 0, "is_3090": True, "bar1_mib": 32768}],
            {"nvlink_pairs_count": 0, "p2p_ok_3090_pairs": 0, "p2p_total_3090_pairs": 0},
            driver={"version": "595.112.07"},
            p0={"active": True},
            gpu_unlock={"loaded": True},
            cpu={"governor": "performance", "epp": "performance"},
            boot={"has_iommu_pt": True, "has_pcie_aspm_perf": True, "has_pcie_aspm_off": False, "has_pci_realloc": False, "uefi": True},
        )
        k_perf = next(o for o in opts_perf if o["id"] == "kernel_flags")
        self.assertEqual(k_perf["status"], "ALREADY_ACTIVE")
        self.assertIn("pcie_aspm.policy=performance", k_perf["summary"])

    def test_item21_item26_and_readme_tightening(self):
        tp4 = (COMM_DIR / "tp4_hierar.py").read_text(encoding="utf-8")
        pcie = (COMM_DIR / "pcie_comm.py").read_text(encoding="utf-8")
        vc = (COMM_DIR / "verify_comm.py").read_text(encoding="utf-8")
        readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
        self.assertIn("rem_err", tp4)
        self.assertIn("buf_err", tp4)
        self.assertIn("buf_err", pcie)
        self.assertIn("_check_tp4_h5120_ce_interleaved", vc)
        self.assertIn("327680B_H5120", vc)
        self.assertIn("512KB_H5120", vc)
        self.assertIn("4MB_H5120", vc)
        self.assertIn('os.environ["VLLM_TP4_AG_FORCE"] = "1"', vc)
        self.assertNotIn("beats stock NCCL on both decode and prefill", readme)
        self.assertIn("+0.34%", readme)
        self.assertIn("SGLANG_TP2_NVLINK", readme)


def _load_tp4_helpers(module_path: Path):
    """Extract pure-Python helpers from tp4_hierar.py without importing torch."""
    import os as _os

    tree = ast.parse(module_path.read_text(encoding="utf-8"), filename=str(module_path))
    wanted_names = {"MAX_BLOCKS", "DEFAULT_BAR1_MAX_MB", "MAX_BAR1_MAX_MB"}
    wanted_funcs = {"_select_b1_sm_blocks", "_resolve_bar1_max_bytes"}
    ns: dict = {"os": _os}
    body = []
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for tgt in node.targets:
                if isinstance(tgt, ast.Name) and tgt.id in wanted_names:
                    body.append(node)
                    break
        elif isinstance(node, ast.FunctionDef) and node.name in wanted_funcs:
            body.append(node)
    exec(compile(ast.Module(body=body, type_ignores=[]), str(module_path), "exec"), ns)
    return ns


class TestV015Integration(unittest.TestCase):
    def test_adaptive_b1_sm_blocks_and_override(self):
        ns = _load_tp4_helpers(COMM_DIR / "tp4_hierar.py")
        sel = ns["_select_b1_sm_blocks"]
        # Proven adaptive tiers
        for sz in (32, 4096, 16 * 1024):
            self.assertEqual(sel(sz), 1, sz)
        for sz in (16 * 1024 + 16, 32 * 1024, 36864, 48 * 1024):
            self.assertEqual(sel(sz), 2, sz)
        for sz in (48 * 1024 + 16, 64 * 1024, 73728, 96 * 1024):
            self.assertEqual(sel(sz), 4, sz)
        for sz in (96 * 1024 + 16, 128 * 1024, 256 * 1024, 512 * 1024):
            self.assertEqual(sel(sz), 8, sz)
        # Explicit override clamps to [1, MAX_BLOCKS]
        self.assertEqual(sel(4096, override=6), 6)
        self.assertEqual(sel(4096, override=0), 1)
        self.assertEqual(sel(4096, override=200), 128)
        # safe_cap bounds adaptive default when unset
        self.assertEqual(sel(256 * 1024, override=None, safe_cap=4), 4)

    def test_bar1_max_bytes_default_12mib_and_overrides(self):
        ns = _load_tp4_helpers(COMM_DIR / "tp4_hierar.py")
        res = ns["_resolve_bar1_max_bytes"]
        mib = 1024 * 1024
        self.assertEqual(ns["DEFAULT_BAR1_MAX_MB"], 12)
        self.assertEqual(ns["MAX_BAR1_MAX_MB"], 20)
        self.assertEqual(res({}), 12 * mib)
        self.assertEqual(res({"VLLM_TP4_BAR1_MAX_MB": "8"}), 8 * mib)
        self.assertEqual(res({"SGLANG_TP4_BAR1_MAX_MB": "16"}), 16 * mib)
        self.assertEqual(res({"VLLM_TP4_BAR1_MAX_MB": "32"}), 20 * mib)
        self.assertEqual(res({"VLLM_TP4_BAR1_MAX_MB": "-4"}), 0)
        self.assertEqual(res({"VLLM_TP4_BAR1_MAX_MB": "0"}), 0)
        self.assertEqual(res({"VLLM_TP4_BAR1_MAX_BYTES": str(10 * mib)}), 10 * mib)
        self.assertEqual(res({"VLLM_TP4_BAR1_MAX_MB": "6", "VLLM_TP4_BAR1_MAX_BYTES": str(16 * mib)}), 6 * mib)

    def test_ag4_hier_bar1_source_guards_and_isolated_buckets(self):
        tp4 = (COMM_DIR / "tp4_hierar.py").read_text(encoding="utf-8")
        # Kernel + wrapper + jitter + alignment + non-overlap + cleanup
        self.assertIn("__global__ void ag4_hier_bar1_kernel(", tp4)
        self.assertIn("void run_ag4_hier_bar1(", tp4)
        self.assertIn('"run_ag4_hier_bar1"', tp4)
        self.assertIn("ag4_hier_bar1 input and output pointers must be 16-byte aligned", tp4)
        self.assertIn("ag4_hier_bar1 input and output tensors must not overlap", tp4)
        self.assertIn('FRIEZA_CUDA_CHECK_LAST("ag4_hier_bar1_kernel")', tp4)
        self.assertIn("VLLM_TP4_AG_BAR1", tp4)
        self.assertIn("SGLANG_TP4_AG_BAR1", tp4)
        self.assertIn("VLLM_TP4_BLOCKS_B1_AG", tp4)
        self.assertIn("self.seq_b1_ag = torch.zeros(128", tp4)
        self.assertIn("self.my_b1_ag = self.pr_b1_ag = self.rm_b1_ag = 0", tp4)
        self.assertIn("(x.data_ptr() & 15) != 0", tp4)
        self.assertIn("VLLM_TP4_AG_BAR1_MIN_BYTES", tp4)
        self.assertIn("SGLANG_TP4_AG_BAR1_MIN_BYTES", tp4)
        self.assertIn("return self.ag_bar1_min_bytes <= nbytes <= self.b1_ag_cap", tp4)
        # Isolated per-bucket slices for adaptive small-message blocks
        for tag in ("16k", "48k", "96k", "sm", "512k"):
            self.assertIn(f"self.seq_b1_{tag} = torch.zeros(128", tp4)
            self.assertIn(f"self.my_b1_{tag}, self.pr_b1_{tag}, self.rm_b1_{tag}", tp4)
        self.assertIn("self.blocks_b1_16k = _select_b1_sm_blocks(", tp4)
        self.assertIn("self.blocks_b1_512k = _select_b1_sm_blocks(", tp4)
        self.assertIn("VLLM_TP4_BLOCKS_B1_SM", tp4)
        self.assertIn("SGLANG_TP4_BLOCKS_B1_SM", tp4)
        # Isolated GPU IPC slice for hier_sm fallback (never aliases run_hierar4_ce my_ipc_ce)
        self.assertIn("self.my_ipc_hier_sm, self.pr_ipc_hier_sm = my_base + off", tp4)
        self.assertIn("x, out, self.my_ipc_hier_sm, self.pr_ipc_hier_sm, self.ptr_hier_sm", tp4)
        self.assertIn("SHM/CE TP4 AllReduce > max_small_bytes is ineligible during CUDA graph capture", tp4)
        # Verify ag4_hier_bar1_kernel itself has jitter spin sites
        k_start = tp4.index("__global__ void ag4_hier_bar1_kernel(")
        k_end = tp4.index("void run_ag4_hier_bar1(")
        k_body = tp4[k_start:k_end]
        self.assertGreaterEqual(k_body.count("FRIEZA_JITTER_SPIN("), 6)

    def test_verify_comm_covers_adaptive_b1_sm_and_ag4_bar1(self):
        vc = (COMM_DIR / "verify_comm.py").read_text(encoding="utf-8")
        for lbl in ("16KB", "16KB+16B", "48KB", "48KB+16B", "96KB", "96KB+16B", "12MB-16B", "12MB", "12MB+16B"):
            self.assertIn(f'"{lbl}"', vc)
        for ar_lbl in ("TP4 4KB b1_16k", "TP4 16KB b1_16k", "TP4 32KB b1_48k", "TP4 64KB b1_96k", "TP4 128KB b1_sm", "TP4 4MB b1_md", "TP4 12MB b1_lg"):
            self.assertIn(ar_lbl, vc)
        for ag_lbl in ("995KB_bf16", "1.99MB_fp32", "3.98MB_bf16", "7.96MB_fp32"):
            self.assertIn(ag_lbl, vc)
        self.assertIn("run_ag4_hier_bar1", vc)
        self.assertIn("tp4 ag4_hier_bar1 misaligned input pointer", vc)
        self.assertIn("skipped (ineligible during CUDA graph capture)", vc)

    def test_python_m_frieza_entrypoint(self):
        import os
        import subprocess

        env = dict(os.environ)
        env["PYTHONPATH"] = str(SRC_DIR)
        r = subprocess.run(
            [sys.executable, "-m", "frieza", "--version"],
            capture_output=True,
            text=True,
            env=env,
            timeout=10,
            check=False,
        )
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("0.2.0", r.stdout)

    def test_cli_safe_unbinned_default_and_explicit_mem_override(self):
        import io
        import json
        from contextlib import redirect_stdout
        from frieza.cli import main as cli_main

        fake_st = {
            "p0_active": True,
            "main_total_w": 0.0,
            "worker_total_w": 0.0,
            "total_w": 0.0,
            "gpus": [{"index": 0, "name": "NVIDIA GeForce RTX 3090", "needs_reset": False, "core_c": 40, "junc_c": 50.0, "compute_apps": []}],
            "advisories": [],
        }
        with (
            patch("frieza.cli.detect_p0_active", return_value=True),
            patch("frieza.cli.collect_profile_status", return_value=fake_st),
        ):
            buf_def = io.StringIO()
            with redirect_stdout(buf_def):
                rc = cli_main(["--json", "--dry-run", "profile", "balanced", "--gpus", "0"])
            self.assertEqual(rc, 0)
            p_def = json.loads(buf_def.getvalue())
            self.assertTrue(any("MEM=+1000 MHz" in n for n in p_def["notes"]))
            self.assertTrue(any("safe unbinned memory offset +1000 MHz" in n for n in p_def["notes"]))

            buf_ov = io.StringIO()
            with redirect_stdout(buf_ov):
                rc2 = cli_main(["--json", "--dry-run", "profile", "balanced", "--gpus", "0", "--mem", "1700"])
            self.assertEqual(rc2, 0)
            p_ov = json.loads(buf_ov.getvalue())
            self.assertTrue(any("MEM=+1700 MHz" in n for n in p_ov["notes"]))
            self.assertFalse(any("safe unbinned memory offset" in n for n in p_ov["notes"]))

        # P2 mode defaults to +1500 MHz
        with (
            patch("frieza.cli.detect_p0_active", return_value=False),
            patch("frieza.cli.collect_profile_status", return_value=dict(fake_st, p0_active=False)),
        ):
            buf_p2 = io.StringIO()
            with redirect_stdout(buf_p2):
                rc3 = cli_main(["--json", "--dry-run", "profile", "eco", "--gpus", "0"])
            self.assertEqual(rc3, 0)
            p_p2 = json.loads(buf_p2.getvalue())
            self.assertTrue(any("MEM=+1500 MHz" in n for n in p_p2["notes"]))
            self.assertTrue(any("safe unbinned memory offset +1500 MHz" in n for n in p_p2["notes"]))

    def test_version_020_consistency(self):
        from frieza import __version__

        self.assertEqual(__version__, "0.2.0")
        self.assertIn('version = "0.2.0"', (REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
        self.assertIn('"frieza 0.2.0"', (REPO_ROOT / "packaging/frieza.1").read_text(encoding="utf-8"))
        self.assertIn('version = "0.2.0"', (REPO_ROOT / "flake.nix").read_text(encoding="utf-8"))
        self.assertIn("pkgver=0.2.0", (REPO_ROOT / "packaging/aur/PKGBUILD").read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
