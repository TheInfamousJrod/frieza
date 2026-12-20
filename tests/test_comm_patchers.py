"""Unit tests for vLLM and SGLang reversible fail-closed communicator patchers."""
from __future__ import annotations

from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from frieza.comm.patch_sglang import patch_sglang
from frieza.comm.patch_vllm import patch_vllm

FAKE_VLLM = """class CudaCommunicator:
    def __init__(self):
        enabled_ar_backends = []
        logger.info_once(
            "Using %s all-reduce backends",
            enabled_ar_backends,
        )

    def all_reduce(self, input_):
        return input_

    def all_gather(self, input_, dim=-1):
        if dim == 0 and should_nccl_symm_mem_ag_rs():
            return input_
        return input_
"""

FAKE_SGLANG = """class GroupCoordinator:
    def __init__(self, group_name="tp"):
        self.ca_comm = None
        self.pcie_ipc_comm: Optional[Any] = None

    def all_reduce(self, input_):
        if torch.compiler.is_compiling():
            if (
                self.ca_comm is None
                and self.qr_comm is None
                and self.pymscclpp_comm is None
                and self.torch_symm_mem_comm is None
                and pynccl_comm is None
            ):
                return input_
        return input_

    def _resolve_outplace_all_reduce_method(self, input_, should_use_pymscclpp_allreduce=None):
        if (
            self.ca_comm is not None
            and not self.ca_comm.disabled
            and not should_use_pymscclpp_allreduce
            and self.ca_comm.should_custom_ar(input_)
        ):
            return "ca"
        return None

    def _all_reduce_out_place(self, input_, outplace_all_reduce_method):
        assert any([qr_comm, ca_comm, pymscclpp_comm, torch_symm_mem_comm, pynccl_comm])
        return input_

    def _all_gather_into_tensor(self, output: torch.Tensor, input: torch.Tensor):
        return None
"""


class TestCommPatchers(unittest.TestCase):
    def test_vllm_patch_idempotent_and_revert(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cc = root / "distributed/device_communicators/cuda_communicator.py"
            cc.parent.mkdir(parents=True)
            cc.write_text(FAKE_VLLM, encoding="utf-8")
            r1 = patch_vllm(root)
            self.assertEqual(r1["status"], "patched")
            patched = cc.read_text(encoding="utf-8")
            self.assertIn("VLLM_TP4_HIERAR", patched)
            self.assertIn('VLLM_TP{self.world_size}_HIERAR', patched)
            self.assertIn("VLLM_PCIE_COMM", patched)
            self.assertTrue((cc.parent / "pcie_comm.py").exists())
            self.assertTrue((cc.parent / "tp_pair_hier.py").exists())
            patch_vllm(root)
            self.assertEqual(cc.read_text(encoding="utf-8"), patched)
            r2 = patch_vllm(root, revert=True)
            self.assertEqual(r2["status"], "reverted")
            self.assertEqual(cc.read_text(encoding="utf-8"), FAKE_VLLM)
            self.assertFalse((cc.parent / "pcie_comm.py").exists())
            self.assertFalse((cc.parent / "tp_pair_hier.py").exists())

    def test_sglang_patch_idempotent_and_revert(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            ps = root / "srt/distributed/parallel_state.py"
            ps.parent.mkdir(parents=True)
            ps.write_text(FAKE_SGLANG, encoding="utf-8")
            r1 = patch_sglang(root)
            self.assertEqual(r1["status"], "patched")
            patched = ps.read_text(encoding="utf-8")
            self.assertIn("SGLANG_TP4_HIERAR", patched)
            self.assertIn('SGLANG_TP{self.world_size}_HIERAR', patched)
            self.assertIn("SGLANG_PCIE_COMM", patched)
            self.assertIn('return "frieza_pair"', patched)
            self.assertIn("all_gather(input, out=output)", patched)
            # Confirm outplace handler executes BEFORE assert any([...])
            self.assertLess(patched.index('if outplace_all_reduce_method == "frieza_pair":'), patched.index("assert any([qr_comm"))
            self.assertIn('and getattr(self, "frieza_comm", None) is None', patched)
            self.assertTrue((ps.parent / "device_communicators/tp4_hierar.py").exists())
            self.assertTrue((ps.parent / "device_communicators/tp_pair_hier.py").exists())
            patch_sglang(root)
            self.assertEqual(ps.read_text(encoding="utf-8"), patched)
            patch_sglang(root, revert=True)
            self.assertEqual(ps.read_text(encoding="utf-8"), FAKE_SGLANG)
            self.assertFalse((ps.parent / "device_communicators/tp4_hierar.py").exists())
            self.assertFalse((ps.parent / "device_communicators/tp_pair_hier.py").exists())

    def test_sglang_fails_closed_on_missing_anchor(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            ps = root / "srt/distributed/parallel_state.py"
            ps.parent.mkdir(parents=True)
            original = "class GroupCoordinator:\n    pass\n"
            ps.write_text(original, encoding="utf-8")
            with self.assertRaises(RuntimeError):
                patch_sglang(root)
            self.assertEqual(ps.read_text(encoding="utf-8"), original)
            self.assertFalse((ps.parent / "device_communicators/tp4_hierar.py").exists())

    def test_upgrade_refreshes_backup_and_missing_backup_refuses_revert(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cc = root / "distributed/device_communicators/cuda_communicator.py"
            cc.parent.mkdir(parents=True)
            cc.write_text(FAKE_VLLM, encoding="utf-8")
            patch_vllm(root)
            # Simulate upstream pip upgrade overwriting patched file while stale .frieza_comm_orig remains.
            upgraded = FAKE_VLLM.replace("return input_\n", "return input_  # upgraded\n", 1)
            cc.write_text(upgraded, encoding="utf-8")
            dry = patch_vllm(root, dry_run=True)
            self.assertEqual(dry["status"], "would_patch")
            patch_vllm(root)
            self.assertIn("# upgraded", (cc.parent / "cuda_communicator.py.frieza_comm_orig").read_text(encoding="utf-8"))
            # Deleting backup while patched must refuse destructive revert.
            (cc.parent / "cuda_communicator.py.frieza_comm_orig").unlink()
            with self.assertRaises(RuntimeError):
                patch_vllm(root, revert=True)

    def test_comm_static_safety_invariants(self):
        comm_dir = Path(__file__).resolve().parents[1] / "src/frieza/comm"
        for name in ("tp4_hierar.py", "tp2_nvlink.py", "pcie_comm.py", "tp_pair_hier.py"):
            src = (comm_dir / name).read_text(encoding="utf-8")
            self.assertIn("TORCH_CHECK", src, f"{name} missing TORCH_CHECK bounds guard")
            self.assertNotIn("--use_fast_math", src, f"{name} must not pass --use_fast_math")
            self.assertIn("def all_gather(self, x: torch.Tensor, out: torch.Tensor | None = None)", src, name)
        for name in ("tp4_hierar.py", "pcie_comm.py"):
            src = (comm_dir / name).read_text(encoding="utf-8")
            self.assertIn("CUDA_DEVICE_MAX_CONNECTIONS", src, f"{name} missing CE DMA guard")
        self.assertIn("_use_bar1_only", (comm_dir / "tp4_hierar.py").read_text(encoding="utf-8"))

    def test_comm_error_propagation_and_tp4_shm_guard(self):
        comm_dir = Path(__file__).resolve().parents[1] / "src/frieza/comm"
        for name in ("tp4_hierar.py", "tp2_nvlink.py", "pcie_comm.py", "tp_pair_hier.py"):
            src = (comm_dir / name).read_text(encoding="utf-8")
            self.assertIn("all_gather_object", src, f"{name} missing collective error propagation")
            self.assertIn("def _check_ok", src, f"{name} missing _check_ok helper")
        tp4 = (comm_dir / "tp4_hierar.py").read_text(encoding="utf-8")
        self.assertIn("if self.has_pair_p2p and not self._use_bar1_only:", tp4)
        self.assertIn("cudaHostUnregister", tp4)
        pcie = (comm_dir / "pcie_comm.py").read_text(encoding="utf-8")
        self.assertIn("cudaHostUnregister", pcie)


if __name__ == "__main__":
    unittest.main()
