"""Clean, reversible hook installer for Frieza multi-GPU communicators in vLLM.

Supports:
  - NVLink4 pairs (largest speedup): VLLM_TP2_NVLINK=1, VLLM_TP4_HIERAR=1
  - Bridgeless PCIe-only rigs (zero bridges, zero P2P): VLLM_PCIE_COMM=1
"""
from __future__ import annotations

from pathlib import Path
import py_compile
import shutil

HERE = Path(__file__).resolve().parent
MODULES = ("tp4_hierar.py", "tp2_nvlink.py", "pcie_comm.py")
MARKER_BEGIN = "# >>> frieza-comm"
MARKER_END = "# <<< frieza-comm"


def patch_vllm(vllm_dir: Path, revert: bool = False) -> dict[str, str]:
    comm_dir = vllm_dir / "distributed" / "device_communicators"
    cc_path = comm_dir / "cuda_communicator.py"
    bak_path = comm_dir / "cuda_communicator.py.frieza_comm_orig"

    if not cc_path.exists():
        raise FileNotFoundError(f"Could not find {cc_path}")

    if revert:
        if bak_path.exists():
            shutil.copy2(bak_path, cc_path)
            bak_path.unlink()
        for f in MODULES:
            p = comm_dir / f
            if p.exists():
                p.unlink()
        return {"status": "reverted", "target": str(cc_path)}

    had_backup = bak_path.exists()
    if not had_backup:
        shutil.copy2(cc_path, bak_path)

    try:
        for f in MODULES:
            shutil.copy2(HERE / f, comm_dir / f)

        txt = bak_path.read_text(encoding="utf-8")

        old_init = '        logger.info_once(\n            "Using %s all-reduce backends'
        new_init = f"""        {MARKER_BEGIN} init
        self.tp4_hier = None
        self.tp2_nvl = None
        self.pcie_ce = None
        import os as _os_frz
        if (self.unique_name or "").startswith("tp"):
            if _os_frz.environ.get("VLLM_PCIE_COMM", "0") == "1" and 2 <= self.world_size <= 8:
                from .pcie_comm import PCIeCEComm
                self.pcie_ce = PCIeCEComm(self.cpu_group, self.rank, self.world_size, self.device)
                enabled_ar_backends.insert(0, f"TP{{self.world_size}}_PCIE_CE")
            elif self.world_size == 4 and _os_frz.environ.get("VLLM_TP4_HIERAR", "0") == "1":
                from .tp4_hierar import TP4HierAllReduce
                _h4 = TP4HierAllReduce(self.cpu_group, self.rank, self.device)
                if _h4.has_pair_p2p:
                    self.tp4_hier = _h4
                    enabled_ar_backends.insert(0, "TP4_HIERAR")
                elif _os_frz.environ.get("VLLM_PCIE_FALLBACK", "1") == "1":
                    from .pcie_comm import PCIeCEComm
                    self.pcie_ce = PCIeCEComm(self.cpu_group, self.rank, self.world_size, self.device)
                    enabled_ar_backends.insert(0, "TP4_PCIE_CE")
            elif self.world_size == 2 and _os_frz.environ.get("VLLM_TP2_NVLINK", "0") == "1":
                from .tp2_nvlink import TP2NVLinkComm
                _h2 = TP2NVLinkComm(self.cpu_group, self.rank, self.device)
                if _h2.has_p2p:
                    self.tp2_nvl = _h2
                    enabled_ar_backends.insert(0, "TP2_NVLINK")
                elif _os_frz.environ.get("VLLM_PCIE_FALLBACK", "1") == "1":
                    from .pcie_comm import PCIeCEComm
                    self.pcie_ce = PCIeCEComm(self.cpu_group, self.rank, self.world_size, self.device)
                    enabled_ar_backends.insert(0, "TP2_PCIE_CE")
        {MARKER_END}
        logger.info_once(
            "Using %s all-reduce backends"""
        if old_init not in txt:
            raise RuntimeError("Could not locate CudaCommunicator backend log line in cuda_communicator.py")
        txt = txt.replace(old_init, new_init, 1)

        old_ar = "    def all_reduce(self, input_):"
        new_ar = f"""    def all_reduce(self, input_):
        {MARKER_BEGIN} all_reduce
        tp4_h = getattr(self, "tp4_hier", None)
        if tp4_h is not None and tp4_h.eligible_ar(input_):
            return tp4_h.all_reduce(input_)
        tp2_n = getattr(self, "tp2_nvl", None)
        if tp2_n is not None and tp2_n.eligible_ar(input_):
            return tp2_n.all_reduce(input_)
        pcie_c = getattr(self, "pcie_ce", None)
        if pcie_c is not None and pcie_c.eligible_ar(input_):
            return pcie_c.all_reduce(input_)
        {MARKER_END}"""
        if old_ar not in txt:
            raise RuntimeError("Could not locate CudaCommunicator.all_reduce")
        txt = txt.replace(old_ar, new_ar, 1)

        old_ag = "        if dim == 0 and should_nccl_symm_mem_ag_rs():"
        new_ag = f"""        {MARKER_BEGIN} all_gather
        for _attr in ("tp4_hier", "tp2_nvl", "pcie_ce"):
            _comm = getattr(self, _attr, None)
            if _comm is not None and _comm.eligible_ag(input_.contiguous()):
                inp_c = input_.contiguous()
                isz = inp_c.size()
                d = dim if dim >= 0 else dim + inp_c.ndim
                out = _comm.all_gather(inp_c).movedim(0, d)
                return out.reshape(isz[:d] + (self.world_size * isz[d],) + isz[d + 1:])
        {MARKER_END}
        if dim == 0 and should_nccl_symm_mem_ag_rs():"""
        if old_ag not in txt:
            raise RuntimeError("Could not locate CudaCommunicator.all_gather dispatch line")
        txt = txt.replace(old_ag, new_ag, 1)

        cc_path.write_text(txt, encoding="utf-8")
        for p in (*(comm_dir / f for f in MODULES), cc_path):
            py_compile.compile(str(p), doraise=True)
    except Exception:
        # Fail closed: restore original file and clean up copied modules.
        if bak_path.exists():
            shutil.copy2(bak_path, cc_path)
            if not had_backup:
                bak_path.unlink()
        for f in MODULES:
            p = comm_dir / f
            if p.exists():
                p.unlink()
        raise

    return {"status": "patched", "target": str(cc_path), "backup": str(bak_path)}
