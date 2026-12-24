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
MODULES = ("tp4_hierar.py", "tp2_nvlink.py", "pcie_comm.py", "tp_pair_hier.py")
MARKER_BEGIN = "# >>> frieza-comm"
MARKER_END = "# <<< frieza-comm"
LEGACY_MARKER = "# >>> vllm-nvlink-pair-comm"


def patch_vllm(vllm_dir: Path, revert: bool = False, dry_run: bool = False) -> dict[str, object]:
    comm_dir = vllm_dir / "distributed" / "device_communicators"
    cc_path = comm_dir / "cuda_communicator.py"
    bak_path = comm_dir / "cuda_communicator.py.frieza_comm_orig"

    if not cc_path.exists():
        raise FileNotFoundError(f"Could not find {cc_path}")

    cur_txt = cc_path.read_text(encoding="utf-8")
    was_patched = MARKER_BEGIN in cur_txt
    has_legacy = LEGACY_MARKER in cur_txt

    if revert:
        if was_patched and not bak_path.exists():
            raise RuntimeError(
                f"{cc_path} contains Frieza markers but backup {bak_path} is missing; "
                "refusing destructive revert that would break imports."
            )
        if dry_run:
            return {
                "status": "would_revert",
                "target": str(cc_path),
                "backup": str(bak_path),
                "was_patched": was_patched,
                "dry_run": True,
            }
        removed_bak = False
        if was_patched:
            shutil.copy2(bak_path, cc_path)
            bak_path.unlink()
            removed_bak = True
        elif bak_path.exists():
            # Target no longer contains Frieza markers (e.g. upgraded via pip); clean stale backup only.
            bak_path.unlink()
            removed_bak = True
        removed_mods = False
        for f in MODULES:
            p = comm_dir / f
            if p.exists():
                p.unlink()
                removed_mods = True
        if was_patched:
            status = "reverted"
        elif removed_bak or removed_mods:
            status = "cleaned_stale_backup"
        else:
            status = "not_patched"
        return {"status": status, "target": str(cc_path), "removed_backup": removed_bak}

    if has_legacy:
        raise RuntimeError(
            f"{cc_path} contains legacy `{LEGACY_MARKER}` markers; "
            "revert or remove the legacy patch before installing Frieza communicators."
        )

    if was_patched:
        if not bak_path.exists():
            raise RuntimeError(
                f"{cc_path} contains Frieza markers but backup {bak_path} is missing; "
                "reinstall vLLM or restore original file before re-patching."
            )
        had_backup = True
        base_txt = bak_path.read_text(encoding="utf-8")
    else:
        # Either fresh install or target was upgraded by pip/git; refresh baseline.
        had_backup = False
        base_txt = cur_txt

    old_init = '        logger.info_once(\n            "Using %s all-reduce backends'
    new_init = f"""        {MARKER_BEGIN} init
        self.tp4_hier = None
        self.tp2_nvl = None
        self.tp_pair = None
        self.pcie_ce = None
        import os as _os_frz
        if (self.unique_name or "").startswith(("tp", "ep", "etp")):
            _frz_rank = getattr(self, "rank_in_group", self.rank)
            try:
                if _os_frz.environ.get("VLLM_PCIE_COMM", "0") == "1" and 2 <= self.world_size <= 8:
                    from .pcie_comm import PCIeCEComm
                    self.pcie_ce = PCIeCEComm(self.cpu_group, _frz_rank, self.world_size, self.device)
                    enabled_ar_backends.insert(0, f"TP{{self.world_size}}_PCIE_CE")
                elif self.world_size in (6, 8) and _os_frz.environ.get(f"VLLM_TP{{self.world_size}}_HIERAR", "0") == "1":
                    from .tp_pair_hier import TPPairHierComm
                    _hp = TPPairHierComm(self.cpu_group, _frz_rank, self.world_size, self.device)
                    if _hp.has_full_p2p:
                        self.tp_pair = _hp
                        enabled_ar_backends.insert(0, f"TP{{self.world_size}}_PAIR_HIER")
                elif self.world_size == 4 and _os_frz.environ.get("VLLM_TP4_HIERAR", "0") == "1":
                    from . import tp4_hierar as _frz_tp4_mod
                    _frz_cache = getattr(_frz_tp4_mod, "_FRIEZA_TP4_CACHE", None)
                    if _frz_cache is None:
                        _frz_cache = {{}}
                        _frz_tp4_mod._FRIEZA_TP4_CACHE = _frz_cache
                    _frz_dev_idx = self.device.index if getattr(self.device, "index", None) is not None else 0
                    try:
                        import torch.distributed as _dist_frz
                        _frz_grp_ranks = tuple(_dist_frz.get_process_group_ranks(self.cpu_group))
                    except Exception:
                        _frz_grp_ranks = None
                    _frz_key = (_frz_dev_idx, self.world_size, _frz_rank, _frz_grp_ranks)
                    _h4 = _frz_cache.get(_frz_key) if _frz_grp_ranks is not None else None
                    if _h4 is None:
                        _h4 = _frz_tp4_mod.TP4HierAllReduce(self.cpu_group, _frz_rank, self.device)
                        if _frz_grp_ranks is not None and _h4.has_pair_p2p:
                            _frz_cache[_frz_key] = _h4
                    if _h4.has_pair_p2p:
                        self.tp4_hier = _h4
                        enabled_ar_backends.insert(0, "TP4_HIERAR")
                    elif _os_frz.environ.get("VLLM_PCIE_FALLBACK", "1") == "1":
                        from .pcie_comm import PCIeCEComm
                        self.pcie_ce = PCIeCEComm(self.cpu_group, _frz_rank, self.world_size, self.device)
                        enabled_ar_backends.insert(0, "TP4_PCIE_CE")
                elif self.world_size == 2 and _os_frz.environ.get("VLLM_TP2_NVLINK", "0") == "1":
                    from .tp2_nvlink import TP2NVLinkComm
                    _h2 = TP2NVLinkComm(self.cpu_group, _frz_rank, self.device)
                    if _h2.has_p2p:
                        self.tp2_nvl = _h2
                        enabled_ar_backends.insert(0, "TP2_NVLINK")
                    elif _os_frz.environ.get("VLLM_PCIE_FALLBACK", "1") == "1":
                        from .pcie_comm import PCIeCEComm
                        self.pcie_ce = PCIeCEComm(self.cpu_group, _frz_rank, self.world_size, self.device)
                        enabled_ar_backends.insert(0, "TP2_PCIE_CE")
            except Exception as _frz_e:
                self.tp4_hier = None
                self.tp2_nvl = None
                self.tp_pair = None
                self.pcie_ce = None
                logger.warning("Frieza communicator setup failed on %s: %s", self.unique_name, _frz_e)
        {MARKER_END}
        logger.info_once(
            "Using %s all-reduce backends"""

    old_ar = "    def all_reduce(self, input_):"
    new_ar = f"""    def all_reduce(self, input_):
        {MARKER_BEGIN} all_reduce
        tp_p = getattr(self, "tp_pair", None)
        if tp_p is not None and tp_p.eligible_ar(input_):
            return tp_p.all_reduce(input_)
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

    old_ag = "        if dim == 0 and should_nccl_symm_mem_ag_rs():"
    new_ag = f"""        {MARKER_BEGIN} all_gather
        inp_c = None
        for _attr in ("tp4_hier", "tp2_nvl", "pcie_ce"):
            _comm = getattr(self, _attr, None)
            if _comm is not None:
                if inp_c is None:
                    inp_c = input_.contiguous()
                if _comm.eligible_ag(inp_c):
                    isz = inp_c.size()
                    d = dim if dim >= 0 else dim + inp_c.ndim
                    out = _comm.all_gather(inp_c).movedim(0, d)
                    return out.reshape(isz[:d] + (self.world_size * isz[d],) + isz[d + 1:])
        {MARKER_END}
        if dim == 0 and should_nccl_symm_mem_ag_rs():"""

    txt = base_txt
    if old_init not in txt:
        raise RuntimeError("Could not locate CudaCommunicator backend log line in cuda_communicator.py")
    txt = txt.replace(old_init, new_init, 1)
    if old_ar not in txt:
        raise RuntimeError("Could not locate CudaCommunicator.all_reduce")
    txt = txt.replace(old_ar, new_ar, 1)
    if old_ag not in txt:
        raise RuntimeError("Could not locate CudaCommunicator.all_gather dispatch line")
    txt = txt.replace(old_ag, new_ag, 1)

    if dry_run:
        return {"status": "would_patch", "target": str(cc_path), "backup": str(bak_path), "dry_run": True}

    prev_modules = {f: (comm_dir / f).read_bytes() for f in MODULES if (comm_dir / f).exists()}
    prev_bak = bak_path.read_bytes() if bak_path.exists() else None
    try:
        if not had_backup:
            shutil.copy2(cc_path, bak_path)
        for f in MODULES:
            shutil.copy2(HERE / f, comm_dir / f)
        cc_path.write_text(txt, encoding="utf-8")
        for p in (*(comm_dir / f for f in MODULES), cc_path):
            py_compile.compile(str(p), doraise=True)
    except Exception:
        cc_path.write_text(cur_txt, encoding="utf-8")
        if prev_bak is not None:
            bak_path.write_bytes(prev_bak)
        elif bak_path.exists():
            bak_path.unlink()
        for f in MODULES:
            p = comm_dir / f
            if f in prev_modules:
                p.write_bytes(prev_modules[f])
            elif p.exists() and not was_patched:
                p.unlink()
        raise

    return {"status": "patched", "target": str(cc_path), "backup": str(bak_path)}
