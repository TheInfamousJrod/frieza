"""Clean, reversible, fail-closed hook installer for Frieza multi-GPU communicators in SGLang.

Hooks GroupCoordinator in sglang/srt/distributed/parallel_state.py:
  1. __init__: initializes self.frieza_comm when enabled via env vars on TP groups
  2. all_reduce (torch.compile guard): keeps torch.compile routing to outplace_all_reduce
  3. _resolve_outplace_all_reduce_method: dispatches "frieza_pair" ahead of ca/pcie_ipc
  4. _all_reduce_out_place: executes self.frieza_comm.all_reduce before fallback assertions
  5. _all_gather_into_tensor: accelerates CUDA AllGather while staying CUDA-Graph/Dynamo safe

Supports:
  - NVLink4 pairs (largest speedup): SGLANG_TP2_NVLINK=1, SGLANG_TP4_HIERAR=1
  - Bridgeless PCIe-only rigs (zero bridges, zero P2P): SGLANG_PCIE_COMM=1
"""
from __future__ import annotations

from pathlib import Path
import py_compile
import shutil

HERE = Path(__file__).resolve().parent
MODULES = ("tp4_hierar.py", "tp2_nvlink.py", "pcie_comm.py", "tp_pair_hier.py")
MARKER_BEGIN = "# >>> frieza-comm"
MARKER_END = "# <<< frieza-comm"


def patch_sglang(sglang_dir: Path, revert: bool = False, dry_run: bool = False) -> dict[str, object]:
    dist_dir = sglang_dir / "srt" / "distributed"
    comm_dir = dist_dir / "device_communicators"
    ps_path = dist_dir / "parallel_state.py"
    bak_path = dist_dir / "parallel_state.py.frieza_comm_orig"

    if not ps_path.exists():
        raise FileNotFoundError(f"Could not find {ps_path}")

    cur_txt = ps_path.read_text(encoding="utf-8")
    was_patched = MARKER_BEGIN in cur_txt

    if revert:
        if was_patched and not bak_path.exists():
            raise RuntimeError(
                f"{ps_path} contains Frieza markers but backup {bak_path} is missing; "
                "refusing destructive revert that would break imports."
            )
        if dry_run:
            return {
                "status": "would_revert",
                "target": str(ps_path),
                "backup": str(bak_path),
                "was_patched": was_patched,
                "dry_run": True,
            }
        removed_bak = False
        if was_patched:
            shutil.copy2(bak_path, ps_path)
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
        return {"status": status, "target": str(ps_path), "removed_backup": removed_bak}

    if was_patched:
        if not bak_path.exists():
            raise RuntimeError(
                f"{ps_path} contains Frieza markers but backup {bak_path} is missing; "
                "reinstall SGLang or restore original file before re-patching."
            )
        had_backup = True
        base_txt = bak_path.read_text(encoding="utf-8")
    else:
        # Either fresh install or target was upgraded by pip/git; refresh baseline.
        had_backup = False
        base_txt = cur_txt

    txt = base_txt

    # 1. GroupCoordinator.__init__ hook (right before self.pcie_ipc_comm)
    anchor_init = "        self.pcie_ipc_comm: Optional[Any] = None"
    repl_init = f"""        {MARKER_BEGIN} init
        self.frieza_comm: Optional[Any] = None
        import os as _os_frz
        if (group_name or "").startswith("tp") and self.world_size > 1:
            _frz_rank = getattr(self, "rank_in_group", self.rank)
            try:
                if _os_frz.environ.get("SGLANG_PCIE_COMM", "0") == "1" and 2 <= self.world_size <= 8:
                    from sglang.srt.distributed.device_communicators.pcie_comm import PCIeCEComm
                    self.frieza_comm = PCIeCEComm(self.cpu_group, _frz_rank, self.world_size, self.device)
                    if _frz_rank == 0:
                        logger.info(f"Frieza comm active on {{group_name}}: TP{{self.world_size}}_PCIE_CE (bridgeless PCIe)")
                elif self.world_size in (6, 8) and _os_frz.environ.get(f"SGLANG_TP{{self.world_size}}_HIERAR", "0") == "1":
                    from sglang.srt.distributed.device_communicators.tp_pair_hier import TPPairHierComm
                    _hp = TPPairHierComm(self.cpu_group, _frz_rank, self.world_size, self.device)
                    if _hp.has_full_p2p:
                        self.frieza_comm = _hp
                        if _frz_rank == 0:
                            logger.info(f"Frieza comm active on {{group_name}}: TP{{self.world_size}}_PAIR_HIER (NVLink4 + BAR1-P2P)")
                elif self.world_size == 4 and _os_frz.environ.get("SGLANG_TP4_HIERAR", "0") == "1":
                    from sglang.srt.distributed.device_communicators.tp4_hierar import TP4HierAllReduce
                    _h4 = TP4HierAllReduce(self.cpu_group, _frz_rank, self.device)
                    if _h4.has_pair_p2p:
                        self.frieza_comm = _h4
                        if _frz_rank == 0:
                            logger.info(f"Frieza comm active on {{group_name}}: TP4_HIERAR (2x NVLink4 pairs)")
                    elif _os_frz.environ.get("SGLANG_PCIE_FALLBACK", "1") == "1":
                        from sglang.srt.distributed.device_communicators.pcie_comm import PCIeCEComm
                        self.frieza_comm = PCIeCEComm(self.cpu_group, _frz_rank, self.world_size, self.device)
                        if _frz_rank == 0:
                            logger.info(f"Frieza comm fallback active on {{group_name}}: TP4_PCIE_CE (bridgeless PCIe)")
                elif self.world_size == 2 and _os_frz.environ.get("SGLANG_TP2_NVLINK", "0") == "1":
                    from sglang.srt.distributed.device_communicators.tp2_nvlink import TP2NVLinkComm
                    _h2 = TP2NVLinkComm(self.cpu_group, _frz_rank, self.device)
                    if _h2.has_p2p:
                        self.frieza_comm = _h2
                        if _frz_rank == 0:
                            logger.info(f"Frieza comm active on {{group_name}}: TP2_NVLINK (NVLink4 pair)")
                    elif _os_frz.environ.get("SGLANG_PCIE_FALLBACK", "1") == "1":
                        from sglang.srt.distributed.device_communicators.pcie_comm import PCIeCEComm
                        self.frieza_comm = PCIeCEComm(self.cpu_group, _frz_rank, self.world_size, self.device)
                        if _frz_rank == 0:
                            logger.info(f"Frieza comm fallback active on {{group_name}}: TP2_PCIE_CE (bridgeless PCIe)")
            except Exception as _frz_e:
                self.frieza_comm = None
                logger.warning(f"Frieza communicator setup failed on {{group_name}}: {{_frz_e}}")
        {MARKER_END}
        self.pcie_ipc_comm: Optional[Any] = None"""
    if anchor_init not in txt:
        raise RuntimeError("Could not locate `self.pcie_ipc_comm: Optional[Any] = None` in parallel_state.py")
    txt = txt.replace(anchor_init, repl_init, 1)

    # 2. torch.compiler.is_compiling() guard inside all_reduce()
    anchor_compile = (
        "                self.ca_comm is None\n"
        "                and self.qr_comm is None\n"
        "                and self.pymscclpp_comm is None\n"
        "                and self.torch_symm_mem_comm is None\n"
        "                and pynccl_comm is None"
    )
    repl_compile = anchor_compile + "\n                and getattr(self, \"frieza_comm\", None) is None"
    if anchor_compile not in txt:
        raise RuntimeError("Could not locate torch.compile guard in GroupCoordinator.all_reduce")
    txt = txt.replace(anchor_compile, repl_compile, 1)

    # 3. _resolve_outplace_all_reduce_method(): prioritize frieza_pair ahead of ca / pcie_ipc
    anchor_resolve = (
        "        if (\n"
        "            self.ca_comm is not None\n"
        "            and not self.ca_comm.disabled\n"
        "            and not should_use_pymscclpp_allreduce\n"
        "            and self.ca_comm.should_custom_ar(input_)\n"
        "        ):"
    )
    repl_resolve = f"""        {MARKER_BEGIN} resolve
        _frz_c = getattr(self, "frieza_comm", None)
        if _frz_c is not None and _frz_c.eligible_ar(input_):
            return "frieza_pair"
        {MARKER_END}
{anchor_resolve}"""
    if anchor_resolve not in txt:
        raise RuntimeError("Could not locate ca_comm branch in _resolve_outplace_all_reduce_method")
    txt = txt.replace(anchor_resolve, repl_resolve, 1)

    # 4. _all_reduce_out_place(): execute before assert any([...])
    anchor_outplace = "        assert any([qr_comm, ca_comm, pymscclpp_comm, torch_symm_mem_comm, pynccl_comm])"
    repl_outplace = f"""        {MARKER_BEGIN} outplace
        if outplace_all_reduce_method == "frieza_pair":
            return self.frieza_comm.all_reduce(input_)
        {MARKER_END}
{anchor_outplace}"""
    if anchor_outplace not in txt:
        raise RuntimeError("Could not locate communicator assert in _all_reduce_out_place")
    txt = txt.replace(anchor_outplace, repl_outplace, 1)

    # 5. _all_gather_into_tensor(): accelerate CUDA AllGather (Dynamo/CUDA-Graph safe)
    anchor_ag = "    def _all_gather_into_tensor(self, output: torch.Tensor, input: torch.Tensor):"
    repl_ag = f"""    def _all_gather_into_tensor(self, output: torch.Tensor, input: torch.Tensor):
        {MARKER_BEGIN} all_gather
        _frz_c = getattr(self, "frieza_comm", None)
        if (
            _frz_c is not None
            and not torch.compiler.is_compiling()
            and output.dtype == input.dtype
            and output.numel() == self.world_size * input.numel()
            and input.is_contiguous()
            and output.is_contiguous()
            and _frz_c.eligible_ag(input)
        ):
            _frz_c.all_gather(input, out=output)
            return
        {MARKER_END}"""
    if anchor_ag not in txt:
        raise RuntimeError("Could not locate _all_gather_into_tensor in parallel_state.py")
    txt = txt.replace(anchor_ag, repl_ag, 1)

    if dry_run:
        return {"status": "would_patch", "target": str(ps_path), "backup": str(bak_path), "dry_run": True}

    prev_modules = {f: (comm_dir / f).read_bytes() for f in MODULES if (comm_dir / f).exists()}
    prev_bak = bak_path.read_bytes() if bak_path.exists() else None
    try:
        if not had_backup:
            shutil.copy2(ps_path, bak_path)
        comm_dir.mkdir(parents=True, exist_ok=True)
        for f in MODULES:
            shutil.copy2(HERE / f, comm_dir / f)
        ps_path.write_text(txt, encoding="utf-8")
        for p in (*(comm_dir / f for f in MODULES), ps_path):
            py_compile.compile(str(p), doraise=True)
    except Exception:
        ps_path.write_text(cur_txt, encoding="utf-8")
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

    return {"status": "patched", "target": str(ps_path), "backup": str(bak_path)}
