"""Frieza multi-GPU communicator modules (vLLM and SGLang).

Uses lazy attribute loading so pure-stdlib commands (`frieza doctor`, `plan`,
`profile`, `comm install/revert`, `snapshot`, `share`) run without PyTorch.
"""
from __future__ import annotations

__all__ = ["TP4HierAllReduce", "TP2NVLinkComm", "PCIeCEComm", "TPPairHierComm"]


def __getattr__(name: str):
    if name == "TP4HierAllReduce":
        from .tp4_hierar import TP4HierAllReduce

        return TP4HierAllReduce
    if name == "TP2NVLinkComm":
        from .tp2_nvlink import TP2NVLinkComm

        return TP2NVLinkComm
    if name == "PCIeCEComm":
        from .pcie_comm import PCIeCEComm

        return PCIeCEComm
    if name == "TPPairHierComm":
        from .tp_pair_hier import TPPairHierComm

        return TPPairHierComm
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
