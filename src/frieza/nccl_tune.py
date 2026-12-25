"""Non-root PyTorch NCCL Tree-vs-Ring AllReduce tuner and safe graph generator.

Benchmarks stock/default NCCL vs forced Tree AllReduce across large prefill
payload sizes, verifies BF16/FP16 parity (exact dyadic + random tolerance +
cross-rank bit-exactness), rewrites ONLY Ring speedintra/speedinter in NCCL's
dumped graph XML so NCCL selects Tree for large AllReduce while keeping Ring
legal for ncclAllGather(ncclInt8) and ncclBroadcast, and live-validates the
generated NCCL_GRAPH_FILE before enabling it.

Pure Python standard library at import time so non-GPU CLI subcommands stay
PyTorch-free; PyTorch is imported lazily only when running live GPU probes.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import importlib.util
import inspect
import json
import math
import os
from pathlib import Path
import socket
import statistics
import subprocess
import sys
import tempfile
from typing import Any, Callable, Sequence
import xml.etree.ElementTree as ET

from frieza.profiles import auto_detect_3090_indices, resolve_gpu_selector
from frieza.thermals import chown_to_invoking_user, query_gpus, read_xid_count, resolve_user_home

SUPPORTED_TP_SIZES: tuple[int, ...] = (2, 4, 6, 8)
DEFAULT_PAYLOAD_SIZES_MB: tuple[float, ...] = (4.0, 8.0, 12.0, 16.0, 24.0, 33.0)
DEFAULT_MIN_GAIN_PCT: float = 5.0
DEFAULT_RING_SCALE: float = 5.0 / 12.0
DEFAULT_TREE_RATIO_CAP: float = 0.35
DEFAULT_GRAPH_FILENAME: str = "nccl_graph.xml"
CONTAINER_NCCL_GRAPH_PATH: str = "/etc/frieza/nccl_graph.xml"

NCCL_PATTERN_RING = "4"
NCCL_TREE_PATTERNS = frozenset({"1", "2", "3"})

PARITY_TOL_BF16 = 0.05
PARITY_TOL_FP16 = 0.02
MAX_PAYLOAD_MB = 512.0


def default_nccl_graph_path() -> Path:
    """Return the invoking user's default tuned NCCL graph XML path."""
    return resolve_user_home() / ".config/frieza" / DEFAULT_GRAPH_FILENAME


def nccl_graph_meta_path(graph_path: str | Path) -> Path:
    """Return the UUID-binding metadata sidecar path for a tuned NCCL graph XML file."""
    p = Path(graph_path)
    return p.with_suffix(".meta.json")


def _fmt_mb_label(mb: float) -> str:
    if abs(mb - round(mb)) < 1e-6:
        return f"{int(round(mb))}MB"
    return f"{mb:g}MB"


def parse_payload_sizes(raw: str | None) -> list[tuple[str, int]]:
    """Parse comma-separated payload sizes in MB into 16-byte-aligned (label, bytes) pairs."""
    if raw is None or not str(raw).strip():
        vals = list(DEFAULT_PAYLOAD_SIZES_MB)
    else:
        vals = []
        for tok in str(raw).split(","):
            s = tok.strip()
            if not s:
                continue
            low = s.lower()
            for suffix in ("mib", "mb", "m"):
                if low.endswith(suffix):
                    s = s[: -len(suffix)].strip()
                    break
            try:
                mb = float(s)
            except ValueError as exc:
                raise ValueError(f"Invalid payload size '{tok.strip()}': expected MB number (e.g. 4,8,16,33).") from exc
            if not math.isfinite(mb) or mb <= 0.0:
                raise ValueError(f"Payload size must be a positive finite number (got '{tok.strip()}').")
            if mb > MAX_PAYLOAD_MB:
                raise ValueError(f"Payload size {mb:g} MB exceeds safety cap ({MAX_PAYLOAD_MB:g} MB).")
            vals.append(mb)
    if not vals:
        raise ValueError("At least one payload size is required for --sizes.")

    seen_bytes: set[int] = set()
    out: list[tuple[str, int]] = []
    for mb in vals:
        raw_bytes = int(round(mb * 1024.0 * 1024.0))
        aligned = max(1024, (raw_bytes // 16) * 16)
        if aligned not in seen_bytes:
            seen_bytes.add(aligned)
            out.append((_fmt_mb_label(mb), aligned))
    out.sort(key=lambda item: item[1])
    return out


def select_gate_size(sizes: Sequence[tuple[str, int]]) -> tuple[str, int]:
    """Select the 33 MB target size if present (within 5%), otherwise the largest configured size."""
    if not sizes:
        raise ValueError("Payload size list cannot be empty.")
    target_33m = 33 * 1024 * 1024
    closest_33 = min(sizes, key=lambda item: abs(item[1] - target_33m))
    if abs(closest_33[1] - target_33m) <= target_33m * 0.05:
        return closest_33
    return max(sizes, key=lambda item: item[1])


def _order_nvlink_adjacent(selected: Sequence[int], nvlink_pairs: Sequence[Sequence[int]]) -> list[int]:
    sel_set = set(selected)
    ordered: list[int] = []
    used: set[int] = set()
    for pair in nvlink_pairs:
        if len(pair) != 2:
            continue
        a, b = int(pair[0]), int(pair[1])
        if a in sel_set and b in sel_set and a not in used and b not in used:
            ordered.extend([a, b])
            used.update((a, b))
    for g in selected:
        if g not in used:
            ordered.append(g)
    return ordered


def _query_nvlink_pairs() -> list[tuple[int, int]]:
    from frieza.probe import parse_topo_nvlink_pairs

    try:
        r = subprocess.run(["nvidia-smi", "topo", "-m"], capture_output=True, text=True, timeout=8, check=False)
        if r.returncode == 0 and r.stdout:
            return parse_topo_nvlink_pairs(r.stdout)
    except Exception:
        pass
    return []


def _has_full_p2p_for_gpus(gpu_ids: Sequence[int]) -> bool:
    from frieza.probe import parse_p2p_matrix

    idx_set = set(int(g) for g in gpu_ids)
    if len(idx_set) < 2:
        return False
    try:
        rr = subprocess.run(["nvidia-smi", "topo", "-p2p", "r"], capture_output=True, text=True, timeout=8, check=False)
        rw = subprocess.run(["nvidia-smi", "topo", "-p2p", "w"], capture_output=True, text=True, timeout=8, check=False)
        if rr.returncode != 0 or rw.returncode != 0:
            return False
        ok_r, tot_r = parse_p2p_matrix(rr.stdout, idx_set)
        ok_w, tot_w = parse_p2p_matrix(rw.stdout, idx_set)
        return tot_r > 0 and ok_r == tot_r and tot_w > 0 and ok_w == tot_w
    except Exception:
        return False


def resolve_tune_nccl_gpus(
    gpus_raw: str = "",
    *,
    auto_gpus: Sequence[int] | None = None,
    nvlink_pairs: Sequence[Sequence[int]] | None = None,
) -> tuple[int, ...]:
    """Resolve and validate target GPU indices (or NVML UUIDs) for TP=2, 4, 6, or 8."""
    if gpus_raw and gpus_raw.strip():
        parsed, _ = resolve_gpu_selector(gpus_raw)
        if len(set(parsed)) != len(parsed):
            raise ValueError(f"Duplicate GPU index in --gpus '{gpus_raw}'.")
        if len(parsed) not in SUPPORTED_TP_SIZES:
            raise ValueError(
                f"Unsupported GPU count ({len(parsed)}) in --gpus '{gpus_raw}': "
                f"frieza tune-nccl supports TP sizes {', '.join(str(x) for x in SUPPORTED_TP_SIZES)}."
            )
        return tuple(parsed)

    detected = list(auto_gpus) if auto_gpus is not None else list(auto_detect_3090_indices())
    if len(detected) < 2:
        raise ValueError(
            "frieza tune-nccl requires at least 2 multi-GPU RTX 3090 cards "
            "(or pass --gpus explicitly with 2, 4, 6, or 8 GPUs)."
        )
    pairs = list(nvlink_pairs) if nvlink_pairs is not None else _query_nvlink_pairs()
    ordered = _order_nvlink_adjacent(detected, pairs)
    world = max(tp for tp in SUPPORTED_TP_SIZES if tp <= len(ordered))
    return tuple(ordered[:world])


def _parse_nonneg_int(raw: str | None, attr_name: str) -> int:
    if raw is None or not str(raw).strip():
        raise ValueError(f"NCCL graph XML missing required integer attribute '{attr_name}'.")
    try:
        val = int(str(raw).strip(), 0)
    except ValueError as exc:
        raise ValueError(f"NCCL graph XML has invalid integer {attr_name}={raw!r}.") from exc
    if val < 0:
        raise ValueError(f"NCCL graph XML has negative {attr_name}={val}.")
    return val


def _parse_nonneg_float(raw: str | None, attr_name: str) -> float:
    if raw is None or not str(raw).strip():
        raise ValueError(f"NCCL graph XML missing required numeric attribute '{attr_name}'.")
    try:
        val = float(str(raw).strip())
    except ValueError as exc:
        raise ValueError(f"NCCL graph XML has invalid numeric {attr_name}={raw!r}.") from exc
    if not math.isfinite(val) or val < 0.0:
        raise ValueError(f"NCCL graph XML has invalid {attr_name}={raw!r} (must be finite and >= 0).")
    return val


def _fmt_nccl_speed(val: float) -> str:
    if abs(val - round(val)) < 1e-9:
        return str(int(round(val)))
    return f"{val:g}"


def _scale_ring_speed(
    orig: float,
    tree_speed: float | None,
    ring_scale: float,
    tree_ratio_cap: float,
) -> float:
    """Scale Ring speed downward while keeping positive values strictly > 0 for Ring legality."""
    if orig <= 0.0:
        return 0.0
    candidate = orig * ring_scale
    if tree_speed is not None and tree_speed > 0.0:
        candidate = min(candidate, tree_speed * tree_ratio_cap)
    if orig >= 2.0:
        scaled = float(max(1, int(math.floor(candidate + 1e-9))))
        if scaled >= orig:
            scaled = float(max(1, int(math.floor(orig)) - 1))
        return scaled
    scaled = round(max(0.25, min(candidate, orig * 0.5)), 2)
    if scaled >= orig:
        scaled = round(max(1e-3, orig * 0.5), 4)
    return scaled


def _extract_graph_devs(graph: ET.Element) -> tuple[int, tuple[int, ...]]:
    channels = [ch for ch in graph if ch.tag == "channel"]
    if not channels:
        raise ValueError(f"NCCL <graph id={graph.attrib.get('id', '?')!r}> has no <channel> elements.")
    expected_world = 0
    rank_to_dev: dict[int, int] = {}
    for ch_idx, ch in enumerate(channels):
        gpus = [g for g in ch if g.tag == "gpu"]
        if not gpus:
            raise ValueError(f"NCCL <channel> #{ch_idx} in <graph id={graph.attrib.get('id', '?')!r}> has no <gpu> entries.")
        ch_ranks: dict[int, int] = {}
        for g in gpus:
            rank = _parse_nonneg_int(g.attrib.get("rank"), "rank")
            dev = _parse_nonneg_int(g.attrib.get("dev"), "dev")
            if rank in ch_ranks:
                raise ValueError(f"Duplicate rank={rank} in NCCL <channel> #{ch_idx}.")
            ch_ranks[rank] = dev
        if expected_world == 0:
            expected_world = len(ch_ranks)
            rank_to_dev = dict(ch_ranks)
        elif ch_ranks != rank_to_dev:
            raise ValueError(f"Inconsistent rank-to-dev mapping across NCCL channels in <graph id={graph.attrib.get('id', '?')!r}>.")
    if set(rank_to_dev.keys()) != set(range(expected_world)):
        raise ValueError(f"NCCL graph ranks {sorted(rank_to_dev.keys())} are not contiguous 0..{expected_world - 1}.")
    devs = tuple(rank_to_dev[r] for r in range(expected_world))
    return expected_world, devs


def _find_active_ring_and_tree(root: ET.Element) -> tuple[ET.Element | None, ET.Element | None]:
    graphs = [el for el in root if el.tag == "graph"]
    if not graphs:
        raise ValueError("Invalid NCCL graph XML: no <graph> elements found.")

    ring: ET.Element | None = None
    tree_candidates: list[ET.Element] = []

    for g in graphs:
        gid = str(g.attrib.get("id", "")).strip()
        pat = str(g.attrib.get("pattern", "")).strip()
        nch = _parse_nonneg_int(g.attrib.get("nchannels", "0"), "nchannels")
        has_channels = any(ch.tag == "channel" for ch in g)
        if pat == NCCL_PATTERN_RING:
            if nch > 0 and has_channels and ring is None:
                ring = g
        elif pat in NCCL_TREE_PATTERNS:
            if nch > 0 and has_channels:
                tree_candidates.append(g)

    if ring is None:
        for g in graphs:
            gid = str(g.attrib.get("id", "")).strip()
            pat = str(g.attrib.get("pattern", "")).strip()
            nch = _parse_nonneg_int(g.attrib.get("nchannels", "0"), "nchannels")
            has_channels = any(ch.tag == "channel" for ch in g)
            if gid == "0" and pat not in ("1", "2", "3", "5", "6") and nch > 0 and has_channels:
                ring = g
                break

    tree: ET.Element | None = None
    for cand in tree_candidates:
        if str(cand.attrib.get("id", "")).strip() == "1":
            tree = cand
            break
    if tree is None and tree_candidates:
        tree = tree_candidates[0]

    return ring, tree


def _parse_graphs_root(xml_text: str) -> ET.Element:
    if not isinstance(xml_text, str) or not xml_text.strip():
        raise ValueError("Malformed NCCL graph XML: empty document.")
    upper = xml_text.upper()
    if "<!DOCTYPE" in upper or "<!ENTITY" in upper:
        raise ValueError("Malformed NCCL graph XML: DOCTYPE and ENTITY declarations are disallowed.")
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError as exc:
        raise ValueError(f"Malformed NCCL graph XML: {exc}") from exc
    if root.tag != "graphs":
        raise ValueError(f"Invalid NCCL graph XML: expected <graphs> root element, got <{root.tag}>.")
    return root


def parse_nccl_graph_summary(xml_text: str) -> dict[str, Any]:
    """Strictly parse and validate an NCCL graph XML document and return topology/speed metadata."""
    root = _parse_graphs_root(xml_text)
    ring, tree = _find_active_ring_and_tree(root)
    if ring is None:
        raise ValueError("NCCL graph XML contains no active Ring graph (pattern=4, nchannels>0); keeping stock NCCL.")
    if tree is None:
        raise ValueError("NCCL graph XML contains no active Tree graph (pattern=1/2/3, nchannels>0); keeping stock NCCL.")

    ring_nch = _parse_nonneg_int(ring.attrib.get("nchannels"), "nchannels")
    tree_nch = _parse_nonneg_int(tree.attrib.get("nchannels"), "nchannels")
    ring_si = _parse_nonneg_float(ring.attrib.get("speedintra"), "speedintra")
    ring_se = _parse_nonneg_float(ring.attrib.get("speedinter"), "speedinter")
    tree_si = _parse_nonneg_float(tree.attrib.get("speedintra"), "speedintra")
    tree_se = _parse_nonneg_float(tree.attrib.get("speedinter"), "speedinter")

    if ring_si <= 0.0 and ring_se <= 0.0:
        raise ValueError("NCCL Ring graph has zero speedintra and speedinter; refusing invalid Ring graph.")
    if tree_si <= 0.0 and tree_se <= 0.0:
        raise ValueError("NCCL Tree graph has zero speedintra and speedinter; cannot steer AllReduce to Tree.")

    ring_world, ring_devs = _extract_graph_devs(ring)
    tree_world, tree_devs = _extract_graph_devs(tree)
    if ring_world != tree_world or set(ring_devs) != set(tree_devs):
        raise ValueError(
            f"NCCL Ring ({ring_world} ranks, devs={list(ring_devs)}) and "
            f"Tree ({tree_world} ranks, devs={list(tree_devs)}) graphs disagree."
        )

    return {
        "world_size": ring_world,
        "devs": list(ring_devs),
        "ring_id": str(ring.attrib.get("id", "0")),
        "tree_id": str(tree.attrib.get("id", "1")),
        "ring_nchannels": ring_nch,
        "tree_nchannels": tree_nch,
        "ring_speedintra": ring_si,
        "ring_speedinter": ring_se,
        "tree_speedintra": tree_si,
        "tree_speedinter": tree_se,
    }


def inspect_nccl_graph_xml(path: str | Path) -> dict[str, Any] | None:
    """Safely inspect a tuned NCCL graph file (and optional .meta.json UUID sidecar); returns None if absent/invalid."""
    p = Path(path)
    try:
        if not p.is_file():
            return None
        text = p.read_text(encoding="utf-8")
        info = parse_nccl_graph_summary(text)
    except (OSError, ValueError):
        return None
    info["path"] = str(p)
    meta_p = nccl_graph_meta_path(p)
    gpu_uuids: list[str] = []
    if meta_p.is_file():
        try:
            meta = json.loads(meta_p.read_text(encoding="utf-8"))
            if isinstance(meta, dict) and isinstance(meta.get("gpu_uuids"), list):
                gpu_uuids = [str(u).strip() for u in meta["gpu_uuids"] if str(u).strip()]
        except (OSError, ValueError):
            gpu_uuids = []
    info["gpu_uuids"] = gpu_uuids
    info["legacy_no_uuid"] = len(gpu_uuids) == 0
    return info


def rewrite_nccl_graph_xml(
    xml_text: str,
    *,
    ring_scale: float = DEFAULT_RING_SCALE,
    tree_ratio_cap: float = DEFAULT_TREE_RATIO_CAP,
) -> tuple[str, dict[str, Any]]:
    """Rewrite ONLY Ring speedintra/speedinter so NCCL prefers Tree for large AllReduce.

    Keeps Ring channels, pattern, and positive speed attributes intact so Ring
    remains legal for ncclAllGather(ncclInt8) and ncclBroadcast.
    """
    if not math.isfinite(ring_scale) or not (0.0 < ring_scale < 1.0):
        raise ValueError(f"ring_scale must be in (0, 1), got {ring_scale!r}.")
    if not math.isfinite(tree_ratio_cap) or not (0.0 < tree_ratio_cap < 1.0):
        raise ValueError(f"tree_ratio_cap must be in (0, 1), got {tree_ratio_cap!r}.")

    # Validate before mutating.
    before = parse_nccl_graph_summary(xml_text)
    root = _parse_graphs_root(xml_text)
    ring, tree = _find_active_ring_and_tree(root)
    assert ring is not None and tree is not None

    new_si = _scale_ring_speed(before["ring_speedintra"], before["tree_speedintra"], ring_scale, tree_ratio_cap)
    new_se = _scale_ring_speed(before["ring_speedinter"], before["tree_speedinter"], ring_scale, tree_ratio_cap)

    ring.set("speedintra", _fmt_nccl_speed(new_si))
    ring.set("speedinter", _fmt_nccl_speed(new_se))

    ET.indent(root, space="  ")
    out_xml = ET.tostring(root, encoding="unicode") + "\n"
    # Self-check output parses cleanly and keeps Ring positive & legal.
    after = parse_nccl_graph_summary(out_xml)
    return out_xml, {
        "world_size": after["world_size"],
        "devs": after["devs"],
        "ring_id": after["ring_id"],
        "tree_id": after["tree_id"],
        "ring_nchannels": after["ring_nchannels"],
        "tree_nchannels": after["tree_nchannels"],
        "ring_speedintra_before": before["ring_speedintra"],
        "ring_speedintra_after": after["ring_speedintra"],
        "ring_speedinter_before": before["ring_speedinter"],
        "ring_speedinter_after": after["ring_speedinter"],
        "tree_speedintra": after["tree_speedintra"],
        "tree_speedinter": after["tree_speedinter"],
    }


def _rows_by_name(phase_res: dict[str, Any] | None) -> dict[str, dict[str, Any]]:
    if not phase_res or not isinstance(phase_res.get("rows"), list):
        return {}
    return {str(r["size_name"]): r for r in phase_res["rows"] if isinstance(r, dict) and "size_name" in r}


def _calc_gain_pct(base_us: float | None, cand_us: float | None) -> float | None:
    if base_us is None or cand_us is None or base_us <= 0.0 or cand_us <= 0.0:
        return None
    return ((base_us / cand_us) - 1.0) * 100.0


def _calc_latency_reduction_pct(base_us: float | None, cand_us: float | None) -> float | None:
    if base_us is None or cand_us is None or base_us <= 0.0 or cand_us <= 0.0:
        return None
    return ((base_us - cand_us) / base_us) * 100.0


def evaluate_tune_nccl_decision(
    default_res: dict[str, Any] | None,
    tree_res: dict[str, Any] | None,
    validate_res: dict[str, Any] | None,
    *,
    gate_size_name: str,
    min_gain_pct: float = DEFAULT_MIN_GAIN_PCT,
    new_xids: int | None = 0,
    graph_rewrite_error: str | None = None,
) -> dict[str, Any]:
    """Fail-closed evaluation determining whether generated NCCL_GRAPH_FILE may be enabled."""
    reasons: list[str] = []

    def_rows = _rows_by_name(default_res)
    tree_rows = _rows_by_name(tree_res)
    val_rows = _rows_by_name(validate_res)

    all_size_names: list[str] = []
    for src in (default_res, tree_res, validate_res):
        for r in (src or {}).get("rows") or []:
            nm = str(r.get("size_name", ""))
            if nm and nm not in all_size_names:
                all_size_names.append(nm)

    merged_rows: list[dict[str, Any]] = []
    for nm in all_size_names:
        dr = def_rows.get(nm) or {}
        tr = tree_rows.get(nm) or {}
        vr = val_rows.get(nm) or {}
        d_us = float(dr["median_us"]) if dr.get("median_us") is not None else None
        t_us = float(tr["median_us"]) if tr.get("median_us") is not None else None
        g_us = float(vr["median_us"]) if vr.get("median_us") is not None else None
        t_gain = _calc_gain_pct(d_us, t_us)
        g_gain = _calc_gain_pct(d_us, g_us)
        g_red = _calc_latency_reduction_pct(d_us, g_us)
        merged_rows.append(
            {
                "size_name": nm,
                "bytes": int(dr.get("bytes") or tr.get("bytes") or vr.get("bytes") or 0),
                "default_us": round(d_us, 1) if d_us is not None else None,
                "default_busbw_gbs": dr.get("busbw_gbs"),
                "tree_us": round(t_us, 1) if t_us is not None else None,
                "tree_busbw_gbs": tr.get("busbw_gbs"),
                "graph_us": round(g_us, 1) if g_us is not None else None,
                "graph_busbw_gbs": vr.get("busbw_gbs"),
                "tree_gain_pct": round(t_gain, 2) if t_gain is not None else None,
                "graph_gain_pct": round(g_gain, 2) if g_gain is not None else None,
                "graph_speedup_x": round(d_us / g_us, 3) if (d_us and g_us and g_us > 0) else None,
                "graph_latency_reduction_pct": round(g_red, 2) if g_red is not None else None,
            }
        )

    if not default_res or not default_res.get("ok"):
        err = (default_res or {}).get("error") or "default NCCL probe failed"
        reasons.append(f"Default NCCL probe failed: {err}")

    if not tree_res or not tree_res.get("ok"):
        err = (tree_res or {}).get("error") or "forced Tree NCCL probe failed"
        reasons.append(f"Forced Tree NCCL probe failed: {err}")

    tree_parity_ok = bool((tree_res or {}).get("parity_ok", False))
    if tree_res and tree_res.get("ok") and not tree_parity_ok:
        reasons.append(
            f"BF16/FP16 parity check failed between Default and Forced Tree AllReduce: "
            f"{tree_res.get('parity_error') or 'mismatch detected'}."
        )

    if graph_rewrite_error:
        reasons.append(f"NCCL graph XML rewrite failed: {graph_rewrite_error}")

    int8_ag_ok = bool((validate_res or {}).get("int8_allgather_ok", False))
    broadcast_ok = bool((validate_res or {}).get("broadcast_ok", False))
    val_parity_ok = bool((validate_res or {}).get("parity_ok", False))

    if validate_res is None:
        if not reasons:
            reasons.append("Candidate NCCL_GRAPH_FILE validation did not run.")
    elif not validate_res.get("ok"):
        err = validate_res.get("error") or "candidate NCCL_GRAPH_FILE validation failed"
        reasons.append(f"Candidate NCCL_GRAPH_FILE validation failed: {err}")
    else:
        if not int8_ag_ok:
            reasons.append(
                "ncclAllGather(ncclInt8) validation failed under generated NCCL_GRAPH_FILE: "
                f"{validate_res.get('int8_allgather_error') or 'failed'}."
            )
        if not broadcast_ok:
            reasons.append(
                "ncclBroadcast validation failed under generated NCCL_GRAPH_FILE: "
                f"{validate_res.get('broadcast_error') or 'failed'}."
            )
        if not val_parity_ok:
            reasons.append(
                "BF16/FP16 AllReduce parity failed under generated NCCL_GRAPH_FILE: "
                f"{validate_res.get('parity_error') or 'mismatch detected'}."
            )

    if new_xids is not None and new_xids > 0:
        reasons.append(f"Detected {new_xids} new kernel Xid(s) during NCCL probe; aborting.")

    gate_def = def_rows.get(gate_size_name) or {}
    gate_tree = tree_rows.get(gate_size_name) or {}
    gate_val = val_rows.get(gate_size_name) or {}

    def_us = float(gate_def["median_us"]) if gate_def.get("median_us") is not None else None
    tree_us = float(gate_tree["median_us"]) if gate_tree.get("median_us") is not None else None
    graph_us = float(gate_val["median_us"]) if gate_val.get("median_us") is not None else None
    tree_gain_pct = _calc_gain_pct(def_us, tree_us)
    graph_gain_pct = _calc_gain_pct(def_us, graph_us)
    graph_red_pct = _calc_latency_reduction_pct(def_us, graph_us)
    speedup_x = (def_us / graph_us) if (def_us and graph_us and graph_us > 0) else None

    if def_us is None or def_us <= 0.0:
        if not any("Default NCCL probe failed" in r for r in reasons):
            reasons.append(f"Missing default NCCL timing for gate size {gate_size_name}.")
    elif graph_us is not None and graph_us > 0.0:
        assert graph_gain_pct is not None
        if not (graph_us < def_us) or graph_gain_pct < min_gain_pct:
            reasons.append(
                f"Generated NCCL_GRAPH_FILE at {gate_size_name} measured {graph_us:.1f} us vs default "
                f"{def_us:.1f} us ({graph_gain_pct:+.2f}%, below required +{min_gain_pct:.2f}%); "
                "keeping stock NCCL active."
            )
    elif tree_us is not None and tree_us > 0.0 and tree_gain_pct is not None:
        if not (tree_us < def_us) or tree_gain_pct < min_gain_pct:
            reasons.append(
                f"Forced Tree AllReduce at {gate_size_name} measured {tree_us:.1f} us vs default "
                f"{def_us:.1f} us ({tree_gain_pct:+.2f}%, below required +{min_gain_pct:.2f}%); "
                "keeping stock NCCL active."
            )
    elif not reasons:
        reasons.append(f"Missing validated NCCL_GRAPH_FILE timing for gate size {gate_size_name}.")

    parity_ok = tree_parity_ok and (val_parity_ok if validate_res is not None else False)
    enabled = len(reasons) == 0

    return {
        "enabled": enabled,
        "status": "enabled" if enabled else "fallback_stock",
        "reasons": reasons,
        "gate_size": gate_size_name,
        "min_gain_pct": round(float(min_gain_pct), 2),
        "default_us": round(def_us, 1) if def_us is not None else None,
        "tree_us": round(tree_us, 1) if tree_us is not None else None,
        "graph_us": round(graph_us, 1) if graph_us is not None else None,
        "tree_gain_pct": round(tree_gain_pct, 2) if tree_gain_pct is not None else None,
        "gain_pct": round(graph_gain_pct, 2) if graph_gain_pct is not None else None,
        "speedup_x": round(speedup_x, 3) if speedup_x is not None else None,
        "latency_reduction_pct": round(graph_red_pct, 2) if graph_red_pct is not None else None,
        "int8_allgather_ok": int8_ag_ok,
        "broadcast_ok": broadcast_ok,
        "parity_ok": parity_ok,
        "rows": merged_rows,
    }


def revert_nccl_graph(out_path: str | Path | None = None, *, dry_run: bool = False) -> dict[str, Any]:
    """Remove a tuned NCCL graph XML file (and its UUID metadata sidecar) so stock NCCL stays active."""
    target = Path(out_path).expanduser() if out_path else default_nccl_graph_path()
    meta_target = nccl_graph_meta_path(target)
    if not target.exists() and not meta_target.exists():
        return {
            "status": "not_found",
            "path": str(target),
            "enabled": False,
            "message": f"No tuned NCCL graph file at {target}; stock NCCL is already active.",
        }
    if dry_run:
        return {
            "status": "dry-run",
            "path": str(target),
            "enabled": True,
            "message": f"Would remove tuned NCCL graph file at {target} and restore stock NCCL.",
        }
    if target.exists():
        target.unlink()
    if meta_target.exists():
        meta_target.unlink()
    return {
        "status": "reverted",
        "path": str(target),
        "enabled": False,
        "message": f"Removed tuned NCCL graph file ({target}); stock NCCL is now active.",
    }


def _pick_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _require_torch_installed() -> None:
    """Verify PyTorch is importable without initializing a parent CUDA context."""
    try:
        spec = importlib.util.find_spec("torch")
    except Exception:
        spec = None
    if spec is None:
        raise RuntimeError(
            "PyTorch with CUDA is required for `frieza tune-nccl` (not installed in this Python). "
            "Run inside your PyTorch/vLLM/SGLang virtualenv or install via `pip install -e .[gpu]`."
        )


def _default_phase_runner(
    phase: str,
    *,
    gpu_ids: tuple[int, ...],
    sizes: list[tuple[str, int]],
    dtype: str,
    iters: int,
    warmup: int,
    env_overrides: dict[str, str],
    ref_dir: Path,
    result_path: Path,
    use_p2p_sys: bool,
) -> dict[str, Any]:
    """Execute one isolated NCCL probe phase in a fresh subprocess so NCCL env vars reload cleanly."""
    env = dict(os.environ)
    for key in ("NCCL_ALGO", "NCCL_GRAPH_FILE", "NCCL_GRAPH_DUMP_FILE", "NCCL_TOPO_FILE"):
        env.pop(key, None)
    env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    env["CUDA_VISIBLE_DEVICES"] = ",".join(str(g) for g in gpu_ids)
    env["NCCL_IB_DISABLE"] = "1"
    env.setdefault("OMP_NUM_THREADS", "1")
    if use_p2p_sys and "NCCL_P2P_LEVEL" not in env:
        env["NCCL_P2P_LEVEL"] = "SYS"
    env.update(env_overrides)

    src_root = str(Path(__file__).resolve().parents[1])
    prev_py = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{src_root}{os.pathsep}{prev_py}" if prev_py else src_root

    port = _pick_free_port()
    cmd = [
        sys.executable,
        "-m",
        "frieza.nccl_tune",
        "--_worker",
        "--phase",
        phase,
        "--world-size",
        str(len(gpu_ids)),
        "--port",
        str(port),
        "--sizes-json",
        json.dumps(sizes),
        "--dtype",
        dtype,
        "--iters",
        str(iters),
        "--warmup",
        str(warmup),
        "--result-json",
        str(result_path),
        "--ref-dir",
        str(ref_dir),
    ]
    timeout_s = max(120, 45 + len(sizes) * max(10, (iters + warmup) // 2))
    try:
        proc = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=timeout_s, check=False)
    except subprocess.TimeoutExpired:
        return {"ok": False, "phase": phase, "error": f"Phase '{phase}' timed out after {timeout_s}s."}
    except OSError as exc:
        return {"ok": False, "phase": phase, "error": f"Failed to launch phase '{phase}': {exc}"}

    if result_path.is_file():
        try:
            payload = json.loads(result_path.read_text(encoding="utf-8"))
            if proc.returncode != 0 and payload.get("ok", True):
                payload["ok"] = False
                payload["error"] = (proc.stderr or proc.stdout or f"exit code {proc.returncode}").strip()[-400:]
            return payload
        except (OSError, ValueError) as exc:
            return {"ok": False, "phase": phase, "error": f"Unreadable phase '{phase}' result: {exc}"}

    tail = (proc.stderr or proc.stdout or f"worker exited with code {proc.returncode}").strip()[-400:]
    return {"ok": False, "phase": phase, "error": tail}


def _atomic_write_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    try:
        tmp.write_text(content, encoding="utf-8")
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass
    chown_to_invoking_user(path)


def run_tune_nccl(
    gpu_ids: tuple[int, ...] = (),
    *,
    gpus_raw: str = "",
    out_path: str | Path | None = None,
    sizes_raw: str = "",
    min_gain_pct: float = DEFAULT_MIN_GAIN_PCT,
    dtype: str = "bf16",
    iters: int = 25,
    warmup: int = 8,
    dry_run: bool = False,
    revert: bool = False,
    allow_busy: bool = False,
    phase_runner: Callable[..., dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Run read-only / non-root NCCL Ring-vs-Tree probe and optionally enable tuned graph XML."""
    target = Path(out_path).expanduser() if out_path else default_nccl_graph_path()
    if revert:
        return revert_nccl_graph(target, dry_run=dry_run)

    if not math.isfinite(min_gain_pct) or min_gain_pct < 0.0:
        raise ValueError(f"--min-gain-pct must be >= 0 (got {min_gain_pct!r}).")
    if dtype not in ("bf16", "fp16"):
        raise ValueError(f"--dtype must be 'bf16' or 'fp16' (got {dtype!r}).")
    if iters < 1 or warmup < 0:
        raise ValueError("--iters must be >= 1 and --warmup must be >= 0.")

    sizes = parse_payload_sizes(sizes_raw)
    gate_name, gate_bytes = select_gate_size(sizes)

    if gpu_ids:
        resolved_gpus = resolve_tune_nccl_gpus(",".join(str(g) for g in gpu_ids))
    else:
        resolved_gpus = resolve_tune_nccl_gpus(gpus_raw)

    if dry_run:
        return {
            "status": "dry-run",
            "enabled": False,
            "gpus": list(resolved_gpus),
            "tp": len(resolved_gpus),
            "dtype": dtype,
            "sizes": [{"size_name": nm, "bytes": nb} for nm, nb in sizes],
            "gate_size": gate_name,
            "gate_bytes": gate_bytes,
            "min_gain_pct": round(float(min_gain_pct), 2),
            "iters": iters,
            "warmup": warmup,
            "out_path": str(target),
            "existing_graph": inspect_nccl_graph_xml(target) is not None,
            "phases": [
                "1. Default NCCL AllReduce sweep + NCCL_GRAPH_DUMP_FILE capture",
                "2. Forced Tree (NCCL_ALGO=Tree) AllReduce sweep + BF16/FP16 parity verification",
                "3. Rewrite Ring speedintra/speedinter only (keeps Ring legal for int8 AllGather/Broadcast)",
                f"4. Live validate ncclAllGather(ncclInt8) + ncclBroadcast + {gate_name} AllReduce under NCCL_GRAPH_FILE",
                f"5. Fail-closed gate: enable {target} only if all checks pass and {gate_name} gain >= +{min_gain_pct:.1f}%",
            ],
        }

    runner = phase_runner or _default_phase_runner
    gpu_uuids: list[str] = []
    if phase_runner is None:
        status_rows, _ = query_gpus(gpu_filter=set(resolved_gpus), include_apps=True)
        by_idx = {r["index"]: r for r in status_rows}
        gpu_uuids = [str(by_idx[g].get("uuid") or "").strip() for g in resolved_gpus if g in by_idx and by_idx[g].get("uuid")]
        if not allow_busy:
            busy_msgs = []
            for r in status_rows:
                apps = r.get("compute_apps") or []
                if apps:
                    pids = ", ".join(f"{a.get('name', 'proc')}({a.get('pid', '?')})" for a in apps[:3])
                    busy_msgs.append(f"GPU {r['index']}: {pids}")
            if busy_msgs:
                raise RuntimeError(
                    "Target GPU(s) have active compute workloads; stop them before running `frieza tune-nccl` "
                    f"(or pass --allow-busy to override): {'; '.join(busy_msgs)}"
                )
        _require_torch_installed()
    else:
        try:
            status_rows, _ = query_gpus(gpu_filter=set(resolved_gpus), include_apps=False)
            by_idx = {r["index"]: r for r in status_rows}
            gpu_uuids = [str(by_idx[g].get("uuid") or "").strip() for g in resolved_gpus if g in by_idx and by_idx[g].get("uuid")]
        except Exception:
            gpu_uuids = []

    xids_before = read_xid_count()
    use_p2p_sys = _has_full_p2p_for_gpus(resolved_gpus) if phase_runner is None else True

    default_res: dict[str, Any] | None = None
    tree_res: dict[str, Any] | None = None
    validate_res: dict[str, Any] | None = None
    graph_meta: dict[str, Any] | None = None
    rewritten_xml: str | None = None
    rewrite_error: str | None = None

    with tempfile.TemporaryDirectory(prefix="frieza-tune-nccl-") as td:
        tmp_dir = Path(td)
        raw_graph_path = tmp_dir / "raw_nccl_graph.xml"
        cand_graph_path = tmp_dir / "candidate_nccl_graph.xml"
        ref_dir = tmp_dir / "refs"
        ref_dir.mkdir()

        # Phase 1: Default NCCL + graph dump
        default_res = runner(
            "default",
            gpu_ids=resolved_gpus,
            sizes=sizes,
            dtype=dtype,
            iters=iters,
            warmup=warmup,
            env_overrides={"NCCL_GRAPH_DUMP_FILE": str(raw_graph_path)},
            ref_dir=ref_dir,
            result_path=tmp_dir / "phase_default.json",
            use_p2p_sys=use_p2p_sys,
        )

        # Phase 2: Forced Tree AllReduce + parity vs Default
        if default_res and default_res.get("ok"):
            tree_res = runner(
                "tree",
                gpu_ids=resolved_gpus,
                sizes=sizes,
                dtype=dtype,
                iters=iters,
                warmup=warmup,
                env_overrides={"NCCL_ALGO": "Tree"},
                ref_dir=ref_dir,
                result_path=tmp_dir / "phase_tree.json",
                use_p2p_sys=use_p2p_sys,
            )

        # Phase 3: Rewrite dumped graph XML (only Ring speedintra/speedinter)
        if default_res and default_res.get("ok") and tree_res and tree_res.get("ok") and tree_res.get("parity_ok"):
            raw_xml_text = default_res.get("dumped_graph_xml")
            if raw_xml_text is None:
                if raw_graph_path.is_file():
                    raw_xml_text = raw_graph_path.read_text(encoding="utf-8", errors="replace")
                else:
                    # Some NCCL builds may append rank/comm suffix to dump path.
                    matches = sorted(tmp_dir.glob("raw_nccl_graph*.xml"))
                    if matches:
                        raw_xml_text = matches[0].read_text(encoding="utf-8", errors="replace")
            if not raw_xml_text:
                rewrite_error = "NCCL did not produce a graph dump file (NCCL_GRAPH_DUMP_FILE was empty or missing)."
            else:
                try:
                    rewritten_xml, graph_meta = rewrite_nccl_graph_xml(raw_xml_text)
                    cand_graph_path.write_text(rewritten_xml, encoding="utf-8")
                except ValueError as exc:
                    rewrite_error = str(exc)

        # Phase 4: Validate candidate NCCL_GRAPH_FILE live (NCCL_ALGO unset!)
        if rewritten_xml is not None and cand_graph_path.is_file():
            validate_res = runner(
                "validate",
                gpu_ids=resolved_gpus,
                sizes=sizes,
                dtype=dtype,
                iters=iters,
                warmup=warmup,
                env_overrides={"NCCL_GRAPH_FILE": str(cand_graph_path)},
                ref_dir=ref_dir,
                result_path=tmp_dir / "phase_validate.json",
                use_p2p_sys=use_p2p_sys,
            )

    xids_after = read_xid_count()
    xid_verified = xids_before is not None and xids_after is not None
    new_xids = (xids_after - xids_before) if xid_verified else None

    decision = evaluate_tune_nccl_decision(
        default_res,
        tree_res,
        validate_res,
        gate_size_name=gate_name,
        min_gain_pct=min_gain_pct,
        new_xids=new_xids,
        graph_rewrite_error=rewrite_error,
    )

    notes: list[str] = []
    meta_path = nccl_graph_meta_path(target)
    ts_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    if decision["enabled"] and rewritten_xml is not None:
        _atomic_write_text(target, rewritten_xml)
        meta_doc = {
            "schema_version": 1,
            "timestamp_utc": ts_utc,
            "graph_path": str(target),
            "world_size": len(resolved_gpus),
            "gpus": list(resolved_gpus),
            "gpu_uuids": gpu_uuids,
            "devs": (graph_meta or {}).get("devs", list(resolved_gpus)),
            "ring_speedintra": (graph_meta or {}).get("ring_speedintra_after"),
            "ring_speedinter": (graph_meta or {}).get("ring_speedinter_after"),
            "tree_speedintra": (graph_meta or {}).get("tree_speedintra"),
            "tree_speedinter": (graph_meta or {}).get("tree_speedinter"),
            "gate_size": decision["gate_size"],
            "gain_pct": decision["gain_pct"],
        }
        _atomic_write_text(meta_path, json.dumps(meta_doc, indent=2) + "\n")
        notes.append(f"Saved tuned NCCL graph XML to {target}.")
        notes.append("Keep NCCL_ALGO unset (never force NCCL_ALGO=Tree, which breaks ncclAllGather(ncclInt8)).")
        notes.append("Run `frieza env` or `frieza docker-args` to export NCCL_GRAPH_FILE automatically.")
    else:
        notes.append("Stock NCCL remains active (graph file was not written).")
        if target.exists():
            notes.append(
                f"Note: an existing file remains at {target}; run `frieza tune-nccl --revert` to remove it."
            )
    if new_xids is None:
        notes.append("Note: kernel Xid count unavailable (user lacks journalctl/dmesg access); collective metrics remain valid.")

    return {
        "timestamp_utc": ts_utc,
        "status": decision["status"],
        "enabled": decision["enabled"],
        "gpus": list(resolved_gpus),
        "gpu_uuids": gpu_uuids,
        "tp": len(resolved_gpus),
        "dtype": dtype,
        "out_path": str(target),
        "meta_path": str(meta_path) if decision["enabled"] else None,
        "gate_size": decision["gate_size"],
        "min_gain_pct": decision["min_gain_pct"],
        "default_us": decision["default_us"],
        "tree_us": decision["tree_us"],
        "graph_us": decision["graph_us"],
        "tree_gain_pct": decision["tree_gain_pct"],
        "gain_pct": decision["gain_pct"],
        "speedup_x": decision["speedup_x"],
        "latency_reduction_pct": decision["latency_reduction_pct"],
        "int8_allgather_ok": decision["int8_allgather_ok"],
        "broadcast_ok": decision["broadcast_ok"],
        "parity_ok": decision["parity_ok"],
        "xid_verified": xid_verified,
        "new_xids": new_xids,
        "graph_summary": graph_meta,
        "parity": {
            "tree": (tree_res or {}).get("parity"),
            "graph": (validate_res or {}).get("parity"),
        },
        "rows": decision["rows"],
        "reasons": decision["reasons"],
        "notes": notes,
    }


# ---------------------------------------------------------------------------
# Isolated PyTorch/NCCL worker subprocess (executed via `python -m frieza.nccl_tune --_worker`)
# ---------------------------------------------------------------------------

def _init_pg(dist, torch, rank: int, world_size: int, dev) -> None:
    sig = inspect.signature(dist.init_process_group)
    kwargs: dict[str, Any] = {"backend": "nccl", "rank": rank, "world_size": world_size}
    if "device_id" in sig.parameters:
        kwargs["device_id"] = dev
    try:
        dist.init_process_group(**kwargs)
    except TypeError:
        dist.init_process_group(backend="nccl", rank=rank, world_size=world_size)


def _tensor_sha256(torch, tensor) -> str:
    """Hash raw little-endian bytes of a contiguous tensor on CPU (numpy fast path + pure-torch fallback)."""
    t_cpu = tensor.detach().contiguous().clone().cpu().view(torch.uint8)
    try:
        raw = t_cpu.numpy().tobytes()
    except Exception:
        if hasattr(t_cpu, "untyped_storage"):
            raw = bytes(t_cpu.untyped_storage())
        else:
            raw = bytes(bytearray(t_cpu.tolist()))
    return hashlib.sha256(raw).hexdigest()


def _make_dyadic_input(torch, n: int, rank: int, dt, dev):
    g = torch.Generator(device="cpu").manual_seed(202601 + rank)
    return (torch.randint(-8, 9, (n,), generator=g, dtype=torch.int32).float() * 0.25).to(device=dev, dtype=dt)


def _make_random_input(torch, n: int, rank: int, dt, dev):
    g = torch.Generator(device="cpu").manual_seed(202611 + rank)
    return (torch.randn((n,), dtype=torch.float32, generator=g) * 0.05).to(device=dev, dtype=dt)


def _run_parity_checks(
    torch,
    dist,
    *,
    rank: int,
    world_size: int,
    dev,
    phase: str,
    ref_dir: Path,
) -> tuple[bool, dict[str, Any], str | None]:
    """Verify BF16 and FP16 AllReduce parity without calling NCCL AllGather (safe under NCCL_ALGO=Tree)."""
    report: dict[str, Any] = {}
    errors: list[str] = []
    dyadic_n = 256 * 1024
    rand_n = 512 * 1024

    for dt_name, dt, tol in (
        ("bf16", torch.bfloat16, PARITY_TOL_BF16),
        ("fp16", torch.float16, PARITY_TOL_FP16),
    ):
        # 1) Exact dyadic inputs: summation is associative and bit-exact between Ring and Tree.
        dy_out = _make_dyadic_input(torch, dyadic_n, rank, dt, dev)
        dist.all_reduce(dy_out)
        torch.cuda.synchronize(dev)
        dy_hash = _tensor_sha256(torch, dy_out)
        (ref_dir / f"{phase}_{dt_name}_dy_r{rank}.sha256").write_text(dy_hash, encoding="utf-8")

        # 2) Random bounded inputs: verified against exact FP32 sum and saved Default output.
        rn_out = _make_random_input(torch, rand_n, rank, dt, dev)
        dist.all_reduce(rn_out)
        torch.cuda.synchronize(dev)
        rn_hash = _tensor_sha256(torch, rn_out)
        (ref_dir / f"{phase}_{dt_name}_rn_r{rank}.sha256").write_text(rn_hash, encoding="utf-8")

        dist.barrier()

        if rank != 0:
            continue

        dy_hashes = [
            (ref_dir / f"{phase}_{dt_name}_dy_r{r}.sha256").read_text(encoding="utf-8").strip()
            for r in range(world_size)
        ]
        rn_hashes = [
            (ref_dir / f"{phase}_{dt_name}_rn_r{r}.sha256").read_text(encoding="utf-8").strip()
            for r in range(world_size)
        ]
        dy_cross_ok = len(set(dy_hashes)) == 1
        rn_cross_ok = len(set(rn_hashes)) == 1

        # Recompute exact FP32 ground truth locally on rank 0 using deterministic per-rank seeds.
        dy_ref_fp32 = torch.zeros((dyadic_n,), device=dev, dtype=torch.float32)
        rn_ref_fp32 = torch.zeros((rand_n,), device=dev, dtype=torch.float32)
        for r in range(world_size):
            dy_ref_fp32.add_(_make_dyadic_input(torch, dyadic_n, r, dt, dev).float())
            rn_ref_fp32.add_(_make_random_input(torch, rand_n, r, dt, dev).float())
        dy_exact_ref = dy_ref_fp32.to(dt)
        dy_exact_ok = bool(torch.equal(dy_out.view(torch.int16), dy_exact_ref.view(torch.int16)))
        fp32_max_err = float((rn_out.float() - rn_ref_fp32).abs().max().item())

        ref_file = ref_dir / f"default_{dt_name}.pt"
        vs_default_dyadic_exact = True
        vs_default_max_diff = 0.0
        missing_ref = False

        if phase == "default":
            torch.save({"dyadic": dy_out.cpu(), "random": rn_out.cpu()}, ref_file)
        else:
            if not ref_file.is_file():
                missing_ref = True
                vs_default_dyadic_exact = False
                vs_default_max_diff = float("nan")
            else:
                try:
                    saved = torch.load(ref_file, map_location="cpu", weights_only=True)
                except TypeError:
                    saved = torch.load(ref_file, map_location="cpu")
                def_dy = saved["dyadic"].to(dev)
                def_rn = saved["random"].to(dev)
                vs_default_dyadic_exact = bool(torch.equal(dy_out.view(torch.int16), def_dy.view(torch.int16)))
                vs_default_max_diff = float((rn_out.float() - def_rn.float()).abs().max().item())

        ok_dt = (
            not missing_ref
            and dy_cross_ok
            and dy_exact_ok
            and rn_cross_ok
            and math.isfinite(fp32_max_err)
            and fp32_max_err <= tol
            and vs_default_dyadic_exact
            and math.isfinite(vs_default_max_diff)
            and vs_default_max_diff <= tol
        )
        report[dt_name] = {
            "ok": ok_dt,
            "dyadic_bit_exact": dy_exact_ok and vs_default_dyadic_exact,
            "cross_rank_bit_exact": dy_cross_ok and rn_cross_ok,
            "fp32_max_err": round(fp32_max_err, 6),
            "vs_default_max_diff": round(vs_default_max_diff, 6) if math.isfinite(vs_default_max_diff) else None,
            "tol": tol,
        }
        if not ok_dt:
            errors.append(
                f"{dt_name} parity failed (missing_ref={missing_ref}, dyadic_exact={dy_exact_ok and vs_default_dyadic_exact}, "
                f"cross_rank={dy_cross_ok and rn_cross_ok}, fp32_err={fp32_max_err:.5f}, "
                f"vs_default_diff={vs_default_max_diff}, tol={tol})"
            )

    return len(errors) == 0, report, ("; ".join(errors) if errors else None)


def _bench_allreduce_sizes(
    torch,
    dist,
    *,
    sizes: list[tuple[str, int]],
    dtype_name: str,
    iters: int,
    warmup: int,
    world_size: int,
    dev,
) -> list[dict[str, Any]]:
    dt = torch.bfloat16 if dtype_name == "bf16" else torch.float16
    elem_bytes = 2
    busbw_factor = 2.0 * (world_size - 1) / float(world_size)
    rows: list[dict[str, Any]] = []

    for size_name, nbytes in sizes:
        numel = max(16, nbytes // elem_bytes)
        actual_bytes = numel * elem_bytes
        x = torch.randn(numel, dtype=dt, device=dev) * 0.01
        for _ in range(warmup):
            dist.all_reduce(x)
        torch.cuda.synchronize(dev)
        dist.barrier()

        e0 = torch.cuda.Event(enable_timing=True)
        e1 = torch.cuda.Event(enable_timing=True)
        samples_us: list[float] = []
        for _ in range(iters):
            e0.record()
            dist.all_reduce(x)
            e1.record()
            e1.synchronize()
            samples_us.append(float(e0.elapsed_time(e1)) * 1000.0)
        dist.barrier()

        med_us = float(statistics.median(samples_us))
        min_us = float(min(samples_us))
        busbw = (busbw_factor * actual_bytes) / (max(med_us, 1e-6) * 1e3)
        rows.append(
            {
                "size_name": size_name,
                "bytes": actual_bytes,
                "median_us": round(med_us, 2),
                "min_us": round(min_us, 2),
                "busbw_gbs": round(busbw, 2),
            }
        )
        del x
    return rows


def _rank_worker(rank: int, cfg: dict[str, Any]) -> None:
    import torch  # type: ignore
    import torch.distributed as dist  # type: ignore

    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(cfg["port"])
    world_size = int(cfg["world_size"])
    phase = str(cfg["phase"])
    ref_dir = Path(cfg["ref_dir"])
    result_path = Path(cfg["result_json"])

    torch.cuda.set_device(rank)
    dev = torch.device(f"cuda:{rank}")
    payload: dict[str, Any] = {"ok": False, "phase": phase, "error": None}
    pg_ready = False

    try:
        _init_pg(dist, torch, rank, world_size, dev)
        pg_ready = True

        # Trigger NCCL communicator init & graph dump immediately.
        init_t = torch.ones(16, dtype=torch.bfloat16, device=dev)
        dist.all_reduce(init_t)
        torch.cuda.synchronize(dev)

        int8_ag_ok = True
        int8_ag_err: str | None = None
        bcast_ok = True
        bcast_err: str | None = None

        if phase == "validate":
            # 1) ncclAllGather(ncclInt8) + bf16 AllGather (the exact collective broken by raw NCCL_ALGO=Tree!)
            try:
                x_i8 = torch.full((4096,), rank + 1, dtype=torch.int8, device=dev)
                out_i8 = torch.empty((world_size, 4096), dtype=torch.int8, device=dev)
                dist.all_gather_into_tensor(out_i8, x_i8)
                torch.cuda.synchronize(dev)
                for r in range(world_size):
                    if not bool((out_i8[r] == (r + 1)).all().item()):
                        raise RuntimeError(f"int8 AllGather constant check mismatch at slice {r}")

                pat_i8 = ((torch.arange(8192, device=dev, dtype=torch.int32) + rank * 7) % 127).to(torch.int8)
                out_pat = torch.empty((world_size, 8192), dtype=torch.int8, device=dev)
                dist.all_gather_into_tensor(out_pat, pat_i8)
                torch.cuda.synchronize(dev)
                for r in range(world_size):
                    exp = ((torch.arange(8192, device=dev, dtype=torch.int32) + r * 7) % 127).to(torch.int8)
                    if not bool(torch.equal(out_pat[r], exp)):
                        raise RuntimeError(f"int8 AllGather pattern check mismatch at slice {r}")

                x_bf = torch.full((8, 16384), float(rank + 1) * 0.5, dtype=torch.bfloat16, device=dev)
                out_bf = torch.empty((world_size, 8, 16384), dtype=torch.bfloat16, device=dev)
                dist.all_gather_into_tensor(out_bf, x_bf)
                torch.cuda.synchronize(dev)
                for r in range(world_size):
                    if not bool((out_bf[r] == float(r + 1) * 0.5).all().item()):
                        raise RuntimeError(f"bf16 AllGather check mismatch at slice {r}")
            except Exception as exc:
                int8_ag_ok = False
                int8_ag_err = f"{type(exc).__name__}: {exc}"

            # 2) ncclBroadcast (int32, int8, bf16 from src=0 and src=world_size-1)
            try:
                xb_i32 = torch.full((4096,), 73 if rank == 0 else 0, dtype=torch.int32, device=dev)
                dist.broadcast(xb_i32, src=0)
                torch.cuda.synchronize(dev)
                if not bool((xb_i32 == 73).all().item()):
                    raise RuntimeError("int32 Broadcast mismatch from src=0")

                xb_i8 = torch.full((4096,), 42 if rank == 0 else 0, dtype=torch.int8, device=dev)
                dist.broadcast(xb_i8, src=0)
                torch.cuda.synchronize(dev)
                if not bool((xb_i8 == 42).all().item()):
                    raise RuntimeError("int8 Broadcast mismatch from src=0")

                last_src = world_size - 1
                xb_bf = torch.full((4096,), 3.25 if rank == last_src else 0.0, dtype=torch.bfloat16, device=dev)
                dist.broadcast(xb_bf, src=last_src)
                torch.cuda.synchronize(dev)
                if not bool((xb_bf == 3.25).all().item()):
                    raise RuntimeError(f"bf16 Broadcast mismatch from src={last_src}")
            except Exception as exc:
                bcast_ok = False
                bcast_err = f"{type(exc).__name__}: {exc}"

            # Aggregate per-rank pass/fail cleanly via local ref_dir files (no extra NCCL ReduceOp.MIN needed).
            (ref_dir / f"validate_checks_r{rank}.json").write_text(
                json.dumps(
                    {
                        "int8_allgather_ok": int8_ag_ok,
                        "int8_allgather_error": int8_ag_err,
                        "broadcast_ok": bcast_ok,
                        "broadcast_error": bcast_err,
                    }
                ),
                encoding="utf-8",
            )
            dist.barrier()
            if rank == 0:
                per_rank = [
                    json.loads((ref_dir / f"validate_checks_r{r}.json").read_text(encoding="utf-8"))
                    for r in range(world_size)
                ]
                int8_ag_ok = all(bool(p.get("int8_allgather_ok")) for p in per_rank)
                int8_ag_err = next((p.get("int8_allgather_error") for p in per_rank if p.get("int8_allgather_error")), None)
                bcast_ok = all(bool(p.get("broadcast_ok")) for p in per_rank)
                bcast_err = next((p.get("broadcast_error") for p in per_rank if p.get("broadcast_error")), None)

        parity_ok, parity_report, parity_err = _run_parity_checks(
            torch,
            dist,
            rank=rank,
            world_size=world_size,
            dev=dev,
            phase=phase,
            ref_dir=ref_dir,
        )

        rows = _bench_allreduce_sizes(
            torch,
            dist,
            sizes=[(str(s[0]), int(s[1])) for s in cfg["sizes"]],
            dtype_name=str(cfg["dtype"]),
            iters=int(cfg["iters"]),
            warmup=int(cfg["warmup"]),
            world_size=world_size,
            dev=dev,
        )

        payload = {
            "ok": True,
            "phase": phase,
            "error": None,
            "parity_ok": parity_ok,
            "parity_error": parity_err,
            "parity": parity_report,
            "rows": rows,
        }
        if phase == "validate":
            payload["int8_allgather_ok"] = int8_ag_ok
            payload["int8_allgather_error"] = int8_ag_err
            payload["broadcast_ok"] = bcast_ok
            payload["broadcast_error"] = bcast_err

        if rank == 0:
            result_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    except Exception as exc:
        if rank == 0:
            payload = {"ok": False, "phase": phase, "error": f"{type(exc).__name__}: {exc}"}
            try:
                result_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
            except OSError:
                pass
        raise
    finally:
        if pg_ready:
            try:
                dist.destroy_process_group()
            except Exception:
                pass


def _worker_main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="frieza.nccl_tune")
    ap.add_argument("--_worker", action="store_true", required=True)
    ap.add_argument("--phase", choices=["default", "tree", "validate"], required=True)
    ap.add_argument("--world-size", type=int, required=True)
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--sizes-json", required=True)
    ap.add_argument("--dtype", choices=["bf16", "fp16"], default="bf16")
    ap.add_argument("--iters", type=int, default=25)
    ap.add_argument("--warmup", type=int, default=8)
    ap.add_argument("--result-json", required=True)
    ap.add_argument("--ref-dir", required=True)
    args = ap.parse_args(argv)

    import torch  # type: ignore
    import torch.multiprocessing as mp  # type: ignore

    if not torch.cuda.is_available():
        Path(args.result_json).write_text(
            json.dumps({"ok": False, "phase": args.phase, "error": "CUDA is not available in this Python environment."}, indent=2) + "\n",
            encoding="utf-8",
        )
        return 1
    vis_count = int(torch.cuda.device_count())
    if vis_count < args.world_size:
        Path(args.result_json).write_text(
            json.dumps(
                {
                    "ok": False,
                    "phase": args.phase,
                    "error": f"Expected {args.world_size} visible CUDA GPU(s), found {vis_count}.",
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        return 1

    cfg = {
        "phase": args.phase,
        "world_size": args.world_size,
        "port": args.port,
        "sizes": json.loads(args.sizes_json),
        "dtype": args.dtype,
        "iters": args.iters,
        "warmup": args.warmup,
        "result_json": args.result_json,
        "ref_dir": args.ref_dir,
    }
    mp.spawn(_rank_worker, args=(cfg,), nprocs=args.world_size, join=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(_worker_main())
