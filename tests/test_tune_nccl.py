"""Unit tests for O56-11a (`frieza tune-nccl`), XML rewriting, gating, env/docker integration, wizard, and privacy/lint."""
from __future__ import annotations

from contextlib import redirect_stderr, redirect_stdout
import io
import json
from pathlib import Path
import re
import sys
import tempfile
import unittest
from unittest.mock import patch
import xml.etree.ElementTree as ET

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
sys.path.insert(0, str(SRC_DIR))

from frieza.cli import _render_tune_nccl_result, build_docker_args, build_env_profile, build_parser, main
from frieza.nccl_tune import (
    CONTAINER_NCCL_GRAPH_PATH,
    evaluate_tune_nccl_decision,
    inspect_nccl_graph_xml,
    parse_nccl_graph_summary,
    parse_payload_sizes,
    resolve_tune_nccl_gpus,
    revert_nccl_graph,
    rewrite_nccl_graph_xml,
    run_tune_nccl,
    select_gate_size,
)
from frieza.probe import build_eligibility_matrix
from frieza.ui import UI, visible_len
from frieza.wizard import WizardSession, build_wizard_items

SAMPLE_TP4_XML = """<graphs version="1">
  <graph id="0" pattern="4" crossnic="0" nchannels="4" speedintra="12" speedinter="12" latencyinter="0" typeintra="PHB" typeinter="PIX" samechannels="0">
    <channel>
      <gpu dev="0" rank="0"/>
      <gpu dev="0x5" rank="1"/>
      <gpu dev="0x7" rank="2"/>
      <gpu dev="0x8" rank="3"/>
    </channel>
    <channel>
      <gpu dev="0" rank="0"/>
      <gpu dev="0x5" rank="1"/>
      <gpu dev="0x7" rank="2"/>
      <gpu dev="0x8" rank="3"/>
    </channel>
    <channel>
      <gpu dev="0" rank="0"/>
      <gpu dev="0x8" rank="3"/>
      <gpu dev="0x7" rank="2"/>
      <gpu dev="0x5" rank="1"/>
    </channel>
    <channel>
      <gpu dev="0" rank="0"/>
      <gpu dev="0x8" rank="3"/>
      <gpu dev="0x7" rank="2"/>
      <gpu dev="0x5" rank="1"/>
    </channel>
  </graph>
  <graph id="1" pattern="1" crossnic="0" nchannels="4" speedintra="20" speedinter="15" latencyinter="0" typeintra="PHB" typeinter="PIX" samechannels="0">
    <channel>
      <gpu dev="0" rank="0"/>
      <gpu dev="0x5" rank="1"/>
      <gpu dev="0x7" rank="2"/>
      <gpu dev="0x8" rank="3"/>
    </channel>
    <channel>
      <gpu dev="0x5" rank="1"/>
      <gpu dev="0" rank="0"/>
      <gpu dev="0x8" rank="3"/>
      <gpu dev="0x7" rank="2"/>
    </channel>
    <channel>
      <gpu dev="0x7" rank="2"/>
      <gpu dev="0x8" rank="3"/>
      <gpu dev="0" rank="0"/>
      <gpu dev="0x5" rank="1"/>
    </channel>
    <channel>
      <gpu dev="0x8" rank="3"/>
      <gpu dev="0x7" rank="2"/>
      <gpu dev="0x5" rank="1"/>
      <gpu dev="0" rank="0"/>
    </channel>
  </graph>
  <graph id="4" pattern="6" crossnic="0" nchannels="0" speedintra="0" speedinter="0" latencyinter="0" typeintra="LOC" typeinter="LOC" samechannels="0"/>
  <graph id="2" pattern="3" crossnic="0" nchannels="0" speedintra="0" speedinter="0" latencyinter="0" typeintra="LOC" typeinter="LOC" samechannels="0"/>
  <graph id="3" pattern="5" crossnic="0" nchannels="0" speedintra="0" speedinter="0" latencyinter="0" typeintra="LOC" typeinter="LOC" samechannels="0"/>
</graphs>
"""


def _make_graph_xml(
    devs: tuple[int, ...],
    *,
    ring_si: str = "12",
    ring_se: str = "12",
    tree_si: str = "20",
    tree_se: str = "15",
    ring_nch: str = "4",
    tree_nch: str = "4",
    include_ring: bool = True,
    include_tree: bool = True,
) -> str:
    gpu_lines = "\n".join(f'      <gpu dev="{hex(d) if d else "0"}" rank="{r}"/>' for r, d in enumerate(devs))
    parts = ['<graphs version="1">']
    if include_ring:
        if int(ring_nch) > 0:
            parts.append(
                f'  <graph id="0" pattern="4" crossnic="0" nchannels="{ring_nch}" speedintra="{ring_si}" speedinter="{ring_se}" latencyinter="0" typeintra="PHB" typeinter="PIX" samechannels="0">\n'
                f"    <channel>\n{gpu_lines}\n    </channel>\n  </graph>"
            )
        else:
            parts.append(
                f'  <graph id="0" pattern="4" crossnic="0" nchannels="0" speedintra="{ring_si}" speedinter="{ring_se}" latencyinter="0" typeintra="LOC" typeinter="LOC" samechannels="0"/>'
            )
    if include_tree:
        if int(tree_nch) > 0:
            parts.append(
                f'  <graph id="1" pattern="1" crossnic="0" nchannels="{tree_nch}" speedintra="{tree_si}" speedinter="{tree_se}" latencyinter="0" typeintra="PHB" typeinter="PIX" samechannels="0">\n'
                f"    <channel>\n{gpu_lines}\n    </channel>\n  </graph>"
            )
        else:
            parts.append(
                f'  <graph id="1" pattern="1" crossnic="0" nchannels="0" speedintra="{tree_si}" speedinter="{tree_se}" latencyinter="0" typeintra="LOC" typeinter="LOC" samechannels="0"/>'
            )
    parts.append("</graphs>\n")
    return "\n".join(parts)


def _make_phase_rows(us_map: dict[str, float], world_size: int = 4) -> list[dict]:
    sizes = parse_payload_sizes(None)
    factor = 2.0 * (world_size - 1) / float(world_size)
    rows = []
    for nm, nb in sizes:
        us = us_map.get(nm, 500.0)
        rows.append(
            {
                "size_name": nm,
                "bytes": nb,
                "median_us": us,
                "min_us": round(us * 0.96, 2),
                "busbw_gbs": round((factor * nb) / (us * 1e3), 2),
            }
        )
    return rows


class TestNCCLGraphXML(unittest.TestCase):
    def test_rewrite_tp4_matches_reference_semantics_and_preserves_ring_legality(self):
        out_xml, meta = rewrite_nccl_graph_xml(SAMPLE_TP4_XML)
        self.assertEqual(meta["world_size"], 4)
        self.assertEqual(meta["devs"], [0, 5, 7, 8])
        self.assertEqual(meta["ring_speedintra_before"], 12.0)
        self.assertEqual(meta["ring_speedintra_after"], 5.0)
        self.assertEqual(meta["ring_speedinter_before"], 12.0)
        self.assertEqual(meta["ring_speedinter_after"], 5.0)
        self.assertEqual(meta["tree_speedintra"], 20.0)
        self.assertEqual(meta["tree_speedinter"], 15.0)

        root = ET.fromstring(out_xml)
        graphs = {g.attrib["id"]: g for g in root.findall("graph")}
        # Ring: ONLY speedintra and speedinter changed, channels & other attrs preserved
        ring = graphs["0"]
        self.assertEqual(ring.attrib["pattern"], "4")
        self.assertEqual(ring.attrib["nchannels"], "4")
        self.assertEqual(ring.attrib["speedintra"], "5")
        self.assertEqual(ring.attrib["speedinter"], "5")
        self.assertEqual(ring.attrib["typeintra"], "PHB")
        self.assertEqual(ring.attrib["typeinter"], "PIX")
        self.assertEqual(len(ring.findall("channel")), 4)
        ch0_gpus = [(g.attrib["dev"], g.attrib["rank"]) for g in ring.findall("channel")[0].findall("gpu")]
        self.assertEqual(ch0_gpus, [("0", "0"), ("0x5", "1"), ("0x7", "2"), ("0x8", "3")])

        # Tree & empty auxiliary graphs untouched
        tree = graphs["1"]
        self.assertEqual(tree.attrib["speedintra"], "20")
        self.assertEqual(tree.attrib["speedinter"], "15")
        self.assertEqual(len(tree.findall("channel")), 4)
        self.assertEqual(graphs["2"].attrib["nchannels"], "0")
        self.assertEqual(graphs["3"].attrib["nchannels"], "0")
        self.assertEqual(graphs["4"].attrib["nchannels"], "0")

    def test_rewrite_preserves_zero_inter_and_proportional_scaling_across_tp_sizes(self):
        # Single-node zero speedinter stays 0; high speedintra capped by tree_ratio_cap
        xml_zero_inter = _make_graph_xml((0, 1), ring_si="48", ring_se="0", tree_si="20", tree_se="0")
        rewritten, meta = rewrite_nccl_graph_xml(xml_zero_inter)
        self.assertEqual(meta["ring_speedinter_after"], 0.0)
        self.assertGreater(meta["ring_speedintra_after"], 0.0)
        self.assertLessEqual(meta["ring_speedintra_after"], 7.0)
        self.assertIn('speedinter="0"', rewritten)

        # Low positive Ring speeds stay strictly positive (never 0, keeping Ring legal for int8 AG/Bcast)
        for low_si in ("2", "1", "0.5"):
            xml_low = _make_graph_xml((0, 1, 2, 3), ring_si=low_si, ring_se=low_si, tree_si="20", tree_se="15")
            _, m_low = rewrite_nccl_graph_xml(xml_low)
            self.assertGreater(m_low["ring_speedintra_after"], 0.0, low_si)
            self.assertLess(m_low["ring_speedintra_after"], float(low_si), low_si)
            self.assertGreater(m_low["ring_speedinter_after"], 0.0, low_si)

        # TP=2, TP=4, TP=6, TP=8 all parse and rewrite cleanly
        for devs in ((0, 1), (0, 5, 7, 8), (0, 1, 2, 3, 4, 5), (0, 1, 2, 3, 4, 5, 6, 7)):
            _, m = rewrite_nccl_graph_xml(_make_graph_xml(devs))
            self.assertEqual(m["world_size"], len(devs))
            self.assertEqual(m["devs"], list(devs))

    def test_malformed_xml_and_no_ring_or_no_tree_rejected_fail_closed(self):
        bad_cases = [
            ("", "empty"),
            ("<graphs><graph id='0'", "malformed"),
            ("<topology version='1'/>", "wrong root"),
            ("<graphs version='1'/>", "no graph children"),
            ('<!DOCTYPE foo [<!ENTITY x "y">]><graphs version="1"/>', "doctype"),
            (_make_graph_xml((0, 1), include_ring=False), "no ring graph"),
            (_make_graph_xml((0, 1), ring_nch="0"), "zero ring channels"),
            (_make_graph_xml((0, 1), ring_si="0", ring_se="0"), "zero ring speed"),
            (_make_graph_xml((0, 1), include_tree=False), "no tree graph"),
            (_make_graph_xml((0, 1), tree_nch="0"), "zero tree channels"),
            (_make_graph_xml((0, 1), ring_si="notanumber"), "bad numeric attr"),
            (_make_graph_xml((0, 1), ring_si="-5"), "negative speed"),
            (_make_graph_xml((0, 1), ring_si="NaN"), "NaN speed"),
        ]
        for xml_text, label in bad_cases:
            with self.assertRaises(ValueError, msg=f"Expected ValueError for {label}"):
                rewrite_nccl_graph_xml(xml_text)

        # Inconsistent rank-to-dev across channels rejected
        inconsistent = (
            '<graphs version="1">'
            '<graph id="0" pattern="4" nchannels="2" speedintra="12" speedinter="12">'
            '<channel><gpu dev="0" rank="0"/><gpu dev="1" rank="1"/></channel>'
            '<channel><gpu dev="0" rank="0"/><gpu dev="2" rank="1"/></channel>'
            "</graph>"
            '<graph id="1" pattern="1" nchannels="1" speedintra="20" speedinter="15">'
            '<channel><gpu dev="0" rank="0"/><gpu dev="1" rank="1"/></channel>'
            "</graph></graphs>"
        )
        with self.assertRaises(ValueError):
            parse_nccl_graph_summary(inconsistent)


class TestSizesAndGpuSelection(unittest.TestCase):
    def test_payload_size_parsing_and_gate_selection(self):
        default_sz = parse_payload_sizes("")
        self.assertEqual([s[0] for s in default_sz], ["4MB", "8MB", "12MB", "16MB", "24MB", "33MB"])
        for _, nb in default_sz:
            self.assertEqual(nb % 16, 0)
        self.assertEqual(select_gate_size(default_sz)[0], "33MB")

        custom = parse_payload_sizes("16MB, 8, 33.03MB, 4MiB")
        self.assertEqual([s[0] for s in custom], ["4MB", "8MB", "16MB", "33.03MB"])
        self.assertEqual(select_gate_size(custom)[0], "33.03MB")

        no_33 = parse_payload_sizes("4,8,16")
        self.assertEqual(select_gate_size(no_33)[0], "16MB")

        for bad in ("0", "-4", "abc", "999", "NaN", " , "):
            with self.assertRaises(ValueError, msg=f"Expected ValueError for {bad!r}"):
                parse_payload_sizes(bad)

    def test_gpu_resolution_tp2_4_6_8_and_nvlink_adjacency(self):
        self.assertEqual(resolve_tune_nccl_gpus("0,5,7,8"), (0, 5, 7, 8))
        self.assertEqual(resolve_tune_nccl_gpus("0,1"), (0, 1))
        self.assertEqual(resolve_tune_nccl_gpus("0,1,2,3,4,5"), (0, 1, 2, 3, 4, 5))
        self.assertEqual(resolve_tune_nccl_gpus("0,1,2,3,4,5,6,7"), (0, 1, 2, 3, 4, 5, 6, 7))

        # Auto-select orders NVLink pairs adjacent and picks largest supported TP size
        auto6 = resolve_tune_nccl_gpus("", auto_gpus=(0, 1, 5, 6, 7, 8), nvlink_pairs=[(0, 5), (1, 6), (7, 8)])
        self.assertEqual(auto6, (0, 5, 1, 6, 7, 8))
        auto5 = resolve_tune_nccl_gpus("", auto_gpus=(0, 1, 2, 3, 4), nvlink_pairs=[(0, 2), (1, 3)])
        self.assertEqual(auto5, (0, 2, 1, 3))

        for bad in ("0", "0,1,2", "0,1,2,3,4", "0,0"):
            with self.assertRaises(ValueError, msg=f"Expected ValueError for --gpus {bad!r}"):
                resolve_tune_nccl_gpus(bad)
        with self.assertRaises(ValueError):
            resolve_tune_nccl_gpus("", auto_gpus=(0,), nvlink_pairs=[])


class TestTuneNCCLGatingAndWorkflow(unittest.TestCase):
    def _runner_factory(
        self,
        *,
        def_33_us: float = 1833.0,
        tree_33_us: float = 1295.0,
        graph_33_us: float = 1300.0,
        dumped_xml: str | None = SAMPLE_TP4_XML,
        tree_parity_ok: bool = True,
        val_parity_ok: bool = True,
        int8_ag_ok: bool = True,
        broadcast_ok: bool = True,
    ):
        calls: list[dict] = []

        def _runner(phase, *, gpu_ids, sizes, dtype, iters, warmup, env_overrides, ref_dir, result_path, use_p2p_sys):
            calls.append({"phase": phase, "env": dict(env_overrides), "gpu_ids": gpu_ids})
            if phase == "default":
                if dumped_xml is not None and "NCCL_GRAPH_DUMP_FILE" in env_overrides:
                    Path(env_overrides["NCCL_GRAPH_DUMP_FILE"]).write_text(dumped_xml, encoding="utf-8")
                return {
                    "ok": True,
                    "phase": "default",
                    "parity_ok": True,
                    "rows": _make_phase_rows({"4MB": 280.0, "8MB": 510.0, "12MB": 740.0, "16MB": 960.0, "24MB": 1390.0, "33MB": def_33_us}),
                }
            if phase == "tree":
                return {
                    "ok": True,
                    "phase": "tree",
                    "parity_ok": tree_parity_ok,
                    "parity_error": None if tree_parity_ok else "bf16 dyadic mismatch",
                    "rows": _make_phase_rows({"4MB": 260.0, "8MB": 440.0, "12MB": 610.0, "16MB": 760.0, "24MB": 1030.0, "33MB": tree_33_us}),
                }
            if phase == "validate":
                return {
                    "ok": True,
                    "phase": "validate",
                    "int8_allgather_ok": int8_ag_ok,
                    "int8_allgather_error": None if int8_ag_ok else "ncclInvalidUsage on ncclAllGather(ncclInt8)",
                    "broadcast_ok": broadcast_ok,
                    "broadcast_error": None if broadcast_ok else "ncclBroadcast failed",
                    "parity_ok": val_parity_ok,
                    "parity_error": None if val_parity_ok else "fp16 mismatch",
                    "rows": _make_phase_rows({"4MB": 265.0, "8MB": 445.0, "12MB": 615.0, "16MB": 765.0, "24MB": 1040.0, "33MB": graph_33_us}),
                }
            raise AssertionError(f"Unexpected phase {phase}")

        return _runner, calls

    def test_happy_path_writes_validated_graph_and_checks_env_isolation(self):
        with tempfile.TemporaryDirectory() as td:
            out_p = Path(td) / "nccl_graph.xml"
            runner, calls = self._runner_factory(def_33_us=1833.0, tree_33_us=1295.0, graph_33_us=1300.0)
            with patch("frieza.nccl_tune.read_xid_count", return_value=0):
                res = run_tune_nccl((0, 5, 7, 8), out_path=out_p, min_gain_pct=5.0, phase_runner=runner)

            self.assertTrue(res["enabled"])
            self.assertEqual(res["status"], "enabled")
            self.assertTrue(out_p.is_file())
            self.assertTrue(res["int8_allgather_ok"])
            self.assertTrue(res["broadcast_ok"])
            self.assertTrue(res["parity_ok"])
            self.assertGreater(res["gain_pct"], 40.0)
            self.assertEqual([c["phase"] for c in calls], ["default", "tree", "validate"])
            # Validate phase MUST set NCCL_GRAPH_FILE and NEVER set NCCL_ALGO
            self.assertIn("NCCL_GRAPH_FILE", calls[2]["env"])
            self.assertNotIn("NCCL_ALGO", calls[2]["env"])
            # Saved XML has rewritten Ring speeds and intact channels
            info = inspect_nccl_graph_xml(out_p)
            assert info is not None
            self.assertEqual(info["ring_speedintra"], 5.0)
            self.assertEqual(info["ring_speedinter"], 5.0)
            self.assertEqual(info["tree_speedintra"], 20.0)
            self.assertEqual(info["devs"], [0, 5, 7, 8])

    def test_int8_allgather_and_broadcast_failure_gate_fail_closed(self):
        with tempfile.TemporaryDirectory() as td:
            out_p = Path(td) / "nccl_graph.xml"
            runner_ag, _ = self._runner_factory(int8_ag_ok=False)
            with patch("frieza.nccl_tune.read_xid_count", return_value=0):
                res_ag = run_tune_nccl((0, 5, 7, 8), out_path=out_p, phase_runner=runner_ag)
            self.assertFalse(res_ag["enabled"])
            self.assertEqual(res_ag["status"], "fallback_stock")
            self.assertFalse(out_p.exists())
            self.assertTrue(any("ncclAllGather(ncclInt8)" in r for r in res_ag["reasons"]))

            runner_bc, _ = self._runner_factory(broadcast_ok=False)
            with patch("frieza.nccl_tune.read_xid_count", return_value=0):
                res_bc = run_tune_nccl((0, 5, 7, 8), out_path=out_p, phase_runner=runner_bc)
            self.assertFalse(res_bc["enabled"])
            self.assertFalse(out_p.exists())
            self.assertTrue(any("ncclBroadcast" in r for r in res_bc["reasons"]))

    def test_threshold_fallback_strict_win_and_existing_file_safety(self):
        with tempfile.TemporaryDirectory() as td:
            out_p = Path(td) / "nccl_graph.xml"
            # +3.5% gain fails default 5.0% threshold
            runner_low, _ = self._runner_factory(def_33_us=1035.0, tree_33_us=1000.0, graph_33_us=1000.0)
            with patch("frieza.nccl_tune.read_xid_count", return_value=0):
                res_low = run_tune_nccl((0, 5, 7, 8), out_path=out_p, min_gain_pct=5.0, phase_runner=runner_low)
            self.assertFalse(res_low["enabled"])
            self.assertEqual(res_low["status"], "fallback_stock")
            self.assertFalse(out_p.exists())
            self.assertTrue(any("keeping stock NCCL active" in r for r in res_low["reasons"]))

            # Same +3.5% passes when --min-gain-pct 2.0
            with patch("frieza.nccl_tune.read_xid_count", return_value=0):
                res_pass = run_tune_nccl((0, 5, 7, 8), out_path=out_p, min_gain_pct=2.0, phase_runner=runner_low)
            self.assertTrue(res_pass["enabled"])
            self.assertTrue(out_p.is_file())
            orig_content = out_p.read_text(encoding="utf-8")

            # Exact tie fails closed even at min_gain_pct=0.0 AND does not overwrite existing file
            runner_tie, _ = self._runner_factory(def_33_us=1000.0, tree_33_us=1000.0, graph_33_us=1000.0)
            with patch("frieza.nccl_tune.read_xid_count", return_value=0):
                res_tie = run_tune_nccl((0, 5, 7, 8), out_path=out_p, min_gain_pct=0.0, phase_runner=runner_tie)
            self.assertFalse(res_tie["enabled"])
            self.assertEqual(out_p.read_text(encoding="utf-8"), orig_content)
            self.assertTrue(any("--revert" in n for n in res_tie["notes"]))

    def test_parity_xid_and_bad_xml_dump_fail_closed(self):
        with tempfile.TemporaryDirectory() as td:
            out_p = Path(td) / "nccl_graph.xml"
            # Parity failure in Tree skips validate phase and fails closed
            runner_par, calls_par = self._runner_factory(tree_parity_ok=False)
            with patch("frieza.nccl_tune.read_xid_count", return_value=0):
                res_par = run_tune_nccl((0, 5, 7, 8), out_path=out_p, phase_runner=runner_par)
            self.assertFalse(res_par["enabled"])
            self.assertEqual([c["phase"] for c in calls_par], ["default", "tree"])
            self.assertFalse(out_p.exists())

            # New Xid fails closed even when Tree wins
            runner_ok, _ = self._runner_factory()
            with patch("frieza.nccl_tune.read_xid_count", side_effect=[0, 1]):
                res_xid = run_tune_nccl((0, 5, 7, 8), out_path=out_p, phase_runner=runner_ok)
            self.assertFalse(res_xid["enabled"])
            self.assertEqual(res_xid["new_xids"], 1)
            self.assertFalse(out_p.exists())
            self.assertTrue(any("Xid" in r for r in res_xid["reasons"]))

            # Missing or no-Ring XML dump fails closed cleanly
            runner_no_ring, calls_nr = self._runner_factory(dumped_xml=_make_graph_xml((0, 5, 7, 8), include_ring=False))
            with patch("frieza.nccl_tune.read_xid_count", return_value=0):
                res_nr = run_tune_nccl((0, 5, 7, 8), out_path=out_p, phase_runner=runner_no_ring)
            self.assertFalse(res_nr["enabled"])
            self.assertEqual([c["phase"] for c in calls_nr], ["default", "tree"])
            self.assertFalse(out_p.exists())
            self.assertTrue(any("no active Ring graph" in r for r in res_nr["reasons"]))

            # Decision evaluator directly handles missing default/tree/validate cleanly
            dec = evaluate_tune_nccl_decision(
                {"ok": False, "error": "CUDA unavailable"},
                None,
                None,
                gate_size_name="33MB",
                min_gain_pct=5.0,
            )
            self.assertFalse(dec["enabled"])
            self.assertEqual(dec["status"], "fallback_stock")

    def test_busy_gpu_guard_missing_torch_and_subprocess_env_isolation(self):
        from unittest.mock import MagicMock
        from frieza.nccl_tune import _default_phase_runner

        # Busy GPU fails closed before touching torch/CUDA
        busy_rows = [{"index": 0, "compute_apps": [{"name": "vllm", "pid": 9001}]}]
        with patch("frieza.nccl_tune.query_gpus", return_value=(busy_rows, {})):
            with self.assertRaises(RuntimeError) as ctx:
                run_tune_nccl((0, 5, 7, 8), dry_run=False)
        self.assertIn("active compute workloads", str(ctx.exception))

        # Missing torch fails closed cleanly with helpful message
        with (
            patch("frieza.nccl_tune.query_gpus", return_value=([], {})),
            patch("frieza.nccl_tune.importlib.util.find_spec", return_value=None),
        ):
            with self.assertRaises(RuntimeError) as ctx2:
                run_tune_nccl((0, 5, 7, 8), dry_run=False)
        self.assertIn("PyTorch with CUDA is required", str(ctx2.exception))

        # Subprocess env strips inherited NCCL_ALGO / NCCL_GRAPH_FILE / NCCL_TOPO_FILE
        captured: dict = {}

        def fake_subproc(cmd, env=None, **_kw):
            captured["cmd"] = cmd
            captured["env"] = dict(env or {})
            res_idx = cmd.index("--result-json") + 1
            Path(cmd[res_idx]).write_text(json.dumps({"ok": True, "phase": "validate", "rows": []}), encoding="utf-8")
            return MagicMock(returncode=0, stdout="", stderr="")

        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            dirty_env = {
                "PATH": "/usr/bin",
                "NCCL_ALGO": "Tree",
                "NCCL_GRAPH_FILE": "/stale/graph.xml",
                "NCCL_GRAPH_DUMP_FILE": "/stale/dump.xml",
                "NCCL_TOPO_FILE": "/stale/topo.xml",
            }
            with (
                patch.dict("os.environ", dirty_env, clear=True),
                patch("frieza.nccl_tune.subprocess.run", side_effect=fake_subproc),
            ):
                res = _default_phase_runner(
                    "validate",
                    gpu_ids=(0, 5, 7, 8),
                    sizes=[("33MB", 33 * 1024 * 1024)],
                    dtype="bf16",
                    iters=5,
                    warmup=2,
                    env_overrides={"NCCL_GRAPH_FILE": str(td_p / "cand.xml")},
                    ref_dir=td_p,
                    result_path=td_p / "res.json",
                    use_p2p_sys=True,
                )
            self.assertTrue(res["ok"])
            cenv = captured["env"]
            self.assertNotIn("NCCL_ALGO", cenv)
            self.assertNotIn("NCCL_GRAPH_DUMP_FILE", cenv)
            self.assertNotIn("NCCL_TOPO_FILE", cenv)
            self.assertEqual(cenv["NCCL_GRAPH_FILE"], str(td_p / "cand.xml"))
            self.assertEqual(cenv["CUDA_DEVICE_ORDER"], "PCI_BUS_ID")
            self.assertEqual(cenv["CUDA_VISIBLE_DEVICES"], "0,5,7,8")
            self.assertEqual(cenv["NCCL_IB_DISABLE"], "1")
            self.assertEqual(cenv["NCCL_P2P_LEVEL"], "SYS")
            self.assertIn(str(SRC_DIR), cenv["PYTHONPATH"])

            # Non-zero exit code fails closed even if stale result JSON existed
            with (
                patch("frieza.nccl_tune.subprocess.run", return_value=MagicMock(returncode=1, stdout="", stderr="ncclInvalidUsage")),
            ):
                res_err = _default_phase_runner(
                    "validate",
                    gpu_ids=(0, 5),
                    sizes=[("4MB", 4 * 1024 * 1024)],
                    dtype="bf16",
                    iters=1,
                    warmup=0,
                    env_overrides={},
                    ref_dir=td_p,
                    result_path=td_p / "missing.json",
                    use_p2p_sys=False,
                )
            self.assertFalse(res_err["ok"])
            self.assertIn("ncclInvalidUsage", res_err["error"])


class TestEnvDockerCLIProbeAndWizard(unittest.TestCase):
    def _run_cli(self, argv: list[str]) -> tuple[int, str, str]:
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            rc = main(argv)
        return rc, out.getvalue(), err.getvalue()

    def test_env_and_docker_args_auto_export_and_mismatch_skip(self):
        fake_probe = {
            "gpus": [{"index": i, "is_3090": True} for i in (0, 1, 5, 6, 7, 8)],
            "topology": {
                "nvlink_pairs": [[0, 5], [1, 6], [7, 8]],
                "nvlink_pairs_count": 3,
                "p2p_ok_3090_pairs": 30,
                "p2p_total_3090_pairs": 30,
            },
            "p0_profile": {"active": True, "system_active": True},
            "host_audit": {},
        }
        rewritten, _ = rewrite_nccl_graph_xml(SAMPLE_TP4_XML)
        with tempfile.TemporaryDirectory() as td:
            gp = Path(td) / "nccl_graph.xml"
            gp.write_text(rewritten, encoding="utf-8")

            # Exact TP=4 match on GPUs (0, 5, 7, 8)
            env_match = build_env_profile("vllm", fake_probe, tp=4, gpus=(0, 5, 7, 8), nccl_graph_path=gp)
            self.assertEqual(env_match["env"].get("NCCL_GRAPH_FILE"), str(gp))
            self.assertIn("NCCL_ALGO", env_match["unset"])
            self.assertTrue(any("int8 AllGather/Broadcast" in n for n in env_match["notes"]))

            dk_match = build_docker_args(fake_probe, tp=4, gpus=(0, 5, 7, 8), engine="vllm", nccl_graph_path=gp)
            self.assertIn(f"-v {gp}:{CONTAINER_NCCL_GRAPH_PATH}:ro", dk_match["flags"])
            self.assertIn(f"-e NCCL_GRAPH_FILE={CONTAINER_NCCL_GRAPH_PATH}", dk_match["flags"])

            # Mismatch TP=2 on GPUs (1, 6) must NOT export TP=4 graph
            env_tp2 = build_env_profile("vllm", fake_probe, tp=2, gpus=(1, 6), nccl_graph_path=gp)
            self.assertNotIn("NCCL_GRAPH_FILE", env_tp2["env"])
            self.assertTrue(any("skipping for TP=2" in n for n in env_tp2["notes"]))

            dk_tp2 = build_docker_args(fake_probe, tp=2, gpus=(1, 6), engine="vllm", nccl_graph_path=gp)
            self.assertFalse(any("NCCL_GRAPH_FILE" in f for f in dk_tp2["flags"]))

            # Mismatch GPU subset at TP=4 (0, 5, 1, 6) must NOT export (0, 5, 7, 8) graph
            env_wrong_gpus = build_env_profile("vllm", fake_probe, tp=4, gpus=(0, 5, 1, 6), nccl_graph_path=gp)
            self.assertNotIn("NCCL_GRAPH_FILE", env_wrong_gpus["env"])

            # TP=1 never exports NCCL_GRAPH_FILE
            env_tp1 = build_env_profile("vllm", fake_probe, tp=1, gpus=(0,), nccl_graph_path=gp)
            self.assertNotIn("NCCL_GRAPH_FILE", env_tp1["env"])

            # Corrupt XML on disk is ignored cleanly (fail closed)
            gp.write_text("<broken", encoding="utf-8")
            env_bad = build_env_profile("vllm", fake_probe, tp=4, gpus=(0, 5, 7, 8), nccl_graph_path=gp)
            self.assertNotIn("NCCL_GRAPH_FILE", env_bad["env"])
            self.assertTrue(any("Ignored invalid NCCL graph file" in n for n in env_bad["notes"]))

    def test_cli_parsing_dry_run_revert_and_80col_render(self):
        ap = build_parser()
        ns = ap.parse_args(
            ["tune-nccl", "--dry-run", "--gpus", "0,5,7,8", "--out", "/tmp/g.xml", "--sizes", "4,8,16,33", "--min-gain-pct", "7.5", "--json"]
        )
        self.assertEqual(ns.cmd, "tune-nccl")
        self.assertTrue(ns.dry_run)
        self.assertEqual(ns.gpus, "0,5,7,8")
        self.assertEqual(ns.out, "/tmp/g.xml")
        self.assertEqual(ns.sizes, "4,8,16,33")
        self.assertEqual(ns.min_gain_pct, 7.5)
        self.assertTrue(ns.json)
        self.assertFalse(ns.revert)

        with tempfile.TemporaryDirectory() as td:
            out_p = Path(td) / "nccl_graph.xml"
            rc_d, out_d, _ = self._run_cli(
                ["--json", "--dry-run", "tune-nccl", "--gpus", "0,5,7,8", "--out", str(out_p), "--sizes", "4,8,12,16,24,33", "--min-gain-pct", "5"]
            )
            self.assertEqual(rc_d, 0)
            payload_d = json.loads(out_d)
            self.assertEqual(payload_d["status"], "dry-run")
            self.assertEqual(payload_d["gpus"], [0, 5, 7, 8])
            self.assertEqual(payload_d["gate_size"], "33MB")

            # Revert when absent -> not_found
            rc_r0, out_r0, _ = self._run_cli(["--json", "tune-nccl", "--revert", "--out", str(out_p)])
            self.assertEqual(rc_r0, 0)
            self.assertEqual(json.loads(out_r0)["status"], "not_found")

            # Create file, revert dry-run keeps it, real revert deletes it
            out_p.write_text(SAMPLE_TP4_XML, encoding="utf-8")
            res_rd = revert_nccl_graph(out_p, dry_run=True)
            self.assertEqual(res_rd["status"], "dry-run")
            self.assertTrue(out_p.is_file())
            rc_r1, out_r1, _ = self._run_cli(["--json", "tune-nccl", "--revert", "--out", str(out_p)])
            self.assertEqual(rc_r1, 0)
            self.assertEqual(json.loads(out_r1)["status"], "reverted")
            self.assertFalse(out_p.exists())

            # CLI exit code 1 on new Xids
            with patch(
                "frieza.cli.run_tune_nccl",
                return_value={
                    "status": "fallback_stock",
                    "enabled": False,
                    "gate_size": "33MB",
                    "min_gain_pct": 5.0,
                    "default_us": 1800.0,
                    "graph_us": 1300.0,
                    "gain_pct": 38.5,
                    "speedup_x": 1.385,
                    "int8_allgather_ok": True,
                    "broadcast_ok": True,
                    "parity_ok": True,
                    "new_xids": 1,
                    "rows": [],
                    "reasons": ["Detected 1 new kernel Xid(s)"],
                    "notes": ["Stock NCCL remains active."],
                },
            ):
                rc_x, _, _ = self._run_cli(["--json", "tune-nccl", "--gpus", "0,5,7,8"])
            self.assertEqual(rc_x, 1)

        # Render cards fit cleanly in 80 columns with zero em/en dashes
        ui = UI(color=False, ascii_only=True, width=80)
        for sample in (
            payload_d,
            {"status": "reverted", "message": "Removed tuned NCCL graph file; stock NCCL is now active."},
            {
                "status": "enabled",
                "enabled": True,
                "gate_size": "33MB",
                "min_gain_pct": 5.0,
                "default_us": 1833.0,
                "graph_us": 1300.0,
                "gain_pct": 41.0,
                "speedup_x": 1.41,
                "int8_allgather_ok": True,
                "broadcast_ok": True,
                "parity_ok": True,
                "new_xids": 0,
                "graph_summary": {
                    "ring_speedintra_before": 12.0,
                    "ring_speedintra_after": 5.0,
                    "ring_speedinter_before": 12.0,
                    "ring_speedinter_after": 5.0,
                    "tree_speedintra": 20.0,
                    "tree_speedinter": 15.0,
                },
                "rows": [
                    {"size_name": "33MB", "default_us": 1833.0, "tree_us": 1295.0, "graph_us": 1300.0, "graph_gain_pct": 41.0, "graph_busbw_gbs": 39.9}
                ],
                "reasons": [],
                "notes": ["Saved tuned NCCL graph XML."],
            },
            {
                "status": "fallback_stock",
                "enabled": False,
                "gate_size": "33MB",
                "min_gain_pct": 5.0,
                "default_us": 900.0,
                "graph_us": 910.0,
                "gain_pct": -1.1,
                "speedup_x": 0.989,
                "int8_allgather_ok": True,
                "broadcast_ok": True,
                "parity_ok": True,
                "new_xids": 0,
                "rows": [],
                "reasons": ["Below threshold; keeping stock NCCL active."],
                "notes": ["Stock NCCL remains active."],
            },
        ):
            txt = _render_tune_nccl_result(ui, sample)
            self.assertNotIn("\u2014", txt)
            self.assertNotIn("\u2013", txt)
            for ln in txt.splitlines():
                self.assertLessEqual(visible_len(ln), 80, f"Overflowed 80 cols: {ln!r}")

    def test_probe_eligibility_and_wizard_menu_hooks(self):
        gpus2 = [{"index": 0, "is_3090": True, "bar1_mib": 32768}, {"index": 1, "is_3090": True, "bar1_mib": 32768}]
        topo2 = {"nvlink_pairs_count": 1, "p2p_ok_3090_pairs": 2, "p2p_total_3090_pairs": 2}
        base_kwargs = dict(
            driver={"version": "595.112.07"},
            p0={"active": True},
            gpu_unlock={"loaded": True},
            cpu={"governor": "performance", "epp": "performance"},
            boot={"has_iommu_pt": True, "has_pcie_aspm_perf": True, "has_pcie_aspm_off": False, "has_pci_realloc": False, "uefi": True},
        )
        opts_off = build_eligibility_matrix(gpus2, topo2, nccl_graph=None, **base_kwargs)
        nccl_off = next(o for o in opts_off if o["id"] == "nccl_tune")
        self.assertEqual(nccl_off["status"], "OPTIONAL_ENGINE")

        opts_on = build_eligibility_matrix(
            gpus2,
            topo2,
            nccl_graph={"world_size": 2, "devs": [0, 1], "ring_speedintra": 5.0, "ring_speedinter": 5.0},
            **base_kwargs,
        )
        nccl_on = next(o for o in opts_on if o["id"] == "nccl_tune")
        self.assertEqual(nccl_on["status"], "ALREADY_ACTIVE")

        # Single GPU omits nccl_tune
        opts1 = build_eligibility_matrix([gpus2[0]], {"nvlink_pairs_count": 0, "p2p_ok_3090_pairs": 0, "p2p_total_3090_pairs": 0}, **base_kwargs)
        self.assertFalse(any(o["id"] == "nccl_tune" for o in opts1))

        # Wizard includes nccl_tune item when probe emits it, and menu [7] -> [4] runs interactive flow
        probe_w = {
            "distro": {"id": "ubuntu", "name": "Ubuntu", "family": "debian", "is_omarchy": False, "is_immutable": False, "initramfs": "initramfs-tools", "pkg_manager": "apt"},
            "boot": {"kind": "grub", "cmdline": "", "has_iommu_pt": True, "has_pcie_aspm_perf": True, "has_pci_realloc": False, "uefi": True},
            "secure_boot": "disabled",
            "cpu": {"governor": "performance", "epp": "performance", "board_vendor": "", "board_name": "", "bios_version": "", "ram_gib": 64.0},
            "driver": {"version": "595.112.07"},
            "p0_profile": {"active": True, "system_active": True},
            "gpu_unlock": {"loaded": True},
            "host_audit": {},
            "xid_count": 0,
            "gpus": gpus2,
            "topology": topo2,
            "optimizations": [nccl_off],
            "is_root": False,
        }
        w_items, _ = build_wizard_items(probe_w)
        self.assertEqual([it.item_id for it in w_items], ["nccl_tune"])
        self.assertTrue(w_items[0].what)
        self.assertTrue(w_items[0].impact)

        answers = iter(["7", "4", "0,1", "5", "y", "b", "q"])
        buf = io.StringIO()
        sess = WizardSession(
            UI(color=False, ascii_only=True, width=100),
            input_fn=lambda _p: next(answers),
            probe_fn=lambda gddr6x_bin="": probe_w,
            is_root_fn=lambda: False,
            pause_after_view=False,
        )
        fake_dry = {
            "status": "dry-run",
            "enabled": False,
            "gpus": [0, 1],
            "tp": 2,
            "dtype": "bf16",
            "sizes": [{"size_name": "33MB", "bytes": 33 * 1024 * 1024}],
            "gate_size": "33MB",
            "min_gain_pct": 5.0,
            "out_path": "/tmp/nccl_graph.xml",
            "phases": ["1. Default"],
        }
        fake_done = {
            "status": "enabled",
            "enabled": True,
            "gate_size": "33MB",
            "min_gain_pct": 5.0,
            "default_us": 1800.0,
            "graph_us": 1250.0,
            "gain_pct": 44.0,
            "speedup_x": 1.44,
            "int8_allgather_ok": True,
            "broadcast_ok": True,
            "parity_ok": True,
            "new_xids": 0,
            "rows": [],
            "reasons": [],
            "notes": ["Saved tuned NCCL graph XML."],
        }
        with (
            patch("frieza.wizard.inspect_nccl_graph_xml", return_value=None),
            patch("frieza.wizard._has_torch", return_value=True),
            patch("frieza.wizard.run_tune_nccl", side_effect=[fake_dry, fake_done]) as mock_tn,
            redirect_stdout(buf),
        ):
            rc = sess.run_menu()
        self.assertEqual(rc, 0)
        self.assertEqual(mock_tn.call_count, 2)
        self.assertIn("NCCL Tree AllReduce Graph Enabled", buf.getvalue())

        # Wizard ?1 explainer + active graph revert path
        answers_w = iter(["?1", "1", "r", "b"])
        buf_w = io.StringIO()
        sess_w = WizardSession(
            UI(color=False, ascii_only=True, width=100),
            input_fn=lambda _p: next(answers_w),
            probe_fn=lambda gddr6x_bin="": probe_w,
            is_root_fn=lambda: False,
            pause_after_view=False,
        )
        sess_w._baseline_prompted = True
        with (
            patch(
                "frieza.wizard.inspect_nccl_graph_xml",
                return_value={
                    "path": "/tmp/nccl_graph.xml",
                    "world_size": 2,
                    "devs": [0, 1],
                    "ring_speedintra": 5.0,
                    "ring_speedinter": 5.0,
                    "tree_speedintra": 20.0,
                    "tree_speedinter": 15.0,
                },
            ),
            patch(
                "frieza.wizard.run_tune_nccl",
                return_value={"status": "reverted", "enabled": False, "message": "Removed tuned NCCL graph file; stock NCCL is now active."},
            ) as mock_rev,
            redirect_stdout(buf_w),
        ):
            rc_w = sess_w.run_wizard()
        self.assertEqual(rc_w, 0)
        mock_rev.assert_called_once_with(revert=True)
        out_w = buf_w.getvalue()
        self.assertIn("tune-nccl --revert", out_w)
        self.assertIn("TUNE-NCCL REVERT", out_w)


class TestPrivacyAndStyleLint(unittest.TestCase):
    def test_repo_has_zero_private_leaks_dashes_or_banned_phrases(self):
        dash_rx = re.compile("[\u2014\u2013\u2212]")
        banned_word_rx = re.compile(r"\b(" + "hon" + r"est(ly)?)\b", re.IGNORECASE)
        banned_phrase_rx = re.compile(
            r"(" + "worth" + r"\s+calling\s+out|it'?s\s+" + "worth" + r"\s+noting)",
            re.IGNORECASE,
        )
        priv_ip_rx = re.compile(r"\b(192\.168\.|172\.18\.|100\.92\.)")
        priv_host_rx = re.compile(r"\b(" + "wr" + "en|" + "de" + "mi)\b", re.IGNORECASE)
        priv_path_rx = re.compile(
            r"(/home/" + "ja" + r"red|C:\\Users\\" + "ja" + r"red|" + "tier-a" + r"-lab)",
            re.IGNORECASE,
        )

        scan_paths = [
            *sorted((REPO_ROOT / "src").rglob("*.py")),
            *sorted((REPO_ROOT / "tests").rglob("*.py")),
            REPO_ROOT / "README.md",
            *sorted((REPO_ROOT / "docs").rglob("*.md")),
            REPO_ROOT / "packaging" / "frieza.1",
        ]
        for p in scan_paths:
            txt = p.read_text(encoding="utf-8")
            rel = p.relative_to(REPO_ROOT)
            self.assertIsNone(dash_rx.search(txt), f"Unicode dash found in {rel}")
            self.assertIsNone(banned_word_rx.search(txt), f"Banned word found in {rel}")
            self.assertIsNone(banned_phrase_rx.search(txt), f"Banned phrase found in {rel}")
            self.assertIsNone(priv_ip_rx.search(txt), f"Private LAN IP found in {rel}")
            self.assertIsNone(priv_host_rx.search(txt), f"Private hostname found in {rel}")
            self.assertIsNone(priv_path_rx.search(txt), f"Private path found in {rel}")


if __name__ == "__main__":
    unittest.main()
