"""Unit tests for v0.2.0 pre-release safety fixes (T5-F1, T5-F2, T5-F3, T5-F4, T5-F6)."""
from __future__ import annotations

from contextlib import redirect_stderr, redirect_stdout
import io
import json
from pathlib import Path
import re
import sys
import tempfile
import unittest
from unittest.mock import MagicMock, patch

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
sys.path.insert(0, str(SRC_DIR))

from frieza.cli import _render_doctor, _render_guard_result, _render_soak_result, build_env_profile, main
from frieza.guard import classify_module_path, parse_dkms_status, resolve_next_boot_kernel, run_guard
from frieza.nccl_tune import inspect_nccl_graph_xml, nccl_graph_meta_path, resolve_tune_nccl_gpus, revert_nccl_graph, rewrite_nccl_graph_xml, run_tune_nccl
from frieza.probe import build_eligibility_matrix
from frieza.profiles import (
    auto_detect_3090_indices,
    build_profiles,
    check_preapply_safety,
    generate_systemd_unit,
    has_valid_soak_receipt,
    load_binning_specs_checked,
    parse_gpu_list,
    resolve_gpu_selector,
)
from frieza.share import stock_reference_baseline
from frieza.soak import extract_sse_delta_text, run_soak
from frieza.thermals import RTX_3090_PCI_ID, RTX_3090_TI_PCI_ID, is_rtx_3090
from frieza.ui import UI, visible_len


SAMPLE_GRUB_CFG = """
set default="0"
menuentry 'Ubuntu' --class ubuntu --id 'gnulinux-simple-main' {
    linux /boot/vmlinuz-7.0.0-56-generic root=UUID=abc ro quiet
    initrd /boot/initrd.img-7.0.0-56-generic
}
submenu 'Advanced options for Ubuntu' --id 'gnulinux-advanced-main' {
    menuentry 'Ubuntu, with Linux 7.0.0-56-generic' --id 'gnulinux-7.0.0-56' {
        linux /boot/vmlinuz-7.0.0-56-generic root=UUID=abc ro
    }
    menuentry 'Ubuntu, with Linux 7.0.0-48-generic' --id 'gnulinux-7.0.0-48' {
        linux /boot/vmlinuz-7.0.0-48-generic root=UUID=abc ro
    }
}
"""


class TestT5F2AptOnlyUpgrade(unittest.TestCase):
    def test_no_unscoped_apt_upgrade_command_in_repo(self):
        bad_cmd = re.compile(r"sudo\s+apt(?:-get)?\s+upgrade\b")
        targets = [
            REPO_ROOT / "src/frieza/cli.py",
            REPO_ROOT / "README.md",
            REPO_ROOT / "docs/TROUBLESHOOTING.md",
            REPO_ROOT / ".github/workflows/release-apt.yml",
            REPO_ROOT / "packaging/frieza.1",
            REPO_ROOT / "tests/test_cli.py",
        ]
        for p in targets:
            txt = p.read_text(encoding="utf-8")
            self.assertIsNone(bad_cmd.search(txt), f"Unsafe `sudo apt upgrade` command still present in {p}")
        self.assertIn("sudo apt update && sudo apt install --only-upgrade frieza", (REPO_ROOT / "src/frieza/cli.py").read_text(encoding="utf-8"))
        self.assertIn("sudo apt update && sudo apt install --only-upgrade frieza", (REPO_ROOT / "README.md").read_text(encoding="utf-8"))
        self.assertIn("sudo apt update && sudo apt install --only-upgrade frieza", (REPO_ROOT / "docs/TROUBLESHOOTING.md").read_text(encoding="utf-8"))
        self.assertIn("apt install --only-upgrade frieza", (REPO_ROOT / ".github/workflows/release-apt.yml").read_text(encoding="utf-8"))


class TestT5F4SoakReasoningDelta(unittest.TestCase):
    def test_extract_sse_delta_reads_reasoning_content_and_reasoning_content(self):
        self.assertEqual(extract_sse_delta_text({"content": "hello"}), "hello")
        self.assertEqual(extract_sse_delta_text({"reasoning": "step 1"}), "step 1")
        self.assertEqual(extract_sse_delta_text({"reasoning_content": "thought"}), "thought")
        self.assertEqual(extract_sse_delta_text({"reasoning": "a", "content": "b"}), "ba")
        self.assertEqual(extract_sse_delta_text({"content": None, "reasoning": None}), "")
        self.assertEqual(extract_sse_delta_text(None), "")

    def test_soak_sse_stream_captures_vllm_reasoning_delta_and_labels_chunk_gap(self):
        sse_lines = [
            b'data: {"choices":[{"delta":{"reasoning":"think1"}}]}\n',
            b'data: {"choices":[{"delta":{"reasoning":"think2"}}]}\n',
            b'data: {"choices":[{"delta":{"content":"answer"}}]}\n',
            b'data: {"choices":[],"usage":{"prompt_tokens":100,"completion_tokens":30}}\n',
            b"data: [DONE]\n",
        ]

        class _FakeResp:
            def __iter__(self):
                return iter(sse_lines)

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

        # One request finishes immediately; soak runs 1 tick.
        req_count = {"n": 0}

        def fake_urlopen(req, timeout=180):
            req_count["n"] += 1
            if req_count["n"] == 1:
                return _FakeResp()
            raise RuntimeError("stop after first sample")

        # Simulated perf_counter: t0=1.0, chunk1(reasoning)=1.05, chunk2(reasoning)=1.08, chunk3(content)=1.11, t_end=1.15
        perf_vals = iter([1.0, 1.05, 1.08, 1.11, 1.15, 2.0, 2.05, 2.1, 2.2])
        wall_vals = iter([0.0, 0.0, 0.2, 2.0, 2.0, 2.0, 2.0])
        sample_row = [
            {
                "index": 0,
                "uuid": "GPU-1111",
                "core_c": 50,
                "junc_c": 65.0,
                "junc_source": "NvAPI",
                "hotspot_c": 58.0,
                "fan_pct": 50,
                "power_w": 250.0,
                "power_limit_w": 310,
                "gr_mhz": 1950,
                "mem_mhz": 10601,
                "pstate": "P0",
                "util_pct": 95,
                "pwr_cap_active": False,
                "hw_therm_thr": False,
                "sw_therm_thr": False,
            }
        ]
        with tempfile.TemporaryDirectory() as td:
            with (
                patch("frieza.soak.urllib.request.urlopen", side_effect=fake_urlopen),
                patch("frieza.soak.time.perf_counter", side_effect=lambda: next(perf_vals, 3.0)),
                patch("frieza.soak.time.time", side_effect=lambda: next(wall_vals, 2.0)),
                patch("frieza.soak.time.sleep"),
                patch("frieza.soak.query_gpus", return_value=(sample_row, {})),
                patch("frieza.soak.read_xid_count", return_value=0),
                patch("frieza.soak._snapshot_hw_counters", return_value={}),
                patch("frieza.soak.NVMLClient") as mock_nvml_cls,
                patch("frieza.soak.detect_p0_active", return_value=True),
                patch("frieza.soak._wait_health", return_value=True),
                patch("frieza.soak.MemoryChannels", side_effect=OSError("no nvapi")),
            ):
                mock_nvml_cls.return_value.__enter__.return_value.read_offsets.return_value = (120, 1700, 310)
                ep = [{"name": "main", "url": "http://127.0.0.1:8004", "model": "qwen4", "workers": 1, "prefill_words": 20}]
                summary = run_soak(gpu_ids=(0,), duration_s=1, endpoints=ep, out_dir=td, standalone=False, print_fn=lambda _s: None)

        ep_s = summary["endpoints"]["main"]
        self.assertEqual(ep_s["reqs_ok"], 1)
        # TTFT must be ~50ms (first reasoning chunk at 1.05 - 1.00), NOT 110ms (answer-only chunk at 1.11)!
        self.assertAlmostEqual(ep_s["ttft_med_ms"], 50.0, delta=2.0)
        # ITL captures both reasoning-to-reasoning and reasoning-to-content gaps (~30ms each)
        self.assertAlmostEqual(ep_s["itl_med_ms"], 30.0, delta=2.0)
        self.assertEqual(ep_s["itl_metric"], "sse_chunk_gap_ms")
        # Render labels SSE chunk gap clearly
        rendered = _render_soak_result(UI(color=False, ascii_only=True, width=100), summary)
        self.assertIn("SSE chunk gap", rendered)


class TestT5F6StrictRTX3090Protection(unittest.TestCase):
    def test_is_rtx_3090_strict_pci_and_3090_ti_rejection(self):
        self.assertTrue(is_rtx_3090("NVIDIA GeForce RTX 3090", pci_id=RTX_3090_PCI_ID))
        self.assertTrue(is_rtx_3090("Generic NVIDIA Device", pci_id=RTX_3090_PCI_ID))
        self.assertFalse(is_rtx_3090("NVIDIA GeForce RTX 3090 Ti", pci_id=RTX_3090_TI_PCI_ID))
        self.assertFalse(is_rtx_3090("NVIDIA GeForce RTX 3090 Ti", pci_id=""))
        self.assertFalse(is_rtx_3090("NVIDIA GeForce RTX 3090", pci_id=RTX_3090_TI_PCI_ID))
        self.assertFalse(is_rtx_3090("NVIDIA GeForce RTX 5090", pci_id="10de:2b85"))
        self.assertTrue(is_rtx_3090("NVIDIA GeForce RTX 3090", pci_id=""))
        self.assertFalse(is_rtx_3090("NVIDIA GeForce RTX 3090", pci_id="", strict_pci=True))

    def test_preapply_autodetect_and_share_reject_3090_ti_and_unknown_pci(self):
        prof_oc = build_profiles(p0_active=True)["balanced"]
        rows_ti = [
            {"index": 0, "name": "NVIDIA GeForce RTX 3090 Ti", "pci_id": RTX_3090_TI_PCI_ID, "needs_reset": False, "core_c": 40, "junc_c": 55.0}
        ]
        ok_ti, msg_ti = check_preapply_safety(rows_ti, (0,), (), prof_oc)
        self.assertFalse(ok_ti)
        self.assertIn("3090 Ti", msg_ti)

        # Explicit unknown PCI ID refused on OC preset
        rows_unk = [
            {"index": 0, "name": "NVIDIA GeForce RTX 3090", "pci_id": "unknown", "needs_reset": False, "core_c": 40, "junc_c": 55.0}
        ]
        ok_unk, msg_unk = check_preapply_safety(rows_unk, (0,), (), prof_oc)
        self.assertFalse(ok_unk)
        self.assertIn("unknown PCI ID", msg_unk)

        # auto_detect_3090_indices excludes 3090 Ti
        mixed_rows = [
            {"index": 0, "name": "NVIDIA GeForce RTX 3090", "pci_id": RTX_3090_PCI_ID, "pci_bus_id": "0000:01:00.0"},
            {"index": 1, "name": "NVIDIA GeForce RTX 3090 Ti", "pci_id": RTX_3090_TI_PCI_ID, "pci_bus_id": "0000:02:00.0"},
            {"index": 2, "name": "NVIDIA GeForce RTX 3090", "pci_id": RTX_3090_PCI_ID, "pci_bus_id": "0000:03:00.0"},
        ]
        with patch("frieza.profiles.query_gpus", return_value=(mixed_rows, {})):
            self.assertEqual(auto_detect_3090_indices(), (0, 2))

        # share stock_reference_baseline does not apply 3090 stock defaults to 3090 Ti
        base_ti = stock_reference_baseline({"gpu_count": 1, "gpu_model": "RTX 3090 Ti", "bf16_tflops": 140.0, "mem_bw_gbs": 1000.0})
        self.assertEqual(base_ti["label"], "Reference Baseline")
        self.assertIsNone(base_ti["power_limit_avg_w"])


class TestT5F3UUIDKeyingAndMigration(unittest.TestCase):
    def test_gpu_selector_accepts_uuids_and_fails_closed_on_missing_uuid(self):
        live = [
            {"index": 0, "uuid": "GPU-aaaa-0000"},
            {"index": 5, "uuid": "GPU-bbbb-5555"},
        ]
        idxs, umap = resolve_gpu_selector("GPU-bbbb-5555,GPU-aaaa-0000", rows=live)
        self.assertEqual(idxs, (5, 0))
        self.assertEqual(umap[5], "GPU-bbbb-5555")

        with patch("frieza.profiles.query_gpus", return_value=(live, {})):
            self.assertEqual(parse_gpu_list("GPU-aaaa-0000,5"), (0, 5))
            self.assertEqual(resolve_tune_nccl_gpus("GPU-aaaa-0000,GPU-bbbb-5555"), (0, 5))
            with self.assertRaises(ValueError) as ctx:
                parse_gpu_list("GPU-dead-9999")
        self.assertIn("not found", str(ctx.exception))

    def test_systemd_unit_persists_uuids_when_provided(self):
        unit = generate_systemd_unit(
            "/usr/bin/frieza",
            "balanced",
            (0, 5),
            (1, 6),
            main_uuids=("GPU-aaaa-0000", "GPU-bbbb-5555"),
            worker_uuids=("GPU-cccc-1111", "GPU-dddd-6666"),
        )
        self.assertIn("--main-gpus GPU-aaaa-0000,GPU-bbbb-5555", unit)
        self.assertIn("--worker-gpus GPU-cccc-1111,GPU-dddd-6666", unit)

    def test_binning_uuid_matching_reorder_mismatch_and_legacy_warning(self):
        with tempfile.TemporaryDirectory() as td:
            bp = Path(td) / "binning.json"
            # UUID-keyed file: GPU-aaa was index 0 (+120/+1500), GPU-bbb was index 1 (+90/+1200)
            bp.write_text(
                json.dumps(
                    {
                        "schema_version": 2,
                        "gpus": {
                            "0": {"uuid": "GPU-aaa", "best_gpc_mhz": 120, "best_mem_mhz": 1500},
                            "1": {"uuid": "GPU-bbb", "best_gpc_mhz": 90, "best_mem_mhz": 1200},
                        },
                        "gpus_by_uuid": {
                            "GPU-aaa": {"best_gpc_mhz": 120, "best_mem_mhz": 1500},
                            "GPU-bbb": {"best_gpc_mhz": 90, "best_mem_mhz": 1200},
                        },
                    }
                ),
                encoding="utf-8",
            )
            # Reordered host: GPU-bbb is now index 0, GPU-aaa is now index 1!
            reordered = [{"index": 0, "uuid": "GPU-bbb"}, {"index": 1, "uuid": "GPU-aaa"}]
            specs, warns = load_binning_specs_checked(bp, live_gpus=reordered)
            self.assertEqual(specs[0], (90, 1200))
            self.assertEqual(specs[1], (120, 1500))
            self.assertEqual(warns, [])

            # Different replacement card at index 0 fails closed
            swapped = [{"index": 0, "uuid": "GPU-new-card"}]
            with self.assertRaises(ValueError) as ctx:
                load_binning_specs_checked(bp, live_gpus=swapped)
            self.assertIn("UUID mismatch", str(ctx.exception))

            # Legacy index-only binning.json loads cleanly with migration warning
            bp.write_text(json.dumps({"gpus": {"0": {"best_gpc_mhz": 120, "best_mem_mhz": 1500}}}), encoding="utf-8")
            leg_specs, leg_warns = load_binning_specs_checked(bp, live_gpus=[{"index": 0, "uuid": "GPU-aaa"}])
            self.assertEqual(leg_specs[0], (120, 1500))
            self.assertTrue(any("Legacy index-only" in w for w in leg_warns))

    def test_soak_receipt_uuid_validation_and_legacy_compat(self):
        with tempfile.TemporaryDirectory() as td:
            rp = Path(td) / "soak_pass.json"
            rp.write_text(
                json.dumps(
                    {
                        "schema_version": 2,
                        "passed": True,
                        "duration_s": 1805.0,
                        "new_xids": 0,
                        "xid_verified": True,
                        "target_gpus": [0, 1],
                        "target_gpu_uuids": ["GPU-aaa", "GPU-bbb"],
                        "p0_active": True,
                        "applied_offsets": {
                            "0": {"uuid": "GPU-aaa", "gpc_mhz": 120, "mem_mhz": 1700, "pl_w": 310, "cap_mhz": 1950},
                            "1": {"uuid": "GPU-bbb", "gpc_mhz": 150, "mem_mhz": 1500, "pl_w": 280, "cap_mhz": 1830},
                        },
                        "applied_offsets_by_uuid": {
                            "GPU-aaa": {"gpc_mhz": 120, "mem_mhz": 1700, "pl_w": 310, "cap_mhz": 1950},
                            "GPU-bbb": {"gpc_mhz": 150, "mem_mhz": 1500, "pl_w": 280, "cap_mhz": 1830},
                        },
                    }
                ),
                encoding="utf-8",
            )
            # Reordered indices: GPU-bbb moved to index 0 -> still checks GPU-bbb's soaked PL=280W / cap=1830MHz!
            ok_reord, _ = has_valid_soak_receipt(
                rp,
                target_gpus=(0,),
                p0_active=True,
                expected_offsets={0: (150, 1500)},
                expected_pls={0: 280},
                expected_caps={0: 1830},
                target_uuids={0: "GPU-bbb"},
            )
            self.assertTrue(ok_reord)
            # Asking for GPU-aaa's 310W on GPU-bbb (now at index 0) FAILS CLOSED!
            ok_wrong_pl, msg_pl = has_valid_soak_receipt(
                rp,
                target_gpus=(0,),
                p0_active=True,
                expected_pls={0: 310},
                target_uuids={0: "GPU-bbb"},
            )
            self.assertFalse(ok_wrong_pl)
            self.assertIn("280W", msg_pl)

            # Unsoaked replacement card UUID at index 0 FAILS CLOSED!
            ok_new, msg_new = has_valid_soak_receipt(rp, target_gpus=(0,), p0_active=True, target_uuids={0: "GPU-new"})
            self.assertFalse(ok_new)
            self.assertIn("GPU-new", msg_new)

            # Legacy index-only receipt passes with migration note
            rp.write_text(
                json.dumps(
                    {
                        "passed": True,
                        "duration_s": 1805.0,
                        "new_xids": 0,
                        "xid_verified": True,
                        "target_gpus": [0],
                        "p0_active": True,
                        "applied_offsets": {"0": {"gpc_mhz": 120, "mem_mhz": 1700, "pl_w": 310, "cap_mhz": 1950}},
                    }
                ),
                encoding="utf-8",
            )
            ok_leg, msg_leg = has_valid_soak_receipt(rp, target_gpus=(0,), p0_active=True, target_uuids={0: "GPU-aaa"})
            self.assertTrue(ok_leg)
            self.assertIn("legacy index-only", msg_leg)

    def test_nccl_tune_uuid_meta_sidecar_env_mismatch_and_revert(self):
        from test_tune_nccl import SAMPLE_TP4_XML, _make_phase_rows

        live_rows = [
            {"index": 0, "uuid": "GPU-0000"},
            {"index": 5, "uuid": "GPU-5555"},
            {"index": 7, "uuid": "GPU-7777"},
            {"index": 8, "uuid": "GPU-8888"},
        ]

        def runner(phase, *, env_overrides, **_kw):
            if phase == "default":
                Path(env_overrides["NCCL_GRAPH_DUMP_FILE"]).write_text(SAMPLE_TP4_XML, encoding="utf-8")
                return {"ok": True, "phase": "default", "parity_ok": True, "rows": _make_phase_rows({"33MB": 1833.0})}
            if phase == "tree":
                return {"ok": True, "phase": "tree", "parity_ok": True, "rows": _make_phase_rows({"33MB": 1295.0})}
            return {
                "ok": True,
                "phase": "validate",
                "int8_allgather_ok": True,
                "broadcast_ok": True,
                "parity_ok": True,
                "rows": _make_phase_rows({"33MB": 1300.0}),
            }

        with tempfile.TemporaryDirectory() as td:
            gp = Path(td) / "nccl_graph.xml"
            mp = nccl_graph_meta_path(gp)
            with (
                patch("frieza.nccl_tune.read_xid_count", return_value=0),
                patch("frieza.nccl_tune.query_gpus", return_value=(live_rows, {})),
            ):
                res = run_tune_nccl((0, 5, 7, 8), out_path=gp, phase_runner=runner)
            self.assertTrue(res["enabled"])
            self.assertTrue(mp.is_file())
            self.assertEqual(res["gpu_uuids"], ["GPU-0000", "GPU-5555", "GPU-7777", "GPU-8888"])
            info = inspect_nccl_graph_xml(gp)
            assert info is not None
            self.assertFalse(info["legacy_no_uuid"])

            # Matching UUIDs export NCCL_GRAPH_FILE cleanly
            probe_ok = {
                "gpus": [dict(r, is_3090=True) for r in live_rows],
                "topology": {"nvlink_pairs": [[0, 5], [7, 8]], "nvlink_pairs_count": 2, "p2p_ok_3090_pairs": 12, "p2p_total_3090_pairs": 12},
                "p0_profile": {"active": True},
            }
            env_ok = build_env_profile("vllm", probe_ok, tp=4, gpus=(0, 5, 7, 8), nccl_graph_path=gp)
            self.assertEqual(env_ok["env"].get("NCCL_GRAPH_FILE"), str(gp))

            # Swapped GPU 8 UUID fails closed even with identical indices 0,5,7,8!
            probe_bad = dict(probe_ok, gpus=[dict(r, is_3090=True) for r in live_rows[:3]] + [{"index": 8, "uuid": "GPU-9999", "is_3090": True}])
            env_bad = build_env_profile("vllm", probe_bad, tp=4, gpus=(0, 5, 7, 8), nccl_graph_path=gp)
            self.assertNotIn("NCCL_GRAPH_FILE", env_bad["env"])
            self.assertTrue(any("UUIDs do not match" in n for n in env_bad["notes"]))

            # Legacy XML without sidecar still works with migration note
            mp.unlink()
            env_leg = build_env_profile("vllm", probe_ok, tp=4, gpus=(0, 5, 7, 8), nccl_graph_path=gp)
            self.assertEqual(env_leg["env"].get("NCCL_GRAPH_FILE"), str(gp))
            self.assertTrue(any("lacks GPU UUID metadata" in n for n in env_leg["notes"]))

            # Revert removes both XML and sidecar
            mp.write_text("{}", encoding="utf-8")
            rev = revert_nccl_graph(gp)
            self.assertEqual(rev["status"], "reverted")
            self.assertFalse(gp.exists())
            self.assertFalse(mp.exists())


class TestT5F1FriezaGuard(unittest.TestCase):
    def _run_cli(self, argv: list[str]) -> tuple[int, str, str]:
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            rc = main(argv)
        return rc, out.getvalue(), err.getvalue()

    def test_classify_dkms_and_bootloader_kernel_resolution(self):
        self.assertEqual(classify_module_path("/lib/modules/7.0.0-48-generic/updates/nvidia-595-p2p/nvidia.ko"), "patched_override")
        self.assertEqual(classify_module_path("/lib/modules/7.0.0-56-generic/kernel/nvidia-595-open/nvidia.ko"), "stock")
        self.assertEqual(classify_module_path(""), "missing")

        dk = parse_dkms_status("gpu-unlock/1.0.0, 7.0.0-48-generic, x86_64: installed\ngpu-unlock/1.0.0, 7.0.0-56-generic, x86_64: installed\n")
        self.assertEqual(len(dk), 2)
        self.assertEqual(dk[0]["module"], "gpu-unlock")
        self.assertEqual(dk[1]["kernel"], "7.0.0-56-generic")

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "etc/default").mkdir(parents=True)
            (root / "boot/grub").mkdir(parents=True)
            (root / "etc/default/grub").write_text('GRUB_DEFAULT=0\n', encoding="utf-8")
            (root / "boot/grub/grub.cfg").write_text(SAMPLE_GRUB_CFG, encoding="utf-8")
            kver0, _ = resolve_next_boot_kernel(root, bootloader_kind="grub2")
            self.assertEqual(kver0, "7.0.0-56-generic")

            # GRUB submenu pin ("1>1") resolves to pinned 7.0.0-48-generic
            (root / "etc/default/grub").write_text('GRUB_DEFAULT="1>1"\n', encoding="utf-8")
            kver_pin, _ = resolve_next_boot_kernel(root, bootloader_kind="grub2")
            self.assertEqual(kver_pin, "7.0.0-48-generic")

            # systemd-boot entry resolution
            sd_root = Path(td) / "sd"
            (sd_root / "boot/loader/entries").mkdir(parents=True)
            (sd_root / "boot/loader/loader.conf").write_text("default arch-6.12.conf\n", encoding="utf-8")
            (sd_root / "boot/loader/entries/arch-6.12.conf").write_text("title Arch\nlinux /vmlinuz-6.12.4-arch1-1\n", encoding="utf-8")
            kver_sd, _ = resolve_next_boot_kernel(sd_root, bootloader_kind="systemd-boot")
            self.assertEqual(kver_sd, "6.12.4-arch1-1")

            # Unresolvable bootloader reports "unknown"
            unk_root = Path(td) / "unk"
            unk_root.mkdir()
            kver_unk, _ = resolve_next_boot_kernel(unk_root, bootloader_kind="nixos")
            self.assertEqual(kver_unk, "unknown")

    def test_guard_catches_p2p_and_gpu_unlock_regression_cli_and_doctor(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "etc/default").mkdir(parents=True)
            (root / "boot/grub").mkdir(parents=True)
            (root / "var/run").mkdir(parents=True)
            (root / "etc/os-release").write_text('ID=ubuntu\nNAME="Ubuntu 26.04.1 LTS"\n', encoding="utf-8")
            (root / "etc/default/grub").write_text('GRUB_DEFAULT=0\n', encoding="utf-8")
            (root / "boot/grub/grub.cfg").write_text(SAMPLE_GRUB_CFG, encoding="utf-8")
            (root / "var/run/reboot-required").write_text("*** System restart required ***\n", encoding="utf-8")
            (root / "var/run/reboot-required.pkgs").write_text("linux-image-7.0.0-56-generic\n", encoding="utf-8")

            def fake_modinfo(kver: str, mod: str) -> str:
                if kver == "7.0.0-48-generic":
                    return {
                        "nvidia": "/lib/modules/7.0.0-48-generic/updates/nvidia-595-p2p/nvidia.ko",
                        "nvidia-uvm": "/lib/modules/7.0.0-48-generic/updates/nvidia-595-p2p/nvidia-uvm.ko",
                        "gpu_unlock": "/lib/modules/7.0.0-48-generic/updates/dkms/gpu_unlock.ko",
                    }.get(mod, "")
                if kver == "7.0.0-56-generic":
                    return {
                        "nvidia": "/lib/modules/7.0.0-56-generic/kernel/nvidia-595-open/nvidia.ko",
                        "nvidia-uvm": "/lib/modules/7.0.0-56-generic/kernel/nvidia-595-open/nvidia-uvm.ko",
                        "gpu_unlock": "",
                    }.get(mod, "")
                return ""

            res = run_guard(
                root=root,
                running_kernel="7.0.0-48-generic",
                bootloader_kind="grub2",
                modinfo_fn=fake_modinfo,
                dkms_fn=lambda: [{"module": "gpu-unlock", "version": "1.0.0", "kernel": "7.0.0-48-generic", "arch": "x86_64", "state": "installed"}],
                holds_fn=lambda: [],
            )
            self.assertEqual(res["status"], "DANGER_NEXT_BOOT_REGRESSION")
            self.assertFalse(res["safe_to_reboot"])
            self.assertEqual(res["next_kernel"], "7.0.0-56-generic")
            self.assertTrue(res["reboot_required"])
            self.assertTrue(any("patched nvidia module" in r for r in res["regressions"]))
            self.assertTrue(any("patched nvidia-uvm module" in r for r in res["regressions"]))
            self.assertTrue(any("missing gpu_unlock" in r for r in res["regressions"]))
            self.assertTrue(any("apt install --only-upgrade" in r for r in res["remediations"]))

            # CLI `frieza guard --json` exits 1 on regression and 0 when clean
            with patch("frieza.cli.run_guard", return_value=res):
                rc_bad, out_bad, _ = self._run_cli(["--json", "guard"])
            self.assertEqual(rc_bad, 1)
            self.assertEqual(json.loads(out_bad)["status"], "DANGER_NEXT_BOOT_REGRESSION")

            # Render fits in 80 columns
            ui80 = UI(color=False, ascii_only=True, width=80)
            card = _render_guard_result(ui80, res)
            self.assertIn("NEXT-BOOT REGRESSION", card)
            for ln in card.splitlines():
                self.assertLessEqual(visible_len(ln), 80, f"guard card overflowed 80 cols: {ln!r}")

            # Clean --kernel override matching running kernel -> status OK, CLI exit 0
            res_ok = run_guard(
                target_kernel="7.0.0-48-generic",
                root=root,
                running_kernel="7.0.0-48-generic",
                bootloader_kind="grub2",
                modinfo_fn=fake_modinfo,
                dkms_fn=lambda: [],
                holds_fn=lambda: ["linux-image-generic"],
            )
            self.assertEqual(res_ok["status"], "OK")
            self.assertTrue(res_ok["safe_to_reboot"])
            with patch("frieza.cli.run_guard", return_value=res_ok):
                rc_ok, _, _ = self._run_cli(["guard", "--kernel", "7.0.0-48-generic"])
            self.assertEqual(rc_ok, 0)

            # Doctor eligibility matrix emits WARNING_NEXT_BOOT_REGRESSION row
            opts = build_eligibility_matrix(
                [{"index": 0, "is_3090": True, "bar1_mib": 32768}],
                {"nvlink_pairs_count": 0, "p2p_ok_3090_pairs": 0, "p2p_total_3090_pairs": 0},
                driver={"version": "595.112.07"},
                p0={"active": True},
                gpu_unlock={"loaded": True},
                cpu={"governor": "performance", "epp": "performance"},
                boot={"has_iommu_pt": True, "has_pcie_aspm_perf": True, "has_pcie_aspm_off": False, "has_pci_realloc": False, "uefi": True},
                boot_guard=res,
            )
            bg_opt = next(o for o in opts if o["id"] == "boot_guard")
            self.assertEqual(bg_opt["status"], "WARNING_NEXT_BOOT_REGRESSION")
            doc_txt = _render_doctor(
                ui80,
                {
                    "is_root": False,
                    "distro": {"name": "Ubuntu 26.04 LTS", "is_omarchy": False, "initramfs": "initramfs-tools"},
                    "driver": {"version": "595.112.07"},
                    "boot": {"kind": "grub2"},
                    "boot_guard": res,
                    "secure_boot": "disabled",
                    "xid_count": 0,
                    "cpu": {"board_vendor": "V", "board_name": "B", "ram_gib": 64.0, "governor": "performance", "epp": "performance"},
                    "gpus": [
                        {"index": 0, "name": "NVIDIA GeForce RTX 3090", "is_3090": True, "bar1_mib": 32768, "core_c": 40, "junc_c": 52.0, "power_w": 30.0, "power_limit_w": 330, "pcie_gen": "4/4", "pcie_width": "x16/x16"}
                    ],
                    "topology": {"nvlink_pairs": [], "nvlink_pairs_count": 0, "p2p_ok_3090_pairs": 0, "p2p_total_3090_pairs": 0},
                    "optimizations": opts,
                    "host_audit": {"warnings": [res["regressions"][0]], "notes": []},
                },
            )
            self.assertIn("BOOT RISK", doc_txt)
            self.assertIn("7.0.0-56-generic", doc_txt)


if __name__ == "__main__":
    unittest.main()
