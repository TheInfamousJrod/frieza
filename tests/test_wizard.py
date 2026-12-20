"""Unit tests for the interactive menu and guided optimizer wizard."""
from __future__ import annotations

from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from frieza.cli import main
from frieza.ui import UI
from frieza.wizard import WizardSession, _format_item_ranges, build_wizard_items, resolve_frieza_invocation


def _make_probe(
    p0_active: bool = False,
    p0_system_active: bool = False,
    with_warnings: bool = True,
    with_upstream_manual: bool = False,
) -> dict:
    opts = [
        {
            "id": "p0_unlock",
            "title": "CUDA P0 Memory Lock",
            "status": "ALREADY_ACTIVE" if p0_active else "ELIGIBLE_NO_SUDO",
            "summary": "P0 summary",
            "command": "frieza apply p0-unlock",
        },
        {
            "id": "comm_patch",
            "title": "Multi-GPU Comm (vLLM / SGLang)",
            "status": "OPTIONAL_ENGINE",
            "summary": "Comm summary",
            "command": "frieza comm install --engine sglang --target-dir <path>",
        },
        {
            "id": "cpu_governor",
            "title": "CPU Performance Governor",
            "status": "ELIGIBLE_RUNTIME_SUDO",
            "summary": "Governor summary",
            "command": "frieza apply cpu-governor",
        },
        {
            "id": "vf_profile",
            "title": "V/F Undervolt + Power Cap",
            "status": "ELIGIBLE_RUNTIME_SUDO",
            "summary": "VF summary",
            "command": "frieza tune && frieza soak --standalone",
        },
        {
            "id": "kernel_flags",
            "title": "PCIe / IOMMU Kernel Flags",
            "status": "ALREADY_ACTIVE",
            "summary": "iommu=pt active",
            "command": "frieza apply kernel-flags",
        },
        {
            "id": "rebar",
            "title": "32 GiB Resizable BAR1",
            "status": "MANUAL_BIOS_OR_VBIOS" if with_upstream_manual else "ALREADY_ACTIVE",
            "summary": "ReBAR summary",
            "command": "frieza vbios-guide",
        },
        {
            "id": "tensor_unlock",
            "title": "Tensor Core Unlock",
            "status": "ELIGIBLE_REBOOT_REQUIRED" if with_upstream_manual else "ALREADY_ACTIVE",
            "summary": "Tensor summary",
            "command": "frieza apply tensor-unlock",
        },
        {
            "id": "p2p_driver",
            "title": "BAR1 PCIe P2P + NVLink4 Driver",
            "status": "ELIGIBLE_REBOOT_REQUIRED" if with_upstream_manual else "ALREADY_ACTIVE",
            "summary": "P2P summary",
            "command": "frieza apply p2p-driver",
        },
    ]
    if with_upstream_manual:
        opts.append(
            {
                "id": "bios_checklist",
                "title": "BIOS / VBIOS Checklist",
                "status": "MANUAL_BIOS_OR_VBIOS",
                "summary": "Check BIOS",
                "command": "frieza vbios-guide",
            }
        )
    ha = (
        {
            "persistence_mode_disabled_gpus": [2, 4],
            "persistenced_no_pm_flag": True,
            "shm_huge": "never",
            "memlock_kib": 8192,
            "acs_enabled_ports": ["00:01.0"],
        }
        if with_warnings
        else {
            "persistence_mode_disabled_gpus": [],
            "persistenced_no_pm_flag": False,
            "shm_huge": "within_size",
            "memlock_kib": "unlimited",
            "acs_enabled_ports": [],
        }
    )
    return {
        "distro": {"id": "ubuntu", "name": "Ubuntu", "family": "debian", "is_omarchy": False, "is_immutable": False, "initramfs": "initramfs-tools", "pkg_manager": "apt"},
        "boot": {"kind": "grub", "cmdline": "", "has_iommu_pt": True, "has_pcie_aspm_off": True, "has_pci_realloc": True, "uefi": True},
        "secure_boot": "disabled",
        "cpu": {"governor": "powersave", "epp": "balance_performance", "board_vendor": "Test", "board_name": "Board", "bios_version": "1.0", "ram_gib": 128.0},
        "driver": {"version": "595.112.07"},
        "p0_profile": {"active": p0_active, "system_active": p0_system_active},
        "gpu_unlock": {"loaded": True, "targets_param": "all", "unlocked_bdfs": [], "missing_bdfs": []},
        "host_audit": ha,
        "xid_count": 0,
        "gpus": [
            {
                "index": 0,
                "name": "NVIDIA GeForce RTX 3090",
                "pci_bus_id": "0000:01:00.0",
                "is_3090": True,
                "bar1_mib": 32768,
                "vbios": "94.02.42.80.9F",
                "pcie_gen": "4/4",
                "pcie_width": "x16/x16",
                "core_c": 30,
                "junc_c": 42.0,
                "power_w": 30.0,
                "power_limit_w": 330,
                "subsystem_id": "19da:1613",
            },
            {
                "index": 5,
                "name": "NVIDIA GeForce RTX 3090",
                "pci_bus_id": "0000:41:00.0",
                "is_3090": True,
                "bar1_mib": 32768,
                "vbios": "94.02.42.80.9F",
                "pcie_gen": "4/4",
                "pcie_width": "x16/x16",
                "core_c": 31,
                "junc_c": 44.0,
                "power_w": 31.0,
                "power_limit_w": 330,
                "subsystem_id": "19da:1613",
            },
        ],
        "topology": {
            "nvlink_pairs": [[0, 5]],
            "nvlink_pairs_count": 1,
            "p2p_ok_3090_pairs": 2,
            "p2p_total_3090_pairs": 2,
        },
        "optimizations": opts,
        "is_root": False,
    }


def _fake_profile_status(main_gpus, worker_gpus, gddr6x_bin=""):
    return {
        "p0_active": True,
        "main_total_w": 60.0,
        "worker_total_w": 0.0,
        "total_w": 60.0,
        "advisories": [],
        "gpus": [
            {
                "index": g,
                "role": "main",
                "pstate": "P0",
                "core_c": 30,
                "junc_c": 40.0,
                "power_w": 30.0,
                "power_limit_w": 330,
                "gr_mhz": 210,
                "mem_mhz": 405,
                "gpc_offset_mhz": 0,
                "mem_offset_mhz": 0,
                "needs_reset": False,
                "is_3090": True,
                "name": "NVIDIA GeForce RTX 3090",
                "util_pct": 0,
                "apps": [],
            }
            for g in tuple(main_gpus) + tuple(worker_gpus)
        ],
    }


def _make_inputs(answers: list[str]):
    it = iter(answers)

    def _input(_prompt: str) -> str:
        try:
            return next(it)
        except StopIteration as ex:
            raise EOFError from ex

    return _input


class TestWizard(unittest.TestCase):
    def _ui(self) -> UI:
        return UI(color=False, ascii_only=True, width=100)

    def test_build_wizard_items_ordering_and_active_split(self):
        probe = _make_probe(p0_active=False, p0_system_active=False, with_warnings=True, with_upstream_manual=False)
        items, active = build_wizard_items(probe)
        ids = [i.item_id for i in items]
        self.assertEqual(
            ids,
            [
                "p0_unlock",
                "cpu_governor",
                "vf_profile",
                "persistence_mode",
                "shm_hugepages",
                "pcie_acs",
                "p0_unlock_system",
                "comm_patch",
            ],
        )
        self.assertEqual(items[0].tier, "no_sudo")
        self.assertEqual(items[0].group, "no_sudo")
        self.assertEqual(items[1].tier, "sudo_runtime")
        self.assertEqual(items[1].group, "core_sudo")
        self.assertEqual(items[3].group, "host_advisory")
        self.assertEqual(items[3].status, "HOST_FIX_SUDO")
        self.assertEqual(items[4].status, "HOST_FIX_SUDO")
        self.assertEqual(items[5].tier, "sudo_runtime")
        self.assertEqual(items[5].group, "host_advisory")
        self.assertEqual(items[5].status, "HOST_FIX_SUDO")
        self.assertEqual(items[6].group, "optional_sudo")
        self.assertEqual(items[7].tier, "optional_comm")
        self.assertEqual(items[7].group, "optional")
        active_ids = [a["id"] for a in active]
        self.assertIn("kernel_flags", active_ids)
        self.assertIn("rebar", active_ids)

        # Verify reboot kernel_flags lands in core_sudo before host_advisory
        probe_kf = _make_probe(p0_active=False, p0_system_active=False, with_warnings=True, with_upstream_manual=False)
        for o in probe_kf["optimizations"]:
            if o["id"] == "kernel_flags":
                o["status"] = "ELIGIBLE_REBOOT_REQUIRED"
        items_kf, _ = build_wizard_items(probe_kf)
        kf_ids = [i.item_id for i in items_kf]
        self.assertLess(kf_ids.index("kernel_flags"), kf_ids.index("persistence_mode"))
        self.assertEqual(items_kf[kf_ids.index("kernel_flags")].group, "core_sudo")

        # Every item including upstream/manual must have non-empty what & impact
        probe_full = _make_probe(p0_active=False, p0_system_active=False, with_warnings=True, with_upstream_manual=True)
        for o in probe_full["optimizations"]:
            if o["id"] == "kernel_flags":
                o["status"] = "ELIGIBLE_REBOOT_REQUIRED"
        full_items, _ = build_wizard_items(probe_full)
        for it in full_items:
            self.assertTrue(it.what.strip(), f"empty what on {it.item_id}")
            self.assertTrue(it.impact.strip(), f"empty impact on {it.item_id}")

    def test_tiered_batch_actions_n_c_a_and_range_formatting(self):
        self.assertEqual(_format_item_ranges([1]), "1")
        self.assertEqual(_format_item_ranges([1, 2, 3, 4]), "1-4")
        self.assertEqual(_format_item_ranges([1, 7]), "1, 7")
        self.assertEqual(_format_item_ranges([1, 2, 4, 5, 6]), "1-2, 4-6")

        probe = _make_probe(p0_active=False, p0_system_active=False, with_warnings=True, with_upstream_manual=False)
        calls: list[str] = []
        runner_calls: list[list[str]] = []

        def fake_p0(system=False, dry_run=True, revert=False):
            if not dry_run:
                calls.append("p0_sys" if system else "p0_user")
            return {"status": "dry-run" if dry_run else "unlocked", "target": "rc", "notes": []}

        # 1) 'n' runs only no_sudo items (p0_unlock), never touches sudo, optional comm, or runner_fn
        buf_n = io.StringIO()
        sess_n = WizardSession(
            self._ui(),
            sudo_mode="prompt",
            input_fn=_make_inputs(["n", "y", "", "b"]),
            runner_fn=lambda cmd: (runner_calls.append(cmd), SimpleNamespace(returncode=0))[1],
            probe_fn=lambda gddr6x_bin="": probe,
            is_root_fn=lambda: False,
            detect_engines_fn=lambda: {"installs": [], "docker_containers": []},
        )
        sess_n._baseline_prompted = True
        with (
            patch("frieza.wizard.apply_p0_unlock", side_effect=fake_p0),
            patch("frieza.wizard.apply_cpu_governor", side_effect=AssertionError("should not run")),
            patch("frieza.wizard.apply_persistence_mode", side_effect=AssertionError("should not run")),
            patch("frieza.wizard.apply_host_shm_memlock", side_effect=AssertionError("should not run")),
            redirect_stdout(buf_n),
        ):
            sess_n.run_wizard()
        self.assertEqual(calls, ["p0_user"])
        self.assertEqual(runner_calls, [])
        out_n = buf_n.getvalue()
        self.assertIn("HOST ADVISORIES", out_n)
        self.assertIn("WIZARD ACTIONS", out_n)
        self.assertIn("Sudo policy:", out_n)
        self.assertIn("What   :", out_n)
        self.assertIn("Impact :", out_n)
        self.assertIn("Bench & Share", out_n)
        self.assertIn("Apply no-sudo items only (items: 1)", out_n)
        self.assertIn("Apply core optimizations: no-sudo + sudo (items: 1-3)", out_n)
        self.assertIn("Apply all actionable items incl. advisories & optional (items: 1-8)", out_n)
        self.assertIn("NO-SUDO PASS 1/1", out_n)

        # 2) 'c' runs core (p0_unlock, cpu_governor, vf_profile), skips host advisories, optional_sudo & comm
        calls.clear()
        buf_c = io.StringIO()
        sess_c = WizardSession(
            self._ui(),
            sudo_mode="prompt",
            input_fn=_make_inputs(["c", "y", "n", "s", "p", "balanced", "", "p", "s", "s", "", "b"]),
            runner_fn=lambda cmd: (runner_calls.append(cmd), SimpleNamespace(returncode=0))[1],
            probe_fn=lambda gddr6x_bin="": probe,
            is_root_fn=lambda: False,
            detect_engines_fn=lambda: {"installs": [], "docker_containers": []},
        )
        sess_c._baseline_prompted = True
        with (
            patch("frieza.wizard.apply_p0_unlock", side_effect=fake_p0),
            patch("frieza.wizard.apply_cpu_governor", return_value={"status": "dry-run", "preview": "perf"}),
            patch("frieza.wizard.detect_p0_active", return_value=True),
            patch("frieza.wizard.auto_detect_3090_indices", return_value=(0, 5)),
            patch("frieza.wizard.collect_profile_status", side_effect=_fake_profile_status),
            patch("frieza.wizard.apply_persistence_mode", side_effect=AssertionError("should not run")),
            patch("frieza.wizard.apply_host_shm_memlock", side_effect=AssertionError("should not run")),
            redirect_stdout(buf_c),
        ):
            sess_c.run_wizard()
        self.assertEqual(calls, ["p0_user"])
        self.assertIn("CORE PASS 1/3", buf_c.getvalue())
        self.assertIn("CORE PASS 3/3", buf_c.getvalue())
        self.assertNotIn("GPU PERSISTENCE MODE", buf_c.getvalue().split("WIZARD ACTIONS")[1])

        # 3) 'a' steps through all 8 items including host advisories and optional_sudo
        calls.clear()
        buf_a = io.StringIO()
        # p0(n), cpu_gov(n,s), vf(p, balanced, '', p, s, s), pm(n,s), shm(n,s), acs(s), p0_sys(s), comm(s), b
        sess_a = WizardSession(
            self._ui(),
            sudo_mode="prompt",
            input_fn=_make_inputs(["a", "n", "n", "s", "p", "balanced", "", "p", "s", "s", "n", "s", "n", "s", "s", "s", "s", "b"]),
            runner_fn=lambda cmd: (runner_calls.append(cmd), SimpleNamespace(returncode=0))[1],
            probe_fn=lambda gddr6x_bin="": probe,
            is_root_fn=lambda: False,
            detect_engines_fn=lambda: {"installs": [], "docker_containers": []},
        )
        sess_a._baseline_prompted = True
        with (
            patch("frieza.wizard.apply_p0_unlock", side_effect=fake_p0),
            patch("frieza.wizard.apply_cpu_governor", return_value={"status": "dry-run", "preview": "perf"}),
            patch("frieza.wizard.detect_p0_active", return_value=True),
            patch("frieza.wizard.auto_detect_3090_indices", return_value=(0, 5)),
            patch("frieza.wizard.collect_profile_status", side_effect=_fake_profile_status),
            patch("frieza.wizard.apply_persistence_mode", return_value={"status": "dry-run", "preview": "pm"}),
            patch("frieza.wizard.apply_host_shm_memlock", return_value={"status": "dry-run", "preview": "shm"}),
            patch("frieza.wizard.apply_pcie_acs_disable", return_value={"status": "dry-run", "preview": "acs"}),
            redirect_stdout(buf_a),
        ):
            sess_a.run_wizard()
        self.assertIn("FULL PASS 4/8: GPU PERSISTENCE MODE", buf_a.getvalue())
        self.assertIn("FULL PASS 5/8: /DEV/SHM HUGEPAGES & MEMLOCK", buf_a.getvalue())
        self.assertIn("FULL PASS 8/8", buf_a.getvalue())

    def test_zero_sudo_p0_unlock_in_process_confirm_and_decline(self):
        calls: list[tuple[bool, bool]] = []
        runner_calls: list[list[str]] = []

        def fake_apply(system=False, dry_run=True, revert=False):
            calls.append((system, dry_run))
            return {
                "status": "dry-run" if dry_run else "unlocked",
                "target": "~/.nv/nvidia-application-profiles-rc",
                "preview": "{}",
                "notes": ["P0 ready"],
            }

        probe = _make_probe(p0_active=False, p0_system_active=True, with_warnings=False)
        # First confirm 'y'
        buf = io.StringIO()
        sess = WizardSession(
            self._ui(),
            sudo_mode="prompt",
            input_fn=_make_inputs(["1", "y", "b"]),
            runner_fn=lambda cmd: (runner_calls.append(cmd), SimpleNamespace(returncode=0))[1],
            probe_fn=lambda gddr6x_bin="": probe,
            is_root_fn=lambda: False,
        )
        sess._baseline_prompted = True
        with patch("frieza.wizard.apply_p0_unlock", side_effect=fake_apply), redirect_stdout(buf):
            rc = sess.run_wizard()
        self.assertEqual(rc, 0)
        self.assertEqual(calls, [(False, True), (False, False)])
        self.assertEqual(runner_calls, [])
        self.assertIn("UNLOCKED", buf.getvalue())

        # Next decline 'n'
        calls.clear()
        buf2 = io.StringIO()
        sess2 = WizardSession(
            self._ui(),
            sudo_mode="prompt",
            input_fn=_make_inputs(["1", "n", "b"]),
            runner_fn=lambda cmd: (runner_calls.append(cmd), SimpleNamespace(returncode=0))[1],
            probe_fn=lambda gddr6x_bin="": probe,
            is_root_fn=lambda: False,
        )
        sess2._baseline_prompted = True
        with patch("frieza.wizard.apply_p0_unlock", side_effect=fake_apply), redirect_stdout(buf2):
            sess2.run_wizard()
        self.assertEqual(calls, [(False, True)])
        self.assertEqual(runner_calls, [])

    def test_sudo_mode_none_never_invokes_runner_and_prints_summary(self):
        runner_calls: list[list[str]] = []
        probe = _make_probe(p0_active=True, p0_system_active=True, with_warnings=False)
        buf = io.StringIO()
        # Step through all: [1] cpu_governor (persist=n), [2] vf_profile (p, balanced, all='', p, s), [3] comm_patch (s)
        sess = WizardSession(
            self._ui(),
            sudo_mode="none",
            argv0="",
            input_fn=_make_inputs(["a", "n", "p", "balanced", "", "p", "s", "s", "b"]),
            runner_fn=lambda cmd: (runner_calls.append(cmd), SimpleNamespace(returncode=0))[1],
            probe_fn=lambda gddr6x_bin="": probe,
            is_root_fn=lambda: False,
            detect_engines_fn=lambda: {"installs": [], "docker_containers": []},
        )
        sess._baseline_prompted = True
        with (
            patch("frieza.wizard.apply_cpu_governor", return_value={"status": "dry-run", "preview": "perf"}),
            patch("frieza.wizard.detect_p0_active", return_value=True),
            patch("frieza.wizard.auto_detect_3090_indices", return_value=(0, 5)),
            patch("frieza.wizard.collect_profile_status", side_effect=_fake_profile_status),
            redirect_stdout(buf),
        ):
            rc = sess.run_wizard()
        self.assertEqual(rc, 0)
        self.assertEqual(runner_calls, [])
        out = buf.getvalue()
        self.assertIn("COPY-PASTE SUDO COMMANDS", out)
        self.assertIn("sudo frieza apply cpu-governor --yes", out)
        self.assertIn("sudo frieza profile balanced --gpus 0,5 --mem 1000", out)

    def test_sudo_mode_prompt_run_keep_and_skip(self):
        runner_calls: list[list[str]] = []
        probe = _make_probe(p0_active=True, p0_system_active=True, with_warnings=False)
        # Item 1 is cpu_governor
        for action, exp_runs, exp_summary in (
            ("r", 1, False),
            ("c", 0, True),
            ("", 0, True),
            ("s", 0, False),
        ):
            runner_calls.clear()
            buf = io.StringIO()
            sess = WizardSession(
                self._ui(),
                sudo_mode="prompt",
                argv0="",
                input_fn=_make_inputs(["1", "y", action, "b"]),
                runner_fn=lambda cmd: (runner_calls.append(cmd), SimpleNamespace(returncode=0))[1],
                probe_fn=lambda gddr6x_bin="": probe,
                is_root_fn=lambda: False,
            )
            sess._baseline_prompted = True
            with patch("frieza.wizard.apply_cpu_governor", return_value={"status": "dry-run", "preview": "perf"}), redirect_stdout(buf):
                sess.run_wizard()
            self.assertEqual(len(runner_calls), exp_runs, f"action={action!r}")
            if exp_runs:
                self.assertEqual(runner_calls[0][0], "sudo")
                self.assertEqual(runner_calls[0][-4:], ["apply", "cpu-governor", "--persist", "--yes"])
            out = buf.getvalue()
            if exp_summary:
                self.assertIn("COPY-PASTE SUDO COMMANDS", out)
            else:
                self.assertNotIn("COPY-PASTE SUDO COMMANDS", out)

    def test_vf_profile_rechecks_p0_fresh_mid_wizard(self):
        p0_state = {"val": False}
        runner_calls: list[list[str]] = []
        probe = _make_probe(p0_active=False, p0_system_active=True, with_warnings=False)

        def fake_p0_apply(system=False, dry_run=True, revert=False):
            if not dry_run:
                p0_state["val"] = True
            return {"status": "dry-run" if dry_run else "unlocked", "target": "~/.nv/rc", "notes": []}

        buf = io.StringIO()
        # Step through: p0_unlock ('y'), cpu_governor (persist='n', 's'), vf_profile (p, balanced, all='', p, s, 'c'), comm_patch ('s'), post-apply (''), 'b'
        sess = WizardSession(
            self._ui(),
            sudo_mode="prompt",
            input_fn=_make_inputs(["a", "y", "n", "s", "p", "balanced", "", "p", "s", "c", "s", "", "b"]),
            runner_fn=lambda cmd: (runner_calls.append(cmd), SimpleNamespace(returncode=0))[1],
            probe_fn=lambda gddr6x_bin="": probe,
            is_root_fn=lambda: False,
            detect_engines_fn=lambda: {"installs": [], "docker_containers": []},
        )
        sess._baseline_prompted = True
        with (
            patch("frieza.wizard.apply_p0_unlock", side_effect=fake_p0_apply),
            patch("frieza.wizard.apply_cpu_governor", return_value={"status": "dry-run", "preview": "perf"}),
            patch("frieza.wizard.detect_p0_active", side_effect=lambda: p0_state["val"]),
            patch("frieza.wizard.auto_detect_3090_indices", return_value=(0, 5)),
            patch("frieza.wizard.collect_profile_status", side_effect=_fake_profile_status),
            redirect_stdout(buf),
        ):
            sess.run_wizard()
        out = buf.getvalue()
        self.assertIn("P0 unlocked (+1700 P0 == +2200 P2 clock)", out)
        self.assertIn("+1000", out)
        self.assertNotIn("mem 2200", out)

    def test_upstream_and_manual_items_never_invoke_runner(self):
        runner_calls: list[list[str]] = []
        probe = _make_probe(p0_active=True, p0_system_active=True, with_warnings=False, with_upstream_manual=True)
        buf = io.StringIO()
        # 'a' excludes upstream_manual; upstream/manual items run cleanly via explicit item numbers 3, 4, 5, 6.
        items_u, _ = build_wizard_items(probe)
        u_nums = [str(idx) for idx, it in enumerate(items_u, start=1) if it.group == "upstream_manual"]
        self.assertTrue(len(u_nums) >= 3)
        sess = WizardSession(
            self._ui(),
            sudo_mode="prompt",
            input_fn=_make_inputs(["a", "n", "s", "p", "balanced", "", "p", "s", "s", "s", *u_nums, "b"]),
            runner_fn=lambda cmd: (runner_calls.append(cmd), SimpleNamespace(returncode=0))[1],
            probe_fn=lambda gddr6x_bin="": probe,
            is_root_fn=lambda: False,
            detect_engines_fn=lambda: {"installs": [], "docker_containers": []},
            pause_after_view=False,
        )
        sess._baseline_prompted = True
        with (
            patch("frieza.wizard.apply_cpu_governor", return_value={"status": "dry-run", "preview": "perf"}),
            patch("frieza.wizard.detect_p0_active", return_value=True),
            patch("frieza.wizard.auto_detect_3090_indices", return_value=(0, 5)),
            patch("frieza.wizard.collect_profile_status", side_effect=_fake_profile_status),
            patch("frieza.wizard.plan_p2p_driver", return_value={"commands": ["git clone p2p"], "notes": ["manual build"]}),
            patch("frieza.wizard.plan_tensor_unlock", return_value={"commands": ["git clone gpu-unlock"], "notes": ["manual build"]}),
            patch("frieza.wizard.build_vbios_guide", return_value={"cards": [], "steps": ["Enable ReBAR in BIOS"]}),
            redirect_stdout(buf),
        ):
            sess.run_wizard()
        self.assertEqual(runner_calls, [])
        out = buf.getvalue()
        self.assertIn("FULL PASS 3/3", out)
        self.assertIn("UPSTREAM GUIDE: P2P-DRIVER", out)
        self.assertIn("UPSTREAM GUIDE: TENSOR-UNLOCK", out)
        self.assertIn("VBIOS & BIOS CHECKLIST", out)

    def test_menu_sudo_switch_env_docker_comm_and_cli_json(self):
        probe = _make_probe(p0_active=True, p0_system_active=True, with_warnings=False)
        with tempfile.TemporaryDirectory() as td:
            vllm_dir = Path(td) / "vllm"
            vllm_dir.mkdir()
            comm_calls: list[bool] = []

            def fake_patch_vllm(target_dir, revert=False, dry_run=True):
                comm_calls.append(dry_run)
                return {
                    "status": "would_patch" if dry_run else "patched",
                    "target": str(target_dir / "cuda_communicator.py"),
                    "backup": str(target_dir / "cuda_communicator.py.bak"),
                }

            buf = io.StringIO()
            # s -> 2 (none), s -> 1 (prompt), 6 (env/docker: vllm, 2), 5 (comm: install, m=custom, vllm, dir, y), q
            sess = WizardSession(
                self._ui(),
                sudo_mode="prompt",
                input_fn=_make_inputs(["s", "2", "s", "1", "6", "vllm", "2", "5", "i", "m", "vllm", str(vllm_dir), "y", "q"]),
                probe_fn=lambda gddr6x_bin="": probe,
                is_root_fn=lambda: False,
                detect_engines_fn=lambda: {"installs": [], "docker_containers": []},
                pause_after_view=False,
            )
            with (
                patch("frieza.wizard.patch_vllm", side_effect=fake_patch_vllm),
                patch("frieza.wizard.detect_humming_version", return_value={"installed": True, "version": "0.1.20", "needs_upgrade": True, "min_recommended": "0.1.21.post1"}),
                redirect_stdout(buf),
            ):
                rc = sess.run_menu()
            self.assertEqual(rc, 0)
            self.assertEqual(sess.sudo_mode, "prompt")
            self.assertEqual(comm_calls, [True, False])
            out = buf.getvalue()
            self.assertNotIn("SCOPED SUDOERS SNIPPET", out)
            self.assertNotIn("/etc/sudoers.d/", out)
            self.assertIn("ENV PROFILE: VLLM", out)
            self.assertIn("DOCKER ARGS", out)
            self.assertIn("0.1.21.post1", out)
            self.assertIn("VLLM Communicator Installed", out)

        out_j = io.StringIO()
        with patch("frieza.cli.run_probe", return_value=probe), redirect_stdout(out_j):
            rc_j = main(["--json", "wizard"])
        self.assertEqual(rc_j, 0)
        payload = json.loads(out_j.getvalue())
        self.assertIn("actionable", payload)
        self.assertIn("active", payload)
        self.assertTrue(any(i["item_id"] == "cpu_governor" for i in payload["actionable"]))
        for entry in payload["actionable"]:
            self.assertTrue(entry.get("what"), f"missing what in json for {entry['item_id']}")
            self.assertTrue(entry.get("impact"), f"missing impact in json for {entry['item_id']}")

    def test_nonzero_sudo_rc_and_eof_exit_gracefully(self):
        probe = _make_probe(p0_active=True, p0_system_active=True, with_warnings=False)
        buf = io.StringIO()
        sess = WizardSession(
            self._ui(),
            sudo_mode="prompt",
            input_fn=_make_inputs(["1", "n", "r"]),  # EOF right after failure returns cleanly
            runner_fn=lambda _cmd: SimpleNamespace(returncode=1),
            probe_fn=lambda gddr6x_bin="": probe,
            is_root_fn=lambda: False,
        )
        sess._baseline_prompted = True
        with patch("frieza.wizard.apply_cpu_governor", return_value={"status": "dry-run", "preview": "perf"}), redirect_stdout(buf):
            rc = sess.run_wizard()
        self.assertEqual(rc, 0)
        self.assertIn("SUDO COMMAND FAILED", buf.getvalue())

        exec_argv, display_cmd = resolve_frieza_invocation("")
        self.assertEqual(exec_argv[-2:], ["-m", "frieza.cli"])
        self.assertEqual(display_cmd, "frieza")

    def test_memlock_relogin_hides_shm_item_and_shows_note(self):
        probe = _make_probe(p0_active=True, p0_system_active=True, with_warnings=False)
        probe["host_audit"].update(
            {
                "shm_huge": "within_size",
                "memlock_kib": 8192,
                "memlock_configured": True,
                "memlock_relogin_needed": True,
            }
        )
        items, _ = build_wizard_items(probe)
        self.assertFalse(any(i.item_id == "shm_hugepages" for i in items))
        buf = io.StringIO()
        sess = WizardSession(self._ui(), input_fn=_make_inputs(["b"]), probe_fn=lambda gddr6x_bin="": probe, is_root_fn=lambda: False)
        with redirect_stdout(buf):
            sess.run_wizard()
        self.assertIn("new SSH/login session", buf.getvalue())

    def test_profile_split_and_single_group_status_render(self):
        from frieza.cli import _render_profile_status

        st_single = _fake_profile_status((0, 5), ())
        rendered_s = _render_profile_status(self._ui(), st_single)
        self.assertIn("Total", rendered_s)
        self.assertNotIn("Worker", rendered_s)
        self.assertNotIn("TIER", rendered_s)

        st_split = _fake_profile_status((0,), (5,))
        st_split["gpus"][1]["role"] = "worker"
        st_split["main_total_w"] = 30.0
        st_split["worker_total_w"] = 30.0
        rendered_sp = _render_profile_status(self._ui(), st_split)
        self.assertIn("TIER", rendered_sp)
        self.assertIn("Primary 30W", rendered_sp)
        self.assertIn("Secondary 30W", rendered_sp)

        probe = _make_probe(p0_active=True, p0_system_active=True, with_warnings=False)
        # Item 2 is vf_profile; choose 'n' to split into Primary 0, Secondary 5, keep command
        buf = io.StringIO()
        sess = WizardSession(
            self._ui(),
            sudo_mode="none",
            argv0="",
            input_fn=_make_inputs(["2", "p", "balanced", "n", "0", "5", "p", "s", "b"]),
            probe_fn=lambda gddr6x_bin="": probe,
            is_root_fn=lambda: False,
        )
        sess._baseline_prompted = True
        with (
            patch("frieza.wizard.detect_p0_active", return_value=True),
            patch("frieza.wizard.auto_detect_3090_indices", return_value=(0, 5)),
            patch("frieza.wizard.collect_profile_status", side_effect=_fake_profile_status),
            redirect_stdout(buf),
        ):
            sess.run_wizard()
        self.assertIn("sudo frieza profile balanced --main-gpus 0 --worker-gpus 5 --mem 1000", buf.getvalue())

    def test_comm_autodetect_both_and_docker_only(self):
        probe = _make_probe(p0_active=True, p0_system_active=True, with_warnings=False)
        with tempfile.TemporaryDirectory() as td:
            v_dir = Path(td) / "vllm"
            s_dir = Path(td) / "sglang"
            v_dir.mkdir()
            s_dir.mkdir()
            patched: list[str] = []

            def fake_v(d, revert=False, dry_run=True):
                if not dry_run:
                    patched.append("vllm")
                return {"status": "would_patch" if dry_run else "patched", "target": str(d), "backup": str(d) + ".bak"}

            def fake_s(d, revert=False, dry_run=True):
                if not dry_run:
                    patched.append("sglang")
                return {"status": "would_patch" if dry_run else "patched", "target": str(d), "backup": str(d) + ".bak"}

            det_both = {
                "installs": [
                    {"engine": "vllm", "path": str(v_dir), "patched": False, "humming": {"needs_upgrade": False}, "source": "venv/conda"},
                    {"engine": "sglang", "path": str(s_dir), "patched": False, "humming": None, "source": "venv/conda"},
                ],
                "docker_containers": [],
            }
            buf = io.StringIO()
            # Item 3 is comm_patch -> 'a' installs both unpatched -> confirm 'y' for each
            sess = WizardSession(
                self._ui(),
                input_fn=_make_inputs(["3", "a", "y", "y", "b"]),
                probe_fn=lambda gddr6x_bin="": probe,
                is_root_fn=lambda: False,
                detect_engines_fn=lambda: det_both,
            )
            sess._baseline_prompted = True
            with (
                patch("frieza.wizard.patch_vllm", side_effect=fake_v),
                patch("frieza.wizard.patch_sglang", side_effect=fake_s),
                patch("frieza.wizard.detect_humming_version", return_value={"needs_upgrade": False}),
                redirect_stdout(buf),
            ):
                sess.run_wizard()
            self.assertEqual(patched, ["vllm", "sglang"])
            self.assertIn("do not conflict", buf.getvalue())

            # Docker-only detection displays notice and skips cleanly on Enter
            buf_dk = io.StringIO()
            det_dk = {"installs": [], "docker_containers": [{"name": "srv-vllm", "image": "vllm/vllm-openai", "engine": "vllm"}]}
            sess_dk = WizardSession(
                self._ui(),
                input_fn=_make_inputs(["3", "", "b"]),
                probe_fn=lambda gddr6x_bin="": probe,
                is_root_fn=lambda: False,
                detect_engines_fn=lambda: det_dk,
            )
            sess_dk._baseline_prompted = True
            with redirect_stdout(buf_dk):
                sess_dk.run_wizard()
            out_dk = buf_dk.getvalue()
            self.assertIn("CONTAINERIZED ENGINES DETECTED", out_dk)
            self.assertIn("srv-vllm", out_dk)

    def test_baseline_prompt_and_post_apply_bundle_and_reboot_reminder(self):
        probe = _make_probe(p0_active=False, p0_system_active=False, with_warnings=False)
        probe["gpus"][0]["compute_apps"] = [{"pid": 123}]
        fake_bench = {
            "gpus": {"0": {"bf16_tflops": 141.0, "fp16_tflops": 142.0, "d2d_gb_s": 941.0, "mid_pstate": "P0", "mid_mem_mhz": 10601, "junc_c": 60.0}},
            "pcie_dma": {"h2d_gb_s": 26.0, "d2h_gb_s": 25.8, "bidir_gb_s": 44.0},
            "new_xids": 0,
        }
        with tempfile.TemporaryDirectory() as td:
            home = Path(td)
            sdir = home / ".config/frieza/snapshots"
            buf = io.StringIO()
            # Baseline 'b', batch 'n', confirm p0 'y', post-apply 'b' (re-bench + share bundle), exit 'b'
            sess = WizardSession(
                self._ui(),
                input_fn=_make_inputs(["b", "n", "y", "b", "b"]),
                probe_fn=lambda gddr6x_bin="": probe,
                is_root_fn=lambda: False,
            )
            with (
                patch("frieza.wizard.snapshot_dir", return_value=sdir),
                patch("frieza.wizard.resolve_user_home", return_value=home),
                patch("frieza.wizard.auto_detect_3090_indices", return_value=(0,)),
                patch("frieza.wizard.run_bench", return_value=fake_bench),
                patch("frieza.wizard._has_torch", return_value=True),
                patch("frieza.wizard.apply_p0_unlock", return_value={"status": "unlocked", "target": "rc", "notes": []}),
                patch("frieza.wizard.export_png", return_value=(False, "no rasterizer")),
                redirect_stdout(buf),
            ):
                orig_cwd = Path.cwd()
                import os

                os.chdir(home)
                try:
                    sess.run_wizard()
                finally:
                    os.chdir(orig_cwd)
            self.assertTrue((sdir / "before.json").is_file())
            self.assertTrue((sdir / "after.json").is_file())
            self.assertTrue((home / "frieza-results.svg").is_file())
            self.assertTrue((home / "frieza-results.txt").is_file())
            self.assertTrue((home / "frieza-results_diff.json").is_file())
            out = buf.getvalue()
            self.assertIn("active compute processes", out)
            self.assertIn("BASELINE SAVED", out)
            self.assertIn("Shareable Results Bundle Ready", out)

        # Reboot reminder when kernel_flags is applied
        probe_kf = _make_probe(p0_active=True, p0_system_active=True, with_warnings=False)
        for o in probe_kf["optimizations"]:
            if o["id"] == "kernel_flags":
                o["status"] = "ELIGIBLE_REBOOT_REQUIRED"
        buf_kf = io.StringIO()
        items_kf, _ = build_wizard_items(probe_kf)
        kf_idx = next(i for i, it in enumerate(items_kf, start=1) if it.item_id == "kernel_flags")
        sess_kf = WizardSession(
            self._ui(),
            sudo_mode="prompt",
            input_fn=_make_inputs(["c", "n", "s", "p", "balanced", "", "p", "s", "s", "r", "b"]),
            runner_fn=lambda _cmd: SimpleNamespace(returncode=0),
            probe_fn=lambda gddr6x_bin="": probe_kf,
            is_root_fn=lambda: False,
        )
        sess_kf._baseline_prompted = True
        self.assertGreaterEqual(kf_idx, 1)
        with (
            patch("frieza.wizard.apply_cpu_governor", return_value={"status": "dry-run", "preview": "perf"}),
            patch("frieza.wizard.detect_p0_active", return_value=True),
            patch("frieza.wizard.auto_detect_3090_indices", return_value=(0, 5)),
            patch("frieza.wizard.collect_profile_status", side_effect=_fake_profile_status),
            patch("frieza.wizard.plan_or_apply_kernel_flags", return_value={"status": "dry-run", "preview": "iommu=pt"}),
            redirect_stdout(buf_kf),
        ):
            sess_kf.run_wizard()
        self.assertIn("Reboot required before benchmarking", buf_kf.getvalue())

    def test_question_mark_explainer_preserve_python_and_profile_pl_tune(self):
        probe = _make_probe(p0_active=False, p0_system_active=True, with_warnings=False)
        buf = io.StringIO()
        sess = WizardSession(
            self._ui(),
            input_fn=_make_inputs(["?1", "b"]),
            probe_fn=lambda gddr6x_bin="": probe,
            is_root_fn=lambda: False,
            pause_after_view=False,
        )
        sess._baseline_prompted = True
        with redirect_stdout(buf):
            sess.run_wizard()
        out = buf.getvalue()
        self.assertIn("DETAILS FOR ITEM 1:", out)
        self.assertIn("Notes  :", out)
        self.assertIn("Undo   :", out)

        exec_cmd, _ = sess._format_cli_cmd(["tune"], use_sudo=True, preserve_python=True)
        self.assertEqual(exec_cmd[0], "sudo")
        self.assertEqual(exec_cmd[1], sys.executable)

        # Keep PL ([k]), factory PL ([f]) on stock, and tune ([t]) inside V/F step.
        probe_vf = _make_probe(p0_active=True, p0_system_active=True, with_warnings=False)
        for o in probe_vf["optimizations"]:
            if o["id"] == "vf_profile":
                o["status"] = "ELIGIBLE_RUNTIME_SUDO"
        runner_calls: list[list[str]] = []

        # 1) balanced + keep PL + full mem ('f')
        buf_k = io.StringIO()
        sess_k = WizardSession(
            self._ui(),
            sudo_mode="none",
            argv0="",
            input_fn=_make_inputs(["2", "p", "balanced", "", "k", "f", "b"]),
            probe_fn=lambda gddr6x_bin="": probe_vf,
            is_root_fn=lambda: False,
        )
        sess_k._baseline_prompted = True
        with (
            patch("frieza.wizard.detect_p0_active", return_value=True),
            patch("frieza.wizard.auto_detect_3090_indices", return_value=(0, 5)),
            patch("frieza.wizard.collect_profile_status", side_effect=_fake_profile_status),
            redirect_stdout(buf_k),
        ):
            sess_k.run_wizard()
        self.assertIn("--keep-pl --mem 1700", buf_k.getvalue())

        # 2) stock + factory PL
        buf_f = io.StringIO()
        sess_f = WizardSession(
            self._ui(),
            sudo_mode="none",
            argv0="",
            input_fn=_make_inputs(["2", "p", "stock", "", "f", "b"]),
            probe_fn=lambda gddr6x_bin="": probe_vf,
            is_root_fn=lambda: False,
        )
        sess_f._baseline_prompted = True
        with (
            patch("frieza.wizard.detect_p0_active", return_value=True),
            patch("frieza.wizard.auto_detect_3090_indices", return_value=(0, 5)),
            patch("frieza.wizard.collect_profile_status", side_effect=_fake_profile_status),
            redirect_stdout(buf_f),
        ):
            sess_f.run_wizard()
        self.assertIn("profile stock --gpus 0,5 --factory-pl", buf_f.getvalue())

        # 3) tune flow ('t') runs with preserve_python=True
        buf_t = io.StringIO()
        sess_t = WizardSession(
            self._ui(),
            sudo_mode="prompt",
            input_fn=_make_inputs(["2", "t", "", "8", "r", "b"]),
            runner_fn=lambda cmd: (runner_calls.append(cmd), SimpleNamespace(returncode=0))[1],
            probe_fn=lambda gddr6x_bin="": probe_vf,
            is_root_fn=lambda: False,
        )
        sess_t._baseline_prompted = True
        with (
            patch("frieza.wizard.detect_p0_active", return_value=True),
            patch("frieza.wizard.auto_detect_3090_indices", return_value=(0,)),
            patch("frieza.wizard._has_torch", return_value=True),
            patch("frieza.wizard.run_tune", return_value={"status": "dry-run", "gpc_steps_mhz": [90], "mem_steps_mhz": [1200], "estimated_total_s": 16.0}),
            redirect_stdout(buf_t),
        ):
            sess_t.run_wizard()
        self.assertEqual(len(runner_calls), 1)
        self.assertEqual(runner_calls[0][:2], ["sudo", sys.executable])
        self.assertIn("tune", runner_calls[0])

    def test_neon_ux_regressions_binning_fedora_preserve_py_pause_from_menu_and_update(self):
        # 1) preserve_python=True includes sys.executable in display_str too
        sess_py = WizardSession(self._ui(), argv0="/tmp/venv/bin/frieza", is_root_fn=lambda: False)
        ex_cmd, disp_cmd = sess_py._format_cli_cmd(["tune"], use_sudo=True, preserve_python=True)
        self.assertEqual(ex_cmd[:2], ["sudo", sys.executable])
        self.assertIn(sys.executable, disp_cmd)

        # 2) pipx / venv path must NOT shorten to bare `sudo frieza`
        with tempfile.TemporaryDirectory() as td_p:
            fake_bin = Path(td_p) / "pipx/venvs/frieza/bin/frieza"
            fake_bin.parent.mkdir(parents=True)
            fake_bin.write_text("#!/usr/bin/env python3\n", encoding="utf-8")
            with patch("frieza.wizard.shutil.which", return_value=str(fake_bin)):
                ex_v, disp_v = resolve_frieza_invocation(str(fake_bin), for_sudo=True)
            self.assertNotEqual(disp_v, "frieza")
            self.assertIn("pipx", disp_v)
            self.assertTrue(ex_v)

        # 3) binning.json per-GPU validation blocks +2200 under P0
        probe_vf = _make_probe(p0_active=True, p0_system_active=True, with_warnings=False)
        with tempfile.TemporaryDirectory() as td:
            home = Path(td)
            cfg = home / ".config/frieza"
            cfg.mkdir(parents=True)
            (cfg / "binning.json").write_text(
                json.dumps({"gpus": {"0": {"best_gpc_mhz": 120, "best_mem_mhz": 2200}}}),
                encoding="utf-8",
            )
            buf_bin = io.StringIO()
            sess_bin = WizardSession(
                self._ui(),
                sudo_mode="none",
                input_fn=_make_inputs(["2", "b", "balanced", "", "p", "b"]),
                probe_fn=lambda gddr6x_bin="": probe_vf,
                is_root_fn=lambda: False,
                pause_after_view=False,
            )
            sess_bin._baseline_prompted = True
            with (
                patch("frieza.wizard.resolve_user_home", return_value=home),
                patch("frieza.wizard.detect_p0_active", return_value=True),
                patch("frieza.wizard.auto_detect_3090_indices", return_value=(0,)),
                patch("frieza.wizard.collect_profile_status", side_effect=_fake_profile_status),
                redirect_stdout(buf_bin),
            ):
                sess_bin.run_wizard()
            self.assertIn("ERROR", buf_bin.getvalue())
            self.assertIn("2200", buf_bin.getvalue())

        # 4) Fedora grubby preview does NOT report "1 change applied"
        probe_kf = _make_probe(p0_active=True, p0_system_active=True, with_warnings=False)
        for o in probe_kf["optimizations"]:
            if o["id"] == "kernel_flags":
                o["status"] = "ELIGIBLE_REBOOT_REQUIRED"
        buf_fed = io.StringIO()
        sess_fed = WizardSession(
            self._ui(),
            sudo_mode="prompt",
            input_fn=_make_inputs(["1", "b"]),
            probe_fn=lambda gddr6x_bin="": probe_kf,
            is_root_fn=lambda: False,
            pause_after_view=False,
        )
        sess_fed._baseline_prompted = True
        with (
            patch(
                "frieza.wizard.plan_or_apply_kernel_flags",
                return_value={"status": "preview", "bootloader": "grubby", "commands": "sudo grubby --update-kernel=ALL --args='iommu=pt'", "notes": []},
            ),
            redirect_stdout(buf_fed),
        ):
            sess_fed.run_wizard()
        self.assertNotIn("1 change", buf_fed.getvalue())

        # 5) pause_after_view=True actually prompts Enter
        prompts: list[str] = []

        def cap_input(prompt: str) -> str:
            prompts.append(prompt)
            return ["?1", "", "b"][len(prompts) - 1]

        buf_pv = io.StringIO()
        sess_pv = WizardSession(
            self._ui(),
            input_fn=cap_input,
            probe_fn=lambda gddr6x_bin="": _make_probe(p0_active=False, p0_system_active=True, with_warnings=False),
            is_root_fn=lambda: False,
            pause_after_view=True,
        )
        sess_pv._baseline_prompted = True
        with redirect_stdout(buf_pv):
            sess_pv.run_wizard()
        self.assertTrue(any("Enter" in p for p in prompts), f"Expected Enter pause prompt, got {prompts}")

        # 6) from_menu=False shows "Exit wizard"
        buf_fm = io.StringIO()
        sess_fm = WizardSession(
            self._ui(),
            input_fn=_make_inputs(["b"]),
            probe_fn=lambda gddr6x_bin="": _make_probe(p0_active=True, p0_system_active=True, with_warnings=False),
            is_root_fn=lambda: False,
        )
        sess_fm._baseline_prompted = True
        with redirect_stdout(buf_fm):
            sess_fm.run_wizard(from_menu=False)
        self.assertIn("Exit wizard", buf_fm.getvalue())

        # 7) main menu 'u' invokes _check_update
        buf_u = io.StringIO()
        sess_u = WizardSession(
            self._ui(),
            input_fn=_make_inputs(["u", "q"]),
            probe_fn=lambda gddr6x_bin="": _make_probe(p0_active=True, p0_system_active=True, with_warnings=False),
            is_root_fn=lambda: False,
            pause_after_view=False,
        )
        with patch("frieza.cli._check_update", return_value=0) as mock_upd, redirect_stdout(buf_u):
            sess_u.run_menu()
        mock_upd.assert_called_once_with(as_json=False)


if __name__ == "__main__":
    unittest.main()
