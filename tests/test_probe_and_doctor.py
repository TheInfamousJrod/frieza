"""Unit tests for topology parsing and eligibility matrix generation."""
from __future__ import annotations

from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from frieza.probe import (
    audit_host_env,
    build_eligibility_matrix,
    parse_gpu_unlock_bdfs,
    parse_nvidia_smi_q_details,
    parse_p2p_matrix,
    parse_topo_nvlink_pairs,
)


class TestProbeAndDoctor(unittest.TestCase):
    def test_topo_and_p2p_parsing(self):
        topo = (
            "        GPU0    GPU1    GPU2    GPU3\n"
            "GPU0     X      NV4     PHB     SYS\n"
            "GPU1    NV4      X      SYS     PHB\n"
            "GPU2    PHB     SYS      X      NV4\n"
            "GPU3    SYS     PHB     NV4      X\n"
        )
        self.assertEqual(parse_topo_nvlink_pairs(topo), [(0, 1), (2, 3)])
        p2p = (
            "        GPU0    GPU1    GPU2    GPU3\n"
            "GPU0     X      OK      OK      OK\n"
            "GPU1    OK       X      OK      OK\n"
            "GPU2    OK      OK       X      OK\n"
            "GPU3    OK      OK      OK       X\n"
        )
        self.assertEqual(parse_p2p_matrix(p2p, {0, 1, 2, 3}), (12, 12))

    def test_bridgeless_eligibility_explicitly_mentions_pcie(self):
        gpus = [
            {"index": 0, "is_3090": True, "bar1_mib": 256},
            {"index": 1, "is_3090": True, "bar1_mib": 256},
        ]
        topo = {"nvlink_pairs_count": 0, "p2p_ok_3090_pairs": 0, "p2p_total_3090_pairs": 2}
        opts = build_eligibility_matrix(
            gpus,
            topo,
            driver={"version": "595.112.07"},
            p0={"active": False},
            gpu_unlock={"loaded": False},
            cpu={"governor": "schedutil", "epp": "balance_performance"},
            boot={"has_iommu_pt": False, "has_pcie_aspm_off": False, "has_pci_realloc": False, "uefi": True},
        )
        comm = next(o for o in opts if o["id"] == "comm_patch")
        self.assertIn("bridgeless PCIe", comm["summary"])
        self.assertEqual(comm["status"], "OPTIONAL_ENGINE")
        rebar = next(o for o in opts if o["id"] == "rebar")
        self.assertEqual(rebar["status"], "MANUAL_BIOS_OR_VBIOS")

    def test_nvlink_quad_matrix(self):
        gpus = [{"index": i, "is_3090": True, "bar1_mib": 32768} for i in range(4)]
        topo = {"nvlink_pairs_count": 2, "p2p_ok_3090_pairs": 12, "p2p_total_3090_pairs": 12}
        opts = build_eligibility_matrix(
            gpus,
            topo,
            driver={"version": "595.112.07"},
            p0={"active": True},
            gpu_unlock={"loaded": True},
            cpu={"governor": "performance", "epp": "performance"},
            boot={"has_iommu_pt": True, "has_pcie_aspm_off": True, "has_pci_realloc": True, "uefi": True},
        )
        comm = next(o for o in opts if o["id"] == "comm_patch")
        self.assertIn("NVLink4", comm["summary"])
        self.assertIn("bridgeless PCIe", comm["summary"])
        p2p = next(o for o in opts if o["id"] == "p2p_driver")
        self.assertEqual(p2p["status"], "ALREADY_ACTIVE")

    def test_nvidia_smi_q_section_isolation_and_hex_decode(self):
        sample = (
            "GPU 00000000:01:00.0\n"
            "    VBIOS Version : 94.02.42.80.9F\n"
            "    PCI\n"
            "        Device Id : 0x220410DE\n"
            "        Sub System Id : 0x161319DA\n"
            "        GPU Link Info\n"
            "            PCIe Generation\n"
            "                Max : 4\n"
            "                Current : 4\n"
            "            Link Width\n"
            "                Max : 16x\n"
            "                Current : 16x\n"
            "    BAR1 Memory Usage\n"
            "        Total : 32768 MiB\n"
            "    FB Memory Usage\n"
            "        Total : 24576 MiB\n"
        )
        parsed = parse_nvidia_smi_q_details(sample)
        d = parsed["0000:01:00.0"]
        self.assertEqual(d["devid_raw"], "10de:2204")
        self.assertEqual(d["subsys_raw"], "19da:1613")
        self.assertEqual(d["bar1_mib"], 32768)

    def test_vf_profile_detects_live_offsets(self):
        gpus = [{"index": 0, "is_3090": True, "bar1_mib": 32768, "gpc_offset_mhz": 120, "mem_offset_mhz": 1700}]
        opts = build_eligibility_matrix(
            gpus,
            {"nvlink_pairs_count": 0, "p2p_ok_3090_pairs": 0, "p2p_total_3090_pairs": 0},
            driver={"version": "595.112.07"},
            p0={"active": True},
            gpu_unlock={"loaded": True},
            cpu={"governor": "performance", "epp": "performance"},
            boot={"has_iommu_pt": True, "has_pcie_aspm_off": True, "has_pci_realloc": False, "uefi": True},
        )
        vf = next(o for o in opts if o["id"] == "vf_profile")
        self.assertEqual(vf["status"], "ALREADY_ACTIVE")

    def test_small_bar1_p2p_hang_warning_and_gpu_unlock_bdf_check(self):
        gpus = [
            {"index": 0, "is_3090": True, "bar1_mib": 256, "pci_bus_id": "0000:01:00.0"},
            {"index": 1, "is_3090": True, "bar1_mib": 32768, "pci_bus_id": "0000:02:00.0"},
        ]
        topo = {"nvlink_pairs_count": 1, "p2p_ok_3090_pairs": 2, "p2p_total_3090_pairs": 2}
        bdfs = parse_gpu_unlock_bdfs(
            "kernel: pci 0000:01:00.0: gpu_unlock: unlocked\n"
            "kernel: pci 0000:02:00.0: gpu_unlock: unlocked\n"
        )
        self.assertEqual(bdfs, {"0000:01:00.0", "0000:02:00.0"})
        opts = build_eligibility_matrix(
            gpus,
            topo,
            driver={"version": "595.112.07"},
            p0={"active": True},
            gpu_unlock={"loaded": True, "unlocked_bdfs": ["0000:01:00.0"], "missing_bdfs": ["0000:02:00.0"]},
            cpu={"governor": "performance", "epp": "performance"},
            boot={"has_iommu_pt": True, "has_pcie_aspm_off": True, "has_pci_realloc": False, "uefi": True},
        )
        p2p = next(o for o in opts if o["id"] == "p2p_driver")
        self.assertEqual(p2p["status"], "WARNING_SMALL_BAR1_HANG_RISK")
        tu = next(o for o in opts if o["id"] == "tensor_unlock")
        self.assertEqual(tu["status"], "ELIGIBLE_REBOOT_REQUIRED")
        self.assertIn("0000:02:00.0", tu["summary"])

    def test_audit_host_env_warnings(self):
        gpus = [
            {"index": 0, "is_3090": True, "pci_bus_id": "n/a", "persistence_mode": "Disabled", "pcie_gen": "4/4", "pcie_width": "x16/x16"},
            {"index": 1, "is_3090": True, "pci_bus_id": "n/a", "persistence_mode": "Enabled", "pcie_gen": "4/4", "pcie_width": "x8/x16"},
        ]
        res = audit_host_env(
            gpus,
            env={"PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True", "CUDA_DEVICE_MAX_CONNECTIONS": "1"},
            mounts_text="tmpfs /dev/shm tmpfs rw,nosuid,nodev,inode64 0 0\n",
            persistenced_args="/usr/bin/nvidia-persistenced --no-persistence-mode",
            numa_balancing_text="0",
            memlock_kib=8192,
            memlock_configured=False,
        )
        joined = "\n".join(res["warnings"])
        self.assertIn("Persistence mode disabled", joined)
        self.assertIn("--no-persistence-mode", joined)
        self.assertIn("huge=within_size", joined)
        self.assertIn("RLIMIT_MEMLOCK", joined)
        self.assertIn("expandable_segments:True", joined)
        self.assertIn("SGLang", joined)
        self.assertIn("CUDA_DEVICE_MAX_CONNECTIONS=1", joined)
        self.assertIn("x8", joined)

    def test_detect_humming_version_and_audit_warning(self):
        import tempfile
        from frieza.probe import _parse_humming_tuple, detect_humming_version

        self.assertEqual(_parse_humming_tuple("0.1.20"), (0, 1, 20, 0))
        self.assertEqual(_parse_humming_tuple("0.1.21"), (0, 1, 21, 0))
        self.assertEqual(_parse_humming_tuple("0.1.21.post1"), (0, 1, 21, 1))
        self.assertEqual(_parse_humming_tuple("0.1.22"), (0, 1, 22, 0))
        self.assertLess(_parse_humming_tuple("0.1.20"), (0, 1, 21, 1))
        self.assertLess(_parse_humming_tuple("0.1.21"), (0, 1, 21, 1))
        self.assertGreaterEqual(_parse_humming_tuple("0.1.21.post1"), (0, 1, 21, 1))
        self.assertGreater(_parse_humming_tuple("0.1.22"), (0, 1, 21, 1))

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            vllm_dir = root / "vllm"
            vllm_dir.mkdir()
            hv = root / "humming" / "_version.py"
            hv.parent.mkdir()
            hv.write_text('__version__ = "0.1.20"\n', encoding="utf-8")
            info = detect_humming_version(vllm_dir)
            self.assertTrue(info["installed"])
            self.assertEqual(info["version"], "0.1.20")
            self.assertTrue(info["needs_upgrade"])

            res = audit_host_env([], env={}, mounts_text="", persistenced_args="", numa_balancing_text="0", memlock_kib="unlimited", humming_info=info)
            self.assertTrue(any("0.1.21.post1" in w for w in res["warnings"]))

            hv.write_text('__version__ = "0.1.21.post1"\n', encoding="utf-8")
            info2 = detect_humming_version(vllm_dir)
            self.assertFalse(info2["needs_upgrade"])
            res2 = audit_host_env([], env={}, mounts_text="", persistenced_args="", numa_balancing_text="0", memlock_kib="unlimited", humming_info=info2)
            self.assertFalse(any("humming-kernels" in w for w in res2["warnings"]))

    def test_memlock_configured_on_disk_and_relogin_note(self):
        import tempfile
        from frieza.probe import _memlock_configured_on_disk

        with tempfile.TemporaryDirectory() as td:
            ld = Path(td) / "limits.d"
            ld.mkdir()
            lc = Path(td) / "limits.conf"
            self.assertFalse(_memlock_configured_on_disk(limits_dir=ld, limits_conf=lc))
            (ld / "99-frieza-memlock.conf").write_text("# comment\n* soft memlock unlimited\n", encoding="utf-8")
            self.assertTrue(_memlock_configured_on_disk(limits_dir=ld, limits_conf=lc))

        res = audit_host_env(
            [],
            env={},
            mounts_text="tmpfs /dev/shm tmpfs rw,huge=within_size 0 0\n",
            persistenced_args="",
            numa_balancing_text="0",
            memlock_kib=8192,
            memlock_configured=True,
        )
        self.assertTrue(res["memlock_configured"])
        self.assertTrue(res["memlock_relogin_needed"])
        self.assertFalse(any("RLIMIT_MEMLOCK" in w for w in res["warnings"]))
        self.assertTrue(any("new SSH/login session" in n for n in res["notes"]))

    def test_detect_inference_engines_finds_vllm_and_sglang(self):
        import tempfile
        from frieza.probe import detect_inference_engines

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            sp = root / ".venv-ai" / "lib" / "python3.12" / "site-packages"
            v_anchor = sp / "vllm" / "distributed" / "device_communicators" / "cuda_communicator.py"
            v_anchor.parent.mkdir(parents=True)
            v_anchor.write_text("# stock vllm\n", encoding="utf-8")
            hum_v = sp / "humming" / "_version.py"
            hum_v.parent.mkdir(parents=True)
            hum_v.write_text('__version__ = "0.1.20"\n', encoding="utf-8")

            s_anchor = sp / "sglang" / "srt" / "distributed" / "parallel_state.py"
            s_anchor.parent.mkdir(parents=True)
            s_anchor.write_text("# >>> frieza-comm init\n", encoding="utf-8")

            found = detect_inference_engines(search_roots=[root], check_docker=False)
            installs = found["installs"]
            self.assertEqual(len(installs), 2)
            by_eng = {i["engine"]: i for i in installs}
            self.assertFalse(by_eng["vllm"]["patched"])
            self.assertTrue(by_eng["vllm"]["humming"]["needs_upgrade"])
            self.assertTrue(by_eng["sglang"]["patched"])
            self.assertEqual(found["docker_containers"], [])

    def test_unsupported_driver_pending_reboot_bar1_24g_and_no_dup_bios(self):
        gpus_16g = [{"index": 0, "is_3090": True, "bar1_mib": 16384}]
        opts_16 = build_eligibility_matrix(
            gpus_16g,
            {"nvlink_pairs_count": 0, "p2p_ok_3090_pairs": 0, "p2p_total_3090_pairs": 0},
            driver={"version": "590.48.01", "rebar_modprobe_configured": True},
            p0={"active": False, "driver_supported": False},
            gpu_unlock={"loaded": True},
            cpu={"governor": "performance", "epp": "performance"},
            boot={
                "has_iommu_pt": False,
                "has_pcie_aspm_off": False,
                "has_pci_realloc": False,
                "pending_kflags": True,
                "uefi": True,
            },
        )
        by_id = {o["id"]: o for o in opts_16}
        self.assertEqual(by_id["p0_unlock"]["status"], "UNSUPPORTED_DRIVER")
        self.assertEqual(by_id["kernel_flags"]["status"], "PENDING_REBOOT")
        self.assertEqual(by_id["rebar"]["status"], "PENDING_REBOOT")
        self.assertNotEqual(by_id["rebar"]["status"], "ALREADY_ACTIVE")

        # Non-UEFI + 256 MiB BAR1 must NOT emit duplicate bios_checklist alongside rebar MANUAL_BIOS_OR_VBIOS.
        opts_dup = build_eligibility_matrix(
            [{"index": 0, "is_3090": True, "bar1_mib": 256}],
            {"nvlink_pairs_count": 0, "p2p_ok_3090_pairs": 0, "p2p_total_3090_pairs": 0},
            driver={"version": "595.112.07"},
            p0={"active": True},
            gpu_unlock={"loaded": True},
            cpu={"governor": "performance", "epp": "performance"},
            boot={"has_iommu_pt": True, "has_pcie_aspm_off": True, "has_pci_realloc": False, "uefi": False},
        )
        ids_dup = [o["id"] for o in opts_dup]
        self.assertIn("rebar", ids_dup)
        self.assertNotIn("bios_checklist", ids_dup)

    def test_single_gpu_skips_acs_scan(self):
        from unittest.mock import patch

        one_gpu = [{"index": 0, "is_3090": True, "pci_bus_id": "0000:01:00.0", "persistence_mode": "Enabled"}]
        with (
            patch("frieza.probe.is_root", return_value=True),
            patch("frieza.probe.subprocess.run", side_effect=AssertionError("lspci should not run on 1x GPU")),
        ):
            res = audit_host_env(one_gpu, env={}, mounts_text="", persistenced_args="", numa_balancing_text="0", memlock_kib="unlimited", memlock_configured=True)
        self.assertEqual(res["acs_enabled_ports"], [])


if __name__ == "__main__":
    unittest.main()
