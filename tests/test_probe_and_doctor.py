"""Unit tests for topology parsing and eligibility matrix generation."""
from __future__ import annotations

from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from frieza.probe import (
    build_eligibility_matrix,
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


if __name__ == "__main__":
    unittest.main()
