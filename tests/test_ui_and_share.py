"""Unit tests for terminal UI rendering and shareable SVG before/after results cards."""
from __future__ import annotations

from pathlib import Path
import sys
import unittest
import xml.etree.ElementTree as ET

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from frieza.share import (
    REPO_URL,
    capture_snapshot,
    compute_diff,
    format_share_text,
    render_svg_card,
    stock_reference_baseline,
)
from frieza.ui import UI, visible_len


class TestUIAndShare(unittest.TestCase):
    def test_ui_unicode_and_ascii_cards_and_alignment(self):
        ui_u = UI(color=True, ascii_only=False, width=84)
        c = ui_u.banner_unlocked("Tensor Core Unlock", ["BF16: 71 -> 142 TFLOPS"])
        for line in c.splitlines():
            self.assertEqual(visible_len(line), 84)
        bar = ui_u.progress_bar(5, 8, bar_width=20)
        self.assertIn("5/8", bar)
        self.assertIn("62%", bar)

        ui_a = UI(color=False, ascii_only=True, width=78)
        ca = ui_a.card("TEST", [ui_a.status_pill("ALREADY_ACTIVE")], accent="green")
        self.assertIn("[ OK ACTIVE ]", ca)
        for line in ca.splitlines():
            self.assertEqual(visible_len(line), 78)

    def test_snapshot_sanitization_and_svg_card(self):
        fake_probe = {
            "hostname": "secret-host",
            "user": "private-user",
            "gpus": [
                {"index": 0, "is_3090": True, "bar1_mib": 32768, "core_c": 64, "junc_c": 84.0, "power_limit_w": 310, "pstate": "P0", "mem_mhz": 10601},
                {"index": 1, "is_3090": True, "bar1_mib": 32768, "core_c": 61, "junc_c": 80.0, "power_limit_w": 310, "pstate": "P0", "mem_mhz": 10601},
            ],
            "topology": {"nvlink_pairs_count": 1, "p2p_ok_3090_pairs": 2, "p2p_total_3090_pairs": 2},
            "driver": {"version": "595.112.07"},
            "distro": {"family": "ubuntu-debian"},
            "xid_count": 0,
            "optimizations": [
                {"id": "tensor_unlock", "status": "ALREADY_ACTIVE"},
                {"id": "p0_unlock", "status": "ALREADY_ACTIVE"},
                {"id": "rebar", "status": "ALREADY_ACTIVE"},
                {"id": "p2p_driver", "status": "ALREADY_ACTIVE"},
            ],
        }
        bench = {"gpus": {"0": {"bf16_tflops": 142.1, "d2d_gb_s": 941.3}, "1": {"bf16_tflops": 141.9, "d2d_gb_s": 940.7}}, "new_xids": 0}
        after = capture_snapshot(fake_probe, bench_data=bench, label="After", tok_s=507.5, tok_s_label="2x Qwen4")
        self.assertEqual(after["xid_count"], 0)
        # Prior boot Xids must not taint a clean 0-new-Xid soak receipt.
        noisy_probe = dict(fake_probe, xid_count=4)
        after_soak = capture_snapshot(noisy_probe, soak_data={"new_xids": 0, "aborted": False, "duration_s": 1800})
        self.assertEqual(after_soak["xid_count"], 0)
        serialized = str(after)
        self.assertNotIn("secret-host", serialized)
        self.assertNotIn("private-user", serialized)

        before = stock_reference_baseline(after)
        diff = compute_diff(before, after)
        svg = render_svg_card(diff, title="RTX 3090 Test Card")
        root = ET.fromstring(svg)
        self.assertEqual(root.attrib["width"], "1200")
        self.assertEqual(root.attrib["height"], "675")
        self.assertIn("github.com/TheInfamousJrod/frieza", svg)
        self.assertIn("2.00x", svg)
        self.assertIn("507.5 tok/s", svg)

        txt = format_share_text(diff)
        self.assertIn(REPO_URL, txt)
        self.assertNotIn("\u2014", txt)
        self.assertNotIn("\u2013", txt)


if __name__ == "__main__":
    unittest.main()
