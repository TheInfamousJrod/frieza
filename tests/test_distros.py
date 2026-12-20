"""Unit tests for Linux distro detection and initramfs gpu_unlock ordering."""
from __future__ import annotations

from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from frieza.distros import (
    detect_distro,
    patch_mkinitcpio_modules,
    plan_gpu_unlock_initramfs,
    remove_mkinitcpio_module,
)


class TestDistros(unittest.TestCase):
    def test_detect_ubuntu(self):
        with tempfile.TemporaryDirectory() as td:
            r = Path(td)
            (r / "etc/initramfs-tools").mkdir(parents=True)
            (r / "etc/os-release").write_text('ID=ubuntu\nPRETTY_NAME="Ubuntu 26.04 LTS"\n', encoding="utf-8")
            info = detect_distro(r)
            self.assertEqual(info.family, "ubuntu-debian")
            self.assertEqual(info.initramfs, "initramfs-tools")
            self.assertEqual(info.pkg_manager, "apt")
            plan = plan_gpu_unlock_initramfs(info)
            self.assertEqual(plan.tool, "initramfs-tools")

    def test_detect_omarchy_and_mkinitcpio_ordering(self):
        with tempfile.TemporaryDirectory() as td:
            r = Path(td)
            (r / "etc/omarchy").mkdir(parents=True)
            (r / "etc/mkinitcpio.conf").write_text("MODULES=(btrfs nvidia nvidia_modeset nvidia_uvm nvidia_drm)\n", encoding="utf-8")
            (r / "etc/os-release").write_text('ID=arch\nPRETTY_NAME="Arch Linux"\n', encoding="utf-8")
            info = detect_distro(r)
            self.assertTrue(info.is_omarchy)
            self.assertEqual(info.family, "omarchy")
            self.assertEqual(info.initramfs, "mkinitcpio")
            mk_txt = (r / "etc/mkinitcpio.conf").read_text(encoding="utf-8")
            plan = plan_gpu_unlock_initramfs(info, mkinitcpio_text=mk_txt)
            self.assertIsNotNone(plan.new_content)
            self.assertIn("MODULES=(btrfs gpu_unlock nvidia nvidia_modeset nvidia_uvm nvidia_drm)", plan.new_content)
            # Idempotent re-patch
            re_patched = patch_mkinitcpio_modules(plan.new_content or "")
            self.assertEqual(re_patched, plan.new_content)
            # Clean revert
            reverted = remove_mkinitcpio_module(plan.new_content or "")
            self.assertEqual(reverted, mk_txt)

    def test_detect_fedora_dracut(self):
        with tempfile.TemporaryDirectory() as td:
            r = Path(td)
            (r / "etc/dracut.conf.d").mkdir(parents=True)
            (r / "etc/os-release").write_text('ID=fedora\nPRETTY_NAME="Fedora 43"\n', encoding="utf-8")
            info = detect_distro(r)
            self.assertEqual(info.family, "fedora")
            self.assertEqual(info.initramfs, "dracut")
            plan = plan_gpu_unlock_initramfs(info)
            self.assertIn('force_drivers+=" gpu_unlock "', plan.new_content or "")
            self.assertFalse(any("softdep nvidia pre: gpu_unlock" in cmd for cmd in plan.commands))
            self.assertTrue(any("sudo make install" in n for n in plan.notes))

    def test_detect_nixos_declarative_note(self):
        with tempfile.TemporaryDirectory() as td:
            r = Path(td)
            (r / "etc").mkdir(parents=True)
            (r / "etc/os-release").write_text('ID=nixos\nPRETTY_NAME="NixOS 26.05"\n', encoding="utf-8")
            info = detect_distro(r)
            self.assertEqual(info.family, "nixos")
            self.assertEqual(info.initramfs, "declarative")
            plan = plan_gpu_unlock_initramfs(info)
            self.assertTrue(any("Sticzu/nixos-gpu-unlock" in n for n in plan.notes))

    def test_mkinitcpio_multiline_with_comments(self):
        conf = (
            "MODULES=(\n"
            "  btrfs # root filesystem\n"
            "  nvidia # primary KMS\n"
            "  nvidia_modeset\n"
            ")\n"
        )
        patched = patch_mkinitcpio_modules(conf, "gpu_unlock")
        self.assertIn("MODULES=(btrfs gpu_unlock nvidia nvidia_modeset)", patched)
        self.assertNotIn("#", patched.split(")", 1)[0])
        reverted = remove_mkinitcpio_module(patched, "gpu_unlock")
        self.assertIn("MODULES=(btrfs nvidia nvidia_modeset)", reverted)

    def test_detect_initramfs_live_uses_shutil_which_and_comment_paren(self):
        from unittest.mock import patch
        from frieza.distros import detect_initramfs

        with patch("frieza.distros.shutil.which", side_effect=lambda name: "/usr/bin/mkinitcpio" if name == "mkinitcpio" else None) as mock_which:
            # Even when /etc/mkinitcpio.conf isn't queried on a synthetic host check, live root invokes shutil.which.
            with patch.object(Path, "exists", return_value=False):
                self.assertEqual(detect_initramfs("/"), "mkinitcpio")
                mock_which.assert_any_call("mkinitcpio")

        conf_paren = (
            "MODULES=(\n"
            "  btrfs # note (do not truncate here)\n"
            "  nvidia\n"
            ")\n"
        )
        patched = patch_mkinitcpio_modules(conf_paren, "gpu_unlock")
        self.assertIn("MODULES=(btrfs gpu_unlock nvidia)", patched)
        self.assertIn(")", patched)


if __name__ == "__main__":
    unittest.main()
