"""Unit tests for cross-distro bootloader detection and kernel parameter editing."""
from __future__ import annotations

from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from frieza.bootloaders import (
    apply_kernel_params,
    detect_bootloader,
    merge_cmdline_tokens,
    patch_grub_default,
    patch_systemd_boot_entry,
    plan_kernel_params,
    remove_cmdline_tokens,
)


class TestBootloaders(unittest.TestCase):
    def test_merge_and_remove_tokens_idempotent(self):
        base = "quiet splash iommu=on nvidia_drm.modeset=1"
        merged = merge_cmdline_tokens(base, ("iommu=pt", "pcie_aspm=off"))
        self.assertIn("iommu=pt", merged.split())
        self.assertNotIn("iommu=on", merged.split())
        self.assertEqual(merged, merge_cmdline_tokens(merged, ("iommu=pt", "pcie_aspm=off")))
        reverted = remove_cmdline_tokens(merged, ("iommu=pt", "pcie_aspm=off"))
        self.assertEqual(reverted, "quiet splash nvidia_drm.modeset=1")

    def test_grub2_detection_and_patch(self):
        with tempfile.TemporaryDirectory() as td:
            r = Path(td)
            (r / "etc/default/grub.d").mkdir(parents=True)
            (r / "usr/sbin").mkdir(parents=True)
            (r / "usr/sbin/update-grub").write_text("#!/bin/sh\n", encoding="utf-8")
            bl = detect_bootloader(r, distro_family="ubuntu-debian", distro_id="ubuntu")
            self.assertEqual(bl.kind, "grub2")
            self.assertEqual(bl.config_path, "/etc/default/grub.d/99-frieza.cfg")
            plan = plan_kernel_params(bl, "quiet splash", ("iommu=pt", "pcie_aspm=off"))
            self.assertIn("iommu=pt pcie_aspm=off", plan.preview_content)
            patched = patch_grub_default('GRUB_CMDLINE_LINUX_DEFAULT="quiet splash"\n', ("iommu=pt",))
            self.assertIn('GRUB_CMDLINE_LINUX_DEFAULT="quiet splash iommu=pt"', patched)

    def test_omarchy_limine_and_btrfs_snapshots(self):
        with tempfile.TemporaryDirectory() as td:
            r = Path(td)
            (r / "etc/kernel").mkdir(parents=True)
            (r / "etc/kernel/cmdline").write_text("root=UUID=abc rw quiet\n", encoding="utf-8")
            (r / "usr/bin").mkdir(parents=True)
            (r / "usr/bin/limine-mkinitcpio").write_text("", encoding="utf-8")
            (r / "etc/snapper/configs").mkdir(parents=True)
            bl = detect_bootloader(r, distro_family="omarchy", distro_id="omarchy")
            self.assertEqual(bl.kind, "limine")
            self.assertTrue(bl.has_btrfs_snapshots)
            self.assertEqual(bl.update_command, ("sudo", "limine-mkinitcpio"))
            plan = plan_kernel_params(bl, "root=UUID=abc rw quiet", ("iommu=pt", "pcie_aspm=off"), "root=UUID=abc rw quiet\n")
            self.assertIn("iommu=pt pcie_aspm=off", plan.preview_content)
            self.assertTrue(any("Snapper" in n for n in plan.notes))

    def test_systemd_boot_entry_patch(self):
        with tempfile.TemporaryDirectory() as td:
            r = Path(td)
            (r / "boot/loader").mkdir(parents=True)
            (r / "boot/loader/loader.conf").write_text("default arch.conf\n", encoding="utf-8")
            bl = detect_bootloader(r, distro_family="arch", distro_id="arch")
            self.assertEqual(bl.kind, "systemd-boot")
            entry = "title Arch\nlinux /vmlinuz-linux\noptions root=PARTUUID=123 rw\n"
            patched = patch_systemd_boot_entry(entry, ("iommu=pt", "pcie_aspm=off"))
            self.assertIn("options root=PARTUUID=123 rw iommu=pt pcie_aspm=off", patched)

    def test_fedora_grubby_and_pop_kernelstub(self):
        with tempfile.TemporaryDirectory() as td:
            r = Path(td)
            (r / "usr/sbin").mkdir(parents=True)
            (r / "usr/sbin/grubby").write_text("", encoding="utf-8")
            bl_fed = detect_bootloader(r, distro_family="fedora", distro_id="fedora")
            self.assertEqual(bl_fed.kind, "grubby")
            plan_fed = plan_kernel_params(bl_fed, "rhgb quiet", ("iommu=pt",))
            self.assertIn("grubby --update-kernel=ALL", plan_fed.preview_content)

        with tempfile.TemporaryDirectory() as td:
            r = Path(td)
            (r / "usr/bin").mkdir(parents=True)
            (r / "usr/bin/kernelstub").write_text("", encoding="utf-8")
            bl_pop = detect_bootloader(r, distro_family="ubuntu-debian", distro_id="pop")
            self.assertEqual(bl_pop.kind, "kernelstub")
            plan_pop = plan_kernel_params(bl_pop, "quiet", ("iommu=pt",))
            self.assertIn('kernelstub -a "iommu=pt"', plan_pop.preview_content)

    def test_nixos_declarative_never_mutates(self):
        with tempfile.TemporaryDirectory() as td:
            r = Path(td)
            (r / "etc/nixos").mkdir(parents=True)
            (r / "etc/nixos/configuration.nix").write_text("{}\n", encoding="utf-8")
            bl = detect_bootloader(r, distro_family="nixos", distro_id="nixos")
            self.assertTrue(bl.declarative)
            plan = plan_kernel_params(bl, "", ("iommu=pt", "pcie_aspm=off"))
            self.assertIn('boot.kernelParams = [ "iommu=pt" "pcie_aspm=off" ];', plan.preview_content)
            res = apply_kernel_params(plan, dry_run=False)
            self.assertEqual(res["status"], "preview")


    def test_grub2_comment_and_multiline_fail_closed(self):
        with_comment = 'GRUB_CMDLINE_LINUX_DEFAULT="quiet splash" # preserve me\n'
        patched = patch_grub_default(with_comment, ("iommu=pt",))
        self.assertIn('GRUB_CMDLINE_LINUX_DEFAULT="quiet splash iommu=pt" # preserve me', patched)
        multiline = 'GRUB_CMDLINE_LINUX_DEFAULT="quiet \\\n  splash"\n'
        with self.assertRaises(ValueError):
            patch_grub_default(multiline, ("iommu=pt",))

    def test_limine_idempotent_append_and_missing_tool(self):
        from frieza.bootloaders import patch_limine_default

        existing = 'KERNEL_CMDLINE[default]+=" quiet splash"\n'
        once = patch_limine_default(existing, ("iommu=pt", "pcie_aspm=off"))
        twice = patch_limine_default(once, ("iommu=pt", "pcie_aspm=off"))
        self.assertEqual(once, twice)
        self.assertEqual(once.count("iommu=pt"), 1)
        with tempfile.TemporaryDirectory() as td:
            r = Path(td)
            (r / "etc/default").mkdir(parents=True)
            (r / "etc/default/limine").write_text("", encoding="utf-8")
            bl = detect_bootloader(r, distro_family="arch", distro_id="arch")
            self.assertEqual(bl.kind, "limine")
            self.assertEqual(bl.update_command, ())

    def test_systemd_boot_directory_patches_conf_files(self):
        with tempfile.TemporaryDirectory() as td:
            r = Path(td)
            entries = r / "boot/loader/entries"
            entries.mkdir(parents=True)
            (r / "boot/loader/loader.conf").write_text("default arch.conf\n", encoding="utf-8")
            bl = detect_bootloader(r, distro_family="arch", distro_id="arch")
            self.assertEqual(bl.kind, "systemd-boot")
            self.assertEqual(bl.update_command, ())
            conf = entries / "arch.conf"
            conf.write_text("title Arch\noptions root=PARTUUID=1 rw\n", encoding="utf-8")
            # Validate patch helper directly (non-root dry-run safe on all OSes).
            plan = plan_kernel_params(bl, "root=PARTUUID=1 rw", ("iommu=pt",))
            res = apply_kernel_params(plan, dry_run=True)
            self.assertEqual(res["status"], "dry-run")

    def test_pci_subkeys_preserved_pop_single_flag_arch_grub_and_efi_loader(self):
        from dataclasses import replace
        from unittest.mock import patch
        from frieza.bootloaders import revert_kernel_params

        base = "quiet splash pci=noaer pci=nocrs pci=realloc=off"
        merged = merge_cmdline_tokens(base, ("iommu=pt", "pcie_aspm=off", "pci=realloc=on"))
        toks = merged.split()
        self.assertIn("pci=noaer", toks)
        self.assertIn("pci=nocrs", toks)
        self.assertIn("pci=realloc=on", toks)
        self.assertNotIn("pci=realloc=off", toks)
        reverted = remove_cmdline_tokens(merged, ("pci=realloc=on",))
        self.assertIn("pci=noaer", reverted.split())
        self.assertIn("pci=nocrs", reverted.split())
        self.assertNotIn("pci=realloc=on", reverted.split())

        with tempfile.TemporaryDirectory() as td:
            r = Path(td)
            (r / "usr/bin").mkdir(parents=True)
            (r / "usr/bin/kernelstub").write_text("", encoding="utf-8")
            bl_pop = detect_bootloader(r, distro_family="ubuntu-debian", distro_id="pop")
            plan_pop = plan_kernel_params(bl_pop, "quiet", ("iommu=pt", "pcie_aspm=off"))
            self.assertIn('kernelstub -a "iommu=pt pcie_aspm=off"', plan_pop.preview_content)
            rev_pop = revert_kernel_params(bl_pop, ("iommu=pt", "pcie_aspm=off"))
            self.assertIn('kernelstub -d "iommu=pt pcie_aspm=off"', rev_pop["preview"])
            self.assertEqual(plan_pop.target_params, ("iommu=pt", "pcie_aspm=off"))

        with tempfile.TemporaryDirectory() as td:
            r = Path(td)
            (r / "etc/default/grub.d").mkdir(parents=True)
            (r / "etc/default/grub").write_text('GRUB_CMDLINE_LINUX_DEFAULT="quiet"\n', encoding="utf-8")
            (r / "usr/bin").mkdir(parents=True)
            (r / "usr/bin/grub-mkconfig").write_text("", encoding="utf-8")
            bl_arch = detect_bootloader(r, distro_family="arch", distro_id="arch")
            self.assertEqual(bl_arch.kind, "grub2")
            self.assertEqual(bl_arch.config_path, "/etc/default/grub")

        with tempfile.TemporaryDirectory() as td:
            r = Path(td)
            (r / "efi/loader").mkdir(parents=True)
            (r / "efi/loader/loader.conf").write_text("default entry.conf\n", encoding="utf-8")
            bl_efi = detect_bootloader(r, distro_family="arch", distro_id="arch")
            self.assertEqual(bl_efi.kind, "systemd-boot")
            self.assertEqual(bl_efi.config_path, "/efi/loader/entries")

            entries = r / "efi/loader/entries"
            entries.mkdir(parents=True)
            conf = entries / "entry.conf"
            conf.write_text("title Arch\noptions root=PARTUUID=1 rw\n", encoding="utf-8")
            plan_sd = replace(
                plan_kernel_params(bl_efi, "iommu=pt pcie_aspm=off", ("iommu=pt", "pcie_aspm=off")),
                target_file=str(entries),
            )
            with patch("frieza.bootloaders.is_root", return_value=True):
                res_sd = apply_kernel_params(plan_sd, dry_run=False, backup_dir=r / "backups")
            self.assertEqual(res_sd["status"], "applied")
            self.assertIn("iommu=pt pcie_aspm=off", conf.read_text(encoding="utf-8"))

    def test_detect_bootloader_ignores_permission_error_on_root_only_esp(self):
        from unittest.mock import patch

        with tempfile.TemporaryDirectory() as td:
            r = Path(td)
            (r / "etc/default/grub.d").mkdir(parents=True)
            (r / "usr/sbin").mkdir(parents=True)
            (r / "usr/sbin/update-grub").write_text("#!/bin/sh\n", encoding="utf-8")

            orig_exists = Path.exists

            def fake_exists(self_path: Path) -> bool:
                if "boot/efi/loader/loader.conf" in self_path.as_posix():
                    raise PermissionError(13, "Permission denied", str(self_path))
                return orig_exists(self_path)

            with patch.object(Path, "exists", fake_exists):
                bl = detect_bootloader(r, distro_family="ubuntu-debian", distro_id="ubuntu")
            self.assertEqual(bl.kind, "grub2")
            self.assertEqual(bl.config_path, "/etc/default/grub.d/99-frieza.cfg")


if __name__ == "__main__":
    unittest.main()
