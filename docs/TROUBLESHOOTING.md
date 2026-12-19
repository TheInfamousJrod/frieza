# Troubleshooting

## CUDA P0 profile inside Docker containers

If bare-metal Python runs show `P0` (`9,751 MHz` base) while Docker containers stay at `P2` (`9,501 MHz` base), bind-mount the single profile file read-only into the container:

```bash
-v /etc/nvidia/nvidia-application-profiles-rc:/etc/nvidia/nvidia-application-profiles-rc:ro
```

Reduce existing P2 memory offsets by `500 MHz` effective (`+2200` P2 -> `+1700` P0) before running sustained workloads.

## Omarchy / Arch `mkinitcpio` and `gpu_unlock`

Keep `gpu_unlock` strictly before `nvidia`, `nvidia_modeset`, `nvidia_uvm`, and `nvidia_drm` in `MODULES=(...)` inside `/etc/mkinitcpio.conf`. Confirm both `dkms status` and `mkinitcpio -P` exit `0` before rebooting so Wayland early KMS stays intact. With Limine and Btrfs snapshots, keep a pre-change snapshot selectable as a fallback.

## `SW_PWR_CAP` bouncing and high VRAM junction temperatures

If a card spends most of a soak hitting `SW_PWR_CAP` while running warm on GDDR6X junction, clamp its upper graphics clock (`--worker-cap 1830`). Clamping prevents voltage-curve spikes at the power ceiling without materially reducing decode speed.

## `[GPU requires reset]` in `nvidia-smi`

Frieza refuses overclock applies when any target card reports `[GPU requires reset]`. Reboot the host cleanly, inspect `journalctl -k -b | grep -i xid`, and step down memory offset before retrying.

## SGLang / vLLM communicator patch fails anchor check

If an upstream SGLang or vLLM update changed an anchor line, `frieza comm install` fails closed, restores the original file from `.frieza_comm_orig`, and removes copied modules. Verify you passed the package directory (`.../vllm` or `.../sglang`) rather than the repository root.
