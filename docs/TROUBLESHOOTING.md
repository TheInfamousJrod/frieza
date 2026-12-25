# Troubleshooting

## CUDA P0 profile inside Docker containers

If bare-metal Python runs show `P0` (`9,751 MHz` base) while Docker containers stay at `P2` (`9,501 MHz` base), first create the host file so Docker does not auto-create an empty directory:

```bash
sudo ./frieza apply p0-unlock --system --yes
```

Then bind-mount the single profile file read-only into the container:

```bash
-v /etc/nvidia/nvidia-application-profiles-rc:/etc/nvidia/nvidia-application-profiles-rc:ro
```

Reduce existing P2 memory offsets by `500 MHz` effective (`+2200` P2 -> `+1700` P0) before running sustained workloads.

## Omarchy / Arch `mkinitcpio` and `gpu_unlock`

Keep `gpu_unlock` strictly before `nvidia`, `nvidia_modeset`, `nvidia_uvm`, and `nvidia_drm` in `MODULES=(...)` inside `/etc/mkinitcpio.conf`. Confirm both `dkms status` and `mkinitcpio -P` exit `0` before rebooting so Wayland early KMS stays intact. With Limine and Btrfs snapshots, keep a pre-change snapshot selectable as a fallback.

## `SW_PWR_CAP` bouncing and high VRAM junction temperatures

If a card spends most of a soak hitting `SW_PWR_CAP` while running warm on GDDR6X junction, clamp its upper graphics clock (`--cap 1950` for primary GPUs or `--worker-cap 1830` for a lower-power secondary group). Clamping prevents voltage-curve spikes at the power ceiling without materially reducing decode speed.

## `[GPU requires reset]` in `nvidia-smi`

Frieza refuses overclock applies when any target card reports `[GPU requires reset]`. Reboot the host cleanly, inspect `journalctl -k -b | grep -i xid`, and step down memory offset before retrying.

## SGLang / vLLM communicator patch fails anchor check

If an upstream SGLang or vLLM update changed an anchor line, `frieza comm install` fails closed, restores the original file from `.frieza_comm_orig`, and removes copied modules. Verify you passed the package directory (`.../vllm` or `.../sglang`) rather than the repository root.

## Multi-GPU communicator requirements (`nvcc`, `ninja`, `/dev/shm`, pair ordering)

- Set `CUDA_DEVICE_ORDER=PCI_BUS_ID` and keep NVLink-paired cards adjacent in `CUDA_VISIBLE_DEVICES` (ranks `(0,1)` and `(2,3)` must be the NVLink4 pairs for `TP4_HIERAR`; `(0,1), (2,3), (4,5)` for `TP6_PAIR_HIER`).
- Ensure `nvcc` and `ninja` are installed so `torch.utils.cpp_extension.load_inline` can build the extension on first launch.
- Avoid `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` on SGLang `TP >= 2` (or PyTorch-allocator custom IPC), and omit `CUDA_DEVICE_MAX_CONNECTIONS=1` when Copy-Engine DMA overlap is active. On vLLM long-context runs with Frieza's raw `cudaMalloc` communicators, `expandable_segments:True` is safe and helps prevent KV-cache fragmentation. Use `./frieza env --engine <vllm|sglang> --tp <N>` and `./frieza docker-args --tp <N>` to emit clean flags.

## Upgrading `humming-kernels` in existing vLLM Docker images

`humming-kernels` applies specifically to **vLLM W4A16 quantized models** (for example Marlin/Humming FP4/INT4 linear kernels) and does not affect BF16, FP8, or SGLang workloads. If `frieza doctor` or `frieza comm install --engine vllm` detects `humming-kernels` below `0.1.21.post1`, upgrading eliminates per-launch C++ lookup and attribute overhead (`+1-4%` SM86 decode step rate and `-35%` prefill TTFT in multi-GPU vLLM A/B tests).

Install `humming-kernels` from PyPI or build from the upstream `vLLM` / `humming-kernels` release matching your container's CUDA and Python ABI (`pip download humming-kernels==0.1.21.post1` or unpack the matching wheel into a host directory), then overlay it without rebuilding the Docker image:

```bash
chmod 755 /path/to/humming-0.1.21.post1/humming/_native/x86_64/nvrtc_compile
# Add to docker run (replace python3.x with your container's Python version):
-v /path/to/humming-0.1.21.post1/humming:/usr/local/lib/python3.x/dist-packages/humming:ro
```

Check your container's exact site-packages directory (for example `python3.12` or `python3.14`), and allow an extra 1-2 minutes on first boot for kernel cache compilation.

## Sudo policy (`prompt` vs `none`)

Frieza intentionally does not generate persistent `NOPASSWD` `/etc/sudoers.d/` snippets. Use `--sudo-mode prompt` (default: preview then confirm each `sudo` command) or `--sudo-mode none` (read-only print mode). Legacy `--sudo-mode scoped` is mapped to `prompt`.

## FlashInfer JIT compilation timeouts on first launch

Redirecting `FLASHINFER_WORKSPACE_BASE` to an empty directory forces a full cold JIT rebuild (`ptxas`), which can exceed startup watchdogs on `vLLM` or `SGLang`. Keep a persistent `FLASHINFER_WORKSPACE_BASE` cache directory across runs, and pre-build stubborn objects directly with `ninja` inside the generated workspace if a launch times out.

## Persistence mode, `/dev/shm` hugepages, and BAR1 `< 24 GiB` P2P warning

- Some distributions launch `nvidia-persistenced` with `--no-persistence-mode`, which can drop persistence mode on idle cards. Preview or apply a drop-in override with `./frieza apply persistence-mode --persist` (add `--yes` to write).
- If `frieza doctor` flags `/dev/shm` as `huge=never` or low `RLIMIT_MEMLOCK`, preview `./frieza apply shm-hugepages --persist` (`huge=within_size` + `memlock unlimited`; `--persist` installs `frieza-shm-hugepages.service` so the remount survives reboots without editing `/etc/fstab`).
- If `frieza doctor` or `frieza plan` shows `WARNING_SMALL_BAR1_HANG_RISK`, one or more RTX 3090 cards have P2P active with BAR1 `< 24 GiB`. Enable Above 4G Decoding, Re-Size BAR, and an exact Subsystem-ID-matching OEM ReBAR VBIOS before running sustained P2P workloads.

## Checking for Frieza updates

Frieza never contacts the network automatically. To check GitHub Releases manually, run:

```bash
frieza --check-update
```

Or press `u` from the interactive main menu. On Ubuntu/Debian systems installed from the signed APT repository, update Frieza automatically with:

```bash
sudo apt update && sudo apt install --only-upgrade frieza
```
