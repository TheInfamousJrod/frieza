# Frieza

Linux RTX 3090 (SM86) LLM Optimization Suite.

Frieza scans your Linux system, maps every RTX 3090 hardware and software optimization you are eligible for, separates zero-sudo actions from root/reboot changes, enforces hardware safety guardrails, runs stress and 30-minute thermal soak certification, and exports privacy-sanitized before/after shareable results cards.

- Pure Python 3.10+ standard library + `ctypes` (optional PyTorch/CUDA for stress, tuning, benchmarks, and communicators)
- Apache-2.0 license
- Companion live monitor (separate project, not bundled): [RigTop](https://github.com/TheInfamousJrod/rigtop)

---

## Quick Start

```bash
git clone https://github.com/TheInfamousJrod/frieza.git
cd frieza
chmod +x frieza
./frieza doctor
```

Run `./frieza` with no arguments on a terminal to open the interactive menu.

Useful read-only commands (no root required):

```bash
./frieza doctor         # Full hardware, BAR1, NVLink/P2P, VRAM temp, and eligibility scan
./frieza plan           # Ordered action plan grouped by privilege tier
./frieza profile status # Live power, clocks, offsets, and rootless NvAPI VRAM temps
./frieza vbios-guide    # Read-only PCI Subsystem ID, VBIOS, and BAR1 checklist
./frieza sudo-policy    # Privilege model (none / prompt / scoped)
```

---

## What Frieza Covers

| Optimization | Tier | Impact |
| --- | --- | --- |
| CUDA P0 memory lock (`0x166c5e=0`) | No sudo (`~/.nv`) or sudo (`/etc/nvidia`) | Lifts CUDA memory base clock from P2 (`9,501 MHz`) to P0 (`9,751 MHz`) |
| Multi-GPU communicator (`vLLM` & `SGLang`) | No sudo (reversible) | Biggest gains on NVLink4 pairs (`TP2_NVLINK`, `TP4_HIERAR`); also accelerates bridgeless PCIe-only rigs (`PCIE_COMM`) |
| CPU performance governor + EPP | Runtime sudo | Reduces host dispatch jitter during small-batch decode |
| SM86 V/F undervolt + power cap + clamp | Runtime sudo | Lowers power and VRAM junction heat while keeping decode speed steady |
| PCIe / IOMMU kernel flags | Reboot required | Applies `iommu=pt`, `pcie_aspm=off`, and `pci=realloc=on` (4+ GPUs) |
| Tensor Core unlock (`Zagitta/gpu-unlock`) | Reboot required | External upstream DKMS build guiding BF16/FP16-acc32 throughput from `~71` to `~142 TFLOPS` |
| Resizable BAR1 (`NVreg_EnableResizableBar=1`) | Reboot required | Enables up to `32 GiB` BAR1 per RTX 3090 (after BIOS/VBIOS support) |
| BAR1 PCIe P2P + NVLink4 coexistence | Reboot required | External upstream `open-gpu-kernel-modules` build guide (stock modules kept for rollback) |
| BIOS / OEM ReBAR VBIOS checklist | Manual only | Frieza never executes `nvflash` or modifies GPU firmware automatically |

---

## Multi-GPU Communicator: NVLink4 and Bridgeless PCIe

Frieza includes reversible, fail-closed communicator hooks for both **vLLM** and **SGLang**:

- **NVLink4 rigs get the biggest speedup:** `TP2_NVLINK` (single pair) and `TP4_HIERAR` (two NVLink4 pairs bridged over PCIe) cut small-message decode AllReduce latency and accelerate large AllGather/prefill transfers versus NCCL.
- **Bridgeless PCIe-only rigs benefit too:** `PCIE_COMM` requires zero NVLink bridges and zero PCIe P2P. It uses pinned `/dev/shm` plus pipelined Copy-Engine DMA to accelerate small-message decode over stock NCCL on PCIe-only multi-GPU boxes.

Prerequisites & environment notes:
- Set `CUDA_DEVICE_ORDER=PCI_BUS_ID` and place NVLink-paired GPUs adjacent in `CUDA_VISIBLE_DEVICES` (for example `0,5,7,8` so `(0,5)` and `(7,8)` map to ranks `(0,1)` and `(2,3)`).
- First run compiles the CUDA extension inline; ensure `nvcc` and `ninja` are available on `PATH`.
- Inside Docker containers, pass `--shm-size=1g` (or larger) so pinned `/dev/shm` buffers allocate cleanly.

```bash
# Install (reversible, saves .frieza_comm_orig backup and verifies py_compile)
./frieza comm install --engine vllm   --target-dir /path/to/vllm
./frieza comm install --engine sglang --target-dir /path/to/sglang

# Enable at runtime
# NVLink4 pairs:
VLLM_TP4_HIERAR=1   # or VLLM_TP2_NVLINK=1
SGLANG_TP4_HIERAR=1 # or SGLANG_TP2_NVLINK=1

# Bridgeless PCIe-only (no NVLink bridges or P2P required):
VLLM_PCIE_COMM=1
SGLANG_PCIE_COMM=1

# Revert cleanly anytime
./frieza comm revert --engine sglang --target-dir /path/to/sglang
```

### Verified Collective Microbenchmarks (`verify_comm.py`)

Measured on multi-GPU RTX 3090 hardware (`0` new Xids, `5/5` CUDA-Graph replays PASS, bit-exact across ranks):

| Topology / Mode | Size & Op | NCCL | Frieza | Speedup |
| --- | --- | --- | --- | --- |
| 2x RTX 3090 NVLink4 (`TP2_NVLINK`) | 36 KB AllReduce | `35.1 us` | `11.2 us` | **`3.13x`** |
| 2x RTX 3090 NVLink4 (`TP2_NVLINK`) | 144 KB AllReduce | `34.6 us` | `10.6 us` | **`3.28x`** |
| 2x RTX 3090 NVLink4 (`TP2_NVLINK`) | 200 KB AllGather | `39.1 us` | `12.9 us` | **`3.03x`** |
| 2x RTX 3090 NVLink4 (`TP2_NVLINK`) | 3.22 MB AllGather | `119.0 us` | `84.7 us` | **`1.41x`** |
| 2x RTX 3090 Bridgeless (`PCIE_COMM`) | 36 KB AllReduce | `35.1 us` | `19.0 us` | **`1.85x`** |
| 2x RTX 3090 Bridgeless (`PCIE_COMM`) | 72 KB AllReduce | `34.1 us` | `30.8 us` | **`1.11x`** |
| 4x RTX 3090 2x NVLink4 (`TP4_HIERAR`) | 36 KB AllReduce | `47.2 us` | `16.5 us` | **`2.86x`** |
| 4x RTX 3090 2x NVLink4 (`TP4_HIERAR`) | 72 KB AllReduce | `46.0 us` | `20.2 us` | **`2.28x`** |
| 4x RTX 3090 2x NVLink4 (`TP4_HIERAR`) | 144 KB AllReduce | `33.7 us` | `31.6 us` | **`1.07x`** |
| 4x RTX 3090 Bridgeless (`PCIE_COMM`) | 36 KB AllReduce | `36.9 us` | `24.2 us` | **`1.53x`** |
| 4x RTX 3090 Bridgeless (`PCIE_COMM`) | 72 KB AllReduce | `39.8 us` | `38.0 us` | **`1.05x`** |

### Verified Live SGLang End-to-End A/B Benchmarks

Measured with `Muse-Glimmer-1.5-30B` (`64K` ctx, BF16 KV, `16,418`-token prefill, `512`-token decode, median of 3 odd iterations, `temperature=0`, `0` new Xids):

| Setup | Arm | Decode (`tok/s`) | 16K Prefill (`tok/s`) | Peak Core / VRAM |
| --- | --- | --- | --- | --- |
| **4x RTX 3090 BF16** (`tp=4`) | Stock NCCL | `50.78` | `4,650.7` | `52 / 58 C` |
| **4x RTX 3090 BF16** (`tp=4`) | Stock CustomAR (BAR1-P2P) | `50.57` | `4,943.3` | `59 / 66 C` |
| **4x RTX 3090 BF16** (`tp=4`) | **Frieza `TP4_HIERAR`** | **`51.54`** (`+1.5%` vs NCCL, `+1.9%` vs CustomAR) | `4,410.9` | `62 / 70 C` |
| **4x RTX 3090 BF16** (`tp=4`) | **Frieza `PCIE_COMM`** | **`51.58`** (`+1.6%` vs NCCL, `+2.0%` vs CustomAR) | `3,216.1` | `64 / 72 C` |
| **2x RTX 3090 NVFP4** (`tp=2`) | Stock NCCL | `58.65` | `2,426.0` | `47 / 60 C` |
| **2x RTX 3090 NVFP4** (`tp=2`) | Stock CustomAR (NVLink) | **`62.51`** (`+6.6%` vs NCCL) | `2,420.1` | `50 / 66 C` |
| **2x RTX 3090 NVFP4** (`tp=2`) | **Frieza `TP2_NVLINK`** | `61.64` (`+5.1%` vs NCCL) | `2,393.8` | `50 / 66 C` |
| **2x RTX 3090 NVFP4** (`tp=2`) | **Frieza `PCIE_COMM`** (bridgeless) | `60.00` (`+2.3%` vs NCCL) | **`2,438.3`** | `50 / 66 C` |

Practical guidance:
- **NVLink4 rigs** get the largest collective and decode wins (`TP2_NVLINK` / `TP4_HIERAR`). On `2x` NVLink4 in SGLang, native `CustomAllReduce` already uses direct NVLink P2P; on `4x` (2x NVLink4 pairs across PCIe), `TP4_HIERAR` beats both NCCL and `CustomAllReduce` on decode.
- **Bridgeless PCIe-only rigs** on stock consumer drivers cannot use `CustomAllReduce`. `PCIE_COMM` speeds up small-message decode over stock NCCL with zero bridges and zero P2P. If you already run the patched BAR1-P2P driver on `4x`, prefer `TP4_HIERAR` over `PCIE_COMM` to preserve high `16K` prefill throughput.

---

## Shareable Before / After Results Card

![Frieza Before/After Results Card](assets/before-after-example.png)

Capture a privacy-sanitized snapshot before tuning (zero hostnames, IPs, usernames, or local paths), then generate a `1200x675` dark-theme SVG/PNG comparison card plus copyable summary text:

```bash
./frieza snapshot --label before --bench-json before_bench.json
# ... apply optimizations and re-benchmark ...
./frieza snapshot --label after --bench-json after_bench.json --soak-json soak_summary.json
./frieza share --before ~/.config/frieza/snapshots/before.json \
               --after  ~/.config/frieza/snapshots/after.json \
               --out    ./rtx3090-results
```

If you already unlocked your rig before capturing a baseline, omit `--before` to compare against clean stock RTX 3090 reference defaults (clearly labeled on the card). PNG conversion uses `rsvg-convert`, `inkscape`, `cairosvg`, or headless Chromium when available, and always writes the self-contained `.svg`.

---

## Built-In Safety Guardrails

- **CUDA 13.0+ NVML API compatibility:** Uses `nvmlDeviceGetClockOffsets` / `nvmlDeviceSetClockOffsets` with automatic fallback to legacy `GpcClkVfOffset` / `MemClkVfOffset` APIs.
- **P0 vs P2 `-500 MHz` memory guard:** Automatically detects `0x166c5e=0` and enforces `+1700 MHz` default ceiling under P0 (`+2200 MHz` under legacy P2).
- **260 W power-limit floor:** Blocks lower caps by default to avoid severe RTX 3090 decode drops.
- **Cap-before-offset ordering:** Locks maximum graphics clock (`-lgc`) before raising GPC V/F offset (`--cap`/`--main-cap` and `--worker-cap`; blocks unlocked `cap=0` with positive GPC offset unless `--force-unlocked-vf` is passed).
- **Rootless VRAM junction monitoring:** Reads GeForce GDDR6X junction and hotspot sensors via read-only user-mode `libnvidia-api.so.1` (optional root BAR0 fallback).
- **30-minute soak gate:** Requires a passing `>= 1800s`, `0`-Xid soak receipt before installing persistent systemd OC units.
- **Sparse-MoE stress workload:** Combines sequential GDDR6X copies with 256-expert-style random gathers to catch ECC retries and GSP faults.

---

## Platform Support

| Distro / Bootloader | Initramfs | Status |
| --- | --- | --- |
| Ubuntu 24.04 / 26.04 (GRUB2) | `initramfs-tools` | Live-tested on multi-GPU RTX 3090 hardware |
| Arch / Omarchy (Limine & `systemd-boot`) | `mkinitcpio` (`gpu_unlock` before `nvidia`) | Supported & unit-tested |
| Fedora / RHEL (`grubby`) | `dracut` | Supported & unit-tested |
| Pop!_OS (`kernelstub`) | `initramfs-tools` | Supported & unit-tested |
| NixOS / immutable OSTree | Declarative print-only snippets | Supported & unit-tested |

---

## Third-Party Credits & Licensing

Frieza's own source code is licensed under **Apache-2.0**. Third-party GPL/dual-licensed kernel modules are **not** vendored in this repository; Frieza guides external builds directly from upstream:

- [`Zagitta/gpu-unlock`](https://github.com/Zagitta/gpu-unlock) for Ampere Tensor Core unlock
- NVIDIA `open-gpu-kernel-modules` plus `aikitoria` and `QuixiAI` BAR1-P2P / NVLink4 patches
- [RigTop](https://github.com/TheInfamousJrod/rigtop) for rootless NvAPI thermal channel pattern and companion live monitoring

---

## Star the Repo

If Frieza helps you get more speed or lower temps out of your RTX 3090 rig, consider starring the repository on GitHub.

---

*Disclaimer: Frieza is an independent open-source hardware tuning utility and is not affiliated with, endorsed by, or sponsored by NVIDIA, Toei Animation, Shueisha, or Bandai Namco. Overclocking, undervolting, and kernel module modifications are performed at your own risk.*
