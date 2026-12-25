# Frieza

Linux RTX 3090 (SM86) LLM Optimization Suite.

Frieza scans your Linux system, maps every RTX 3090 hardware and software optimization you are eligible for, separates zero-sudo actions from root/reboot changes, enforces hardware safety guardrails, runs stress and 30-minute thermal soak certification, and exports privacy-sanitized before/after shareable results cards.

- Pure Python 3.10+ standard library + `ctypes` (optional PyTorch/CUDA via `pip install -e .[gpu]` for stress, tuning, benchmarks, and communicators)
- Apache-2.0 license
- Companion live monitor (separate project, not bundled): [RigTop](https://github.com/TheInfamousJrod/rigtop)

---

## Quick Start

### Ubuntu / Debian (`apt` with automatic updates)

Add the signed APT repository once and install `frieza`:

```bash
curl -fsSL https://theinfamousjrod.github.io/frieza/frieza.gpg | sudo tee /usr/share/keyrings/frieza.gpg >/dev/null
echo "deb [signed-by=/usr/share/keyrings/frieza.gpg] https://theinfamousjrod.github.io/frieza stable main" | sudo tee /etc/apt/sources.list.d/frieza.list >/dev/null
sudo apt update && sudo apt install frieza
```

- **GPG key fingerprint:** `A8373E56576D0EE301DD41522BC7166DCB168D15`
- Future releases update cleanly without touching kernels via `sudo apt update && sudo apt install --only-upgrade frieza`.
- **Uninstall:** `sudo apt remove frieza && sudo rm -f /etc/apt/sources.list.d/frieza.list /usr/share/keyrings/frieza.gpg`

### Universal Python (`uvx` / `pipx` / `pip`)

*(Directly from Git today, or inside an existing `vLLM`/`SGLang` venv for `bench`/`tune`/`comm`)*

```bash
# Zero-install run from Git:
uvx --from git+https://github.com/TheInfamousJrod/frieza frieza doctor

# Or install into an isolated environment:
pipx install git+https://github.com/TheInfamousJrod/frieza

# Or install into an existing GPU venv (or system-wide for systemd units):
pip install --no-deps git+https://github.com/TheInfamousJrod/frieza
# System-wide for boot-time systemd profile units:
sudo pip install --no-deps --break-system-packages git+https://github.com/TheInfamousJrod/frieza
```

### Nix / NixOS

```bash
nix run github:TheInfamousJrod/frieza
```

### Arch Linux / Omarchy (`PKGBUILD` included)

A ready-to-build `PKGBUILD` lives at [packaging/aur/PKGBUILD](packaging/aur/PKGBUILD) (`depends=('python>=3.10')`).

### From Source (Any Linux Distro)

```bash
git clone https://github.com/TheInfamousJrod/frieza.git
cd frieza
chmod +x frieza
./frieza doctor
```

Run `frieza` (or `./frieza`) with no arguments on a terminal to open the interactive menu and Guided Optimizer Wizard (or `frieza wizard` to jump straight into the wizard). Zero-sudo optimizations run directly in-process after a dry-run preview; root optimizations show a dry-run preview plus the exact copy-paste `sudo` command with `[r] Run with sudo now`, `[c] Keep command only`, or `[s] Skip` (respecting `--sudo-mode prompt|none`). Legacy `--sudo-mode scoped` is still accepted and maps to `prompt`.

### Common Commands

Read-only commands (no root required):

```bash
frieza --version              # Print version and exit
frieza --check-update         # Opt-in check against GitHub Releases (never phones home automatically)
frieza doctor                 # Full hardware, BAR1, NVLink/P2P, VRAM temp, and eligibility scan
frieza guard                  # Read-only next-boot kernel, P2P module, and DKMS safety audit
frieza plan                   # Ordered action plan grouped by privilege tier
frieza profile status         # Live power, clocks, offsets, and rootless NvAPI VRAM temps
frieza env --engine sglang    # Recommended env vars (strips expandable_segments on TP >= 2)
frieza docker-args --tp 4     # Recommended docker run flags for P0 + P2P containers
frieza vbios-guide            # Read-only PCI Subsystem ID, VBIOS, and BAR1 checklist
frieza sudo-policy            # Privilege model (prompt / none)
```

Applying, tuning, benchmarking, and soaking:

```bash
frieza apply p0-unlock --dry-run                 # Preview zero-sudo user CUDA P0 lock
frieza apply p0-unlock --yes                     # Write ~/.nv/nvidia-application-profiles-rc
sudo frieza profile balanced --gpus 0,1          # Apply P0-safe V/F undervolt (+1000 MHz unbinned default) + power cap
frieza bench --gpus 0,1                          # Compute, D2D, PCIe DMA, and P2P benchmark
frieza tune-nccl --gpus 0,1,2,3 --dry-run        # Preview non-root Ring-vs-Tree NCCL graph auto-tuner
sudo frieza tune --gpus 0,1 --dry-run            # Preview per-card V/F + memory binning sweep
sudo frieza soak --gpus 0,1 --standalone         # 30-min thermal + Xid soak certification
```

### Upgrading

- **Ubuntu / Debian (`apt`):** `sudo apt update && sudo apt install --only-upgrade frieza` (never use bare `apt upgrade`, which upgrades unrelated system packages and kernels)
- **Source clone:** `git pull` inside the cloned directory
- **Python (`pipx` / `pip`):** `pipx upgrade frieza` or `pip install --no-deps --upgrade git+https://github.com/TheInfamousJrod/frieza`
- **Re-check patched engines:** After upgrading `vLLM` or `SGLang`, re-run `frieza comm install --engine <vllm|sglang> --target-dir <path>` so the communicator patch matches the updated package and refreshes its `.frieza_comm_orig` backup.

### Quick Glossary

- **`P0` / `P2`:** NVIDIA CUDA memory power states. Stock RTX 3090 drivers drop CUDA workloads to `P2` (`9,501 MHz` base); Frieza's `0x166c5e=0` profile lifts them to `P0` (`9,751 MHz` base, `+250 MHz` real / `+500 MHz` effective), so existing P2 memory offsets must drop by `500 MHz`.
- **`BAR1` vs `24 GiB VRAM`:** `24 GiB` is the card's GDDR6X memory; `BAR1` is the PCIe aperture mapped for CPU and peer-to-peer GPU access. Stock RTX 3090 VBIOS often exposes only `256 MiB` BAR1; Resizable BAR expands it to `32 GiB`, which BAR1-P2P workloads require to avoid hangs.
- **`Xid`:** Kernel-logged NVIDIA GPU error events (`NVRM: Xid`). Frieza checks boot Xid counts before and after benchmarks and soaks and fails closed on any new Xid.
- **`EPP`:** Energy Performance Preference (CPU frequency scaling hint alongside `governor`). `performance` reduces host dispatch jitter during small-batch decode.
- **`ACS`:** PCIe Access Control Services. Disabling ACS on PCIe bridges lets peer-to-peer GPU traffic bypass the CPU root complex where supported.
- **`MOK`:** Machine Owner Key. Required to enroll custom-built kernel modules (`gpu-unlock`, patched `open-gpu-kernel-modules`) when UEFI Secure Boot is enabled.

See [docs/TROUBLESHOOTING.md](docs/TROUBLESHOOTING.md) for Docker P0 bind mounts, `mkinitcpio` ordering, `humming-kernels` overlays, and recovery steps.

---

## What Frieza Covers

| Optimization | Tier | Impact |
| --- | --- | --- |
| CUDA P0 memory lock (`0x166c5e=0`) | No sudo (`~/.nv`) or sudo (`/etc/nvidia`) | Lifts CUDA memory base clock from P2 (`9,501 MHz`) to P0 (`9,751 MHz`) |
| Multi-GPU communicator (`vLLM` & `SGLang`) | No sudo (reversible) | Biggest gains on NVLink4 pairs (`TP2_NVLINK`, `TP4_HIERAR` BAR1-P2P, `TP6/TP8_PAIR_HIER`); also accelerates bridgeless PCIe-only rigs (`PCIE_COMM`) |
| NCCL Tree AllReduce graph tuner (`tune-nccl`) | No sudo (reversible) | Benchmarks default/Ring vs Tree large-message AllReduce (`4-33 MB`), rewrites only Ring `speedintra`/`speedinter` (keeping Ring legal for `int8` AllGather/Broadcast), and fails closed if Tree does not win |
| CPU performance governor + EPP | Runtime sudo | Reduces host dispatch jitter during small-batch decode |
| Persistence mode & `/dev/shm` hugepages | Runtime sudo | Prevents clock/fan resets between runs (`persistence-mode`) and cuts IPC TLB misses (`shm-hugepages`) |
| SM86 V/F undervolt + power cap + clamp | Runtime sudo | Lowers power and VRAM junction heat (`--from-binning`, `--pl`, `--fan-guard` on `soak`) |
| PCIe / IOMMU kernel flags | Reboot required | Applies `iommu=pt`, `pcie_aspm.policy=performance`, and `pci=realloc=on` (4+ GPUs); optional `pcie-acs` and `pcie-relaxed-ordering` |
| Tensor Core unlock (`Zagitta/gpu-unlock`) | Reboot required | External upstream DKMS build (`gpu_unlock.targets=all`) verified per BDF via kernel log |
| Resizable BAR1 (`NVreg_EnableResizableBar=1`) | Reboot required | Enables up to `32 GiB` BAR1 per RTX 3090 (after BIOS/VBIOS support) |
| BAR1 PCIe P2P + NVLink4 coexistence | Reboot required | External upstream `open-gpu-kernel-modules` build guide (DKMS template + MOK note; warns if BAR1 `< 24 GiB`) |
| BIOS / OEM ReBAR VBIOS checklist | Manual only | Frieza never executes `nvflash` or modifies GPU firmware automatically |

---

## Multi-GPU Communicator: NVLink4 and Bridgeless PCIe

Frieza includes reversible, fail-closed communicator hooks for both **vLLM** and **SGLang**:

- **NVLink4 rigs get the biggest speedup:** `TP2_NVLINK` (single pair), `TP4_HIERAR` v4 (two NVLink4 pairs with direct BAR1-P2P cross-pair push), and `TP6/TP8_PAIR_HIER` (3 or 4 NVLink4 pairs with BAR1-P2P) cut small- and medium-message AllReduce latency versus `NCCL_P2P_LEVEL=SYS`. In `v0.1.5`, when full BAR1-P2P is active on `TP4`, Frieza skips all 6 `/dev/shm` host-pinned mappings and legacy CE buffers (`0 B` `/dev/shm`), uses size-adaptive `hier2_bar1` small-message block counts (`1/2/4/8` blocks for `<= 16 / 48 / 96 / 256-512 KiB`, overridable via `VLLM_TP4_BLOCKS_B1_SM` / `SGLANG_TP4_BLOCKS_B1_SM`), lowers the default `bar1_max_bytes` crossover to `12 MiB` (`VLLM_TP4_BAR1_MAX_MB` / `SGLANG_TP4_BAR1_MAX_MB`), and enables hierarchical BAR1-P2P AllGather (`ag4_hier_bar1_kernel`, `1.20x-1.41x` faster than NCCL across `995 KB - 7.96 MB/rk`, disable via `VLLM_TP4_AG_BAR1=0`).
- **Bridgeless PCIe-only rigs benefit too:** `PCIE_COMM` requires zero NVLink bridges and zero PCIe P2P. It uses 2 MiB-aligned pinned `/dev/shm` (`MADV_HUGEPAGE`) plus pipelined Copy-Engine DMA with zero-copy `out=` AllGather to accelerate small-message decode over stock NCCL on PCIe-only multi-GPU boxes.

### Highlights in `v0.2.0`

- **NCCL Tree AllReduce tuner (`frieza tune-nccl`):** Non-root benchmark and XML graph generator for `TP=2/4/6/8` large-message collectives (`4-33 MB`). Rewrites only Ring `speedintra`/`speedinter` so Ring stays legal for `int8` AllGather/Broadcast, validates BF16/FP16 parity and live `ncclAllGather(ncclInt8)` / `ncclBroadcast`, fails closed if Tree does not beat default NCCL by `--min-gain-pct` (default `5%`), and wires `NCCL_GRAPH_FILE` automatically into `frieza env` and `frieza docker-args`.
- **Next-boot kernel/P2P/DKMS guard (`frieza guard`):** Read-only check (also surfaced in `frieza doctor`) that resolves GRUB's next-boot kernel and verifies patched BAR1-P2P `nvidia.ko` and `gpu-unlock` DKMS modules exist before you reboot, failing closed with exact rebuild steps on regression.
- **UUID-keyed persistence & strict RTX 3090 protection:** Boot profile units, `binning.json`, `soak_pass.json`, and `nccl_graph.xml.meta.json` now store and validate NVML `GPU-...` UUIDs so card reorder or GPU removal cannot misapply offsets, and strict PCI ID `10de:2204` matching prevents RTX 3090 Ti (`10de:2203`) cards from receiving 3090-only offsets.
- **Safer APT upgrades & reasoning-aware soak telemetry:** Replaces `apt upgrade` prompts/docs with `sudo apt update && sudo apt install --only-upgrade frieza` so package updates never pull an unpatched kernel, and fixes `frieza soak` to parse vLLM `DeltaMessage.reasoning` tokens for accurate streaming TTFT/ITL.

### Highlights in `v0.1.5`

- **Size-adaptive `hier2_bar1` blocks:** `1` block (`<= 16 KiB`, `-20.4%` @ `4 KB`), `2` blocks (`<= 48 KiB`, `-9.2%` @ `32 KB`), `4` blocks (`<= 96 KiB`, `-6.6%` @ `64 KB`), and `8` blocks (`<= 512 KiB`), each in its own isolated IPC slice and sequence buffer.
- **Hierarchical BAR1-P2P AllGather (`ag4_hier_bar1_kernel`):** Single-PCIe-hop `TP4` AllGather for `bf16`/`fp16`/`fp32` 16-byte-aligned tensors from `256 KiB` up to `12 MiB/rk` (`1.20x-1.41x` vs NCCL on `995 KB - 7.96 MB/rk`, bit-exact, CUDA-Graph safe; `VLLM_TP4_AG_BAR1_MIN_BYTES` tunes the lower floor, `VLLM_TP4_AG_BAR1=0` disables).
- **`12 MiB` default `bar1_max_bytes` crossover:** Routes `16 MiB+` AllReduce chunks to warm NCCL (`VLLM_TP4_BAR1_MAX_MB` / `SGLANG_TP4_BAR1_MAX_MB` overrides up to `20 MiB`).
- **Hardened verification & stress checks:** `verify_comm.py --jitter` adds `-DFRIEZA_TEST_JITTER` warp skew, barrier-free CUDA-Graph replay stress across adaptive `b1_sm`, `ag4_hier_bar1`, and `H=5120` interleaved CE+graph paths; `stress.py` enforces full-buffer and golden checksum verification.
- **Safe unbinned CLI profile default:** `frieza profile` OC presets (`eco`/`balanced`/`max`/`sprint`) now default to `+1000 MHz` P0 (`+1500 MHz` P2) when neither `--mem` nor `--from-binning` is specified. Pass `--mem <offset>` or `--from-binning` (after `frieza tune`) to step higher.

Prerequisites & environment notes:
- Run `./frieza env --engine <vllm|sglang> --tp <N>` to print exact recommended exports. Always set `CUDA_DEVICE_ORDER=PCI_BUS_ID` and place NVLink-paired GPUs adjacent in `CUDA_VISIBLE_DEVICES` (for example `0,1,2,3` for `TP4` or `0,1,2,3,4,5` for `TP6`).
- Avoid `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` on SGLang `TP >= 2` (or PyTorch-allocator custom IPC), and do not set `CUDA_DEVICE_MAX_CONNECTIONS=1` when using Copy-Engine DMA overlap. On vLLM long-context runs with Frieza's raw `cudaMalloc` communicators, `expandable_segments:True` is safe and helps prevent KV-cache fragmentation.
- First run compiles the CUDA extension inline; ensure `nvcc` and `ninja` are available on `PATH`.
- Inside Docker containers, run `./frieza docker-args --tp <N>` for the matching `--ipc=host`, `--ulimit memlock=-1:-1`, `NCCL_P2P_LEVEL=SYS`, and read-only P0 profile bind-mount flags.
- For large prefill chunks (`16-33 MB`) routed to NCCL, run `./frieza tune-nccl` (non-root, supports `TP=2/4/6/8`, `--dry-run`, `--gpus`, `--out`, `--sizes`, `--min-gain-pct`, `--json`, `--revert`). It verifies BF16/FP16 parity, live-tests `ncclAllGather(ncclInt8)` and `ncclBroadcast`, and writes `~/.config/frieza/nccl_graph.xml` only when Tree strictly beats default NCCL by `--min-gain-pct` (default `5%`). Once enabled, `frieza env` and `frieza docker-args` export `NCCL_GRAPH_FILE` (and `:ro` bind-mount) automatically while keeping `NCCL_ALGO` unset.

```bash
# Install (reversible, saves .frieza_comm_orig backup and verifies py_compile)
./frieza comm install --engine vllm   --target-dir /path/to/vllm
./frieza comm install --engine sglang --target-dir /path/to/sglang

# Enable at runtime
# NVLink4 pairs (with BAR1-P2P cross-pair push when supported):
VLLM_TP4_HIERAR=1   # or VLLM_TP2_NVLINK=1 / VLLM_TP6_HIERAR=1 / VLLM_TP8_HIERAR=1
SGLANG_TP4_HIERAR=1 # or SGLANG_TP2_NVLINK=1 / SGLANG_TP6_HIERAR=1 / SGLANG_TP8_HIERAR=1

# Bridgeless PCIe-only (no NVLink bridges or P2P required):
VLLM_PCIE_COMM=1
SGLANG_PCIE_COMM=1

# Revert cleanly anytime
./frieza comm revert --engine sglang --target-dir /path/to/sglang
```

### Verified Collective Microbenchmarks (`verify_comm.py`)

Measured on multi-GPU RTX 3090 hardware (`0` new Xids, `5/5` CUDA-Graph replays PASS, FP32 subnormal `1e-40` preservation PASS, `TORCH_CHECK` bounds guards enabled, no `--use_fast_math`, bit-exact across ranks):

| Topology / Mode | Size & Op | NCCL | Frieza | Speedup |
| --- | --- | --- | --- | --- |
| 2x RTX 3090 NVLink4 (`TP2_NVLINK`) | 36 KB AllReduce | `35.1 us` | `11.2 us` | **`3.13x`** |
| 2x RTX 3090 NVLink4 (`TP2_NVLINK`) | 144 KB AllReduce | `34.6 us` | `10.6 us` | **`3.28x`** |
| 2x RTX 3090 NVLink4 (`TP2_NVLINK`) | 200 KB AllGather | `39.1 us` | `12.9 us` | **`3.03x`** |
| 2x RTX 3090 NVLink4 (`TP2_NVLINK`) | 3.22 MB AllGather | `119.0 us` | `84.7 us` | **`1.41x`** |
| 2x RTX 3090 Bridgeless (`PCIE_COMM`) | 36 KB AllReduce | `35.1 us` | `19.0 us` | **`1.85x`** |
| 2x RTX 3090 Bridgeless (`PCIE_COMM`) | 72 KB AllReduce | `34.1 us` | `30.8 us` | **`1.11x`** |
| 4x RTX 3090 BAR1-P2P (`TP4_HIERAR` v4) | 36 KB AllReduce | `32.3 us` | `13.2 us` | **`2.45x`** |
| 4x RTX 3090 BAR1-P2P (`TP4_HIERAR` v4) | 72 KB AllReduce | `31.5 us` | `15.6 us` | **`2.02x`** |
| 4x RTX 3090 BAR1-P2P (`TP4_HIERAR` v4) | 144 KB AllReduce | `35.8 us` | `20.6 us` | **`1.74x`** |
| 4x RTX 3090 BAR1-P2P (`TP4_HIERAR` v4) | 256 KB AllReduce | `36.1 us` | `26.9 us` | **`1.34x`** |
| 4x RTX 3090 BAR1-P2P (`TP4_HIERAR` v4) | 512 KB AllReduce | `63.3 us` | `44.2 us` | **`1.43x`** |
| 4x RTX 3090 BAR1-P2P (`TP4_HIERAR` v4) | 1.0 MB AllReduce | `119.4 us` | `80.1 us` | **`1.49x`** |
| 4x RTX 3090 BAR1-P2P (`TP4_HIERAR` v4) | 2.0 MB AllReduce | `173.1 us` | `135.6 us` | **`1.28x`** |
| 4x RTX 3090 BAR1-P2P (`TP4_HIERAR` v4) | 4.0 MB AllReduce | `286.5 us` | `250.7 us` | **`1.14x`** |
| 4x RTX 3090 BAR1-P2P (`TP4_HIERAR` v4) | 8.0 MB AllReduce | `501.0 us` | `464.0 us` | **`1.08x`** |
| 4x RTX 3090 BAR1-P2P (`TP4_HIERAR` v4) | 18.8 MB AllReduce | `1,056.3 us` | `984.3 us` | **`1.07x`** |
| 4x RTX 3090 Bridgeless (`PCIE_COMM`) | 36 KB AllReduce | `36.9 us` | `24.2 us` | **`1.53x`** |
| 4x RTX 3090 Bridgeless (`PCIE_COMM`) | 72 KB AllReduce | `39.8 us` | `38.0 us` | **`1.05x`** |
| 6x RTX 3090 BAR1-P2P (`TP6_PAIR_HIER`) | 36 KB AllReduce | `32.1 us` | `16.9 us` | **`1.90x`** |
| 6x RTX 3090 BAR1-P2P (`TP6_PAIR_HIER`) | 144 KB AllReduce | `44.8 us` | `27.7 us` | **`1.61x`** |
| 6x RTX 3090 BAR1-P2P (`TP6_PAIR_HIER`) | 256 KB AllReduce | `66.0 us` | `37.9 us` | **`1.74x`** |
| 6x RTX 3090 BAR1-P2P (`TP6_PAIR_HIER`) | 512 KB AllReduce | `105.4 us` | `91.8 us` | **`1.15x`** |
| 6x RTX 3090 BAR1-P2P (`TP6_PAIR_HIER`) | 1.0 MB AllReduce | `223.8 us` | `121.8 us` | **`1.84x`** |

Note on `TP4` AllGather and `> 12 MiB` AllReduce: in `v0.1.5`, `TP4_HIERAR` enables `ag4_hier_bar1_kernel` up to `12 MiB/rk` on BAR1-P2P hosts (`1.20x-1.41x` faster than NCCL across `995 KB - 7.96 MB/rk`; disable with `VLLM_TP4_AG_BAR1=0`) and routes AllReduce chunks `> 12 MiB` to warm NCCL (override with `VLLM_TP4_BAR1_MAX_MB`).

### Verified Live SGLang End-to-End A/B Benchmarks

Measured with `Muse-Glimmer-1.5-30B` (`64K` ctx, BF16 KV, median of 3 odd iterations, `temperature=0`, `0` new Xids):

| Setup | Arm | Decode (`tok/s`) | Prefill (`tok/s`) | Peak Core / VRAM |
| --- | --- | --- | --- | --- |
| **4x RTX 3090 BF16** (`tp=4`, `11.5K` pt) | Stock NCCL (`CustomAR` off on `>2`) | `49.98` | `5,008.3` | `52 / 66 C` |
| **4x RTX 3090 BF16** (`tp=4`, `11.5K` pt) | **Frieza `TP4_HIERAR` v4 (BAR1-P2P)** | **`50.15`** (`+0.34%`) | **`5,013.3`** (`+0.10%`) | `67 / 82 C` (incl. 62.7s soak) |
| **2x RTX 3090 NVFP4** (`tp=2`, `16.4K` pt) | Stock NCCL | `58.65` | `2,426.0` | `47 / 60 C` |
| **2x RTX 3090 NVFP4** (`tp=2`, `16.4K` pt) | Stock CustomAR (NVLink) | **`62.51`** (`+6.6%` vs NCCL) | `2,420.1` | `50 / 66 C` |
| **2x RTX 3090 NVFP4** (`tp=2`, `16.4K` pt) | **Frieza `TP2_NVLINK`** | `61.64` (`+5.1%` vs NCCL) | `2,393.8` | `50 / 66 C` |
| **2x RTX 3090 NVFP4** (`tp=2`, `16.4K` pt) | **Frieza `PCIE_COMM`** (bridgeless) | `60.00` (`+2.3%` vs NCCL) | **`2,438.3`** | `50 / 66 C` |

On the `4x` BF16 `TP4_HIERAR` v4 live streaming SSE soak (`62.7s`, `6` requests, `1,594`-token prompt + `512`-token decode): `TTFT` median `304.6 ms`, `ITL` median `19.85 ms` / p99 `21.13 ms`, decode drift `-0.15%`, `0` NVLink errors, `0` new Xids, and `hw_power_brake_slowdown=False`. Note that `TP4_HIERAR` v4 in BAR1-only mode uses `0 B /dev/shm` and `~0.63 GiB/card` (`~122 MiB` IPC buffers plus NVIDIA's `~0.51 GiB` peer-access mapping reserve).

### Verified 6-GPU Hardware Benchmark (`frieza bench`)

Live read-only run across 6x RTX 3090 (`balanced` P0 `+1700`, `0` new Xids, `0` NVLink errors):
- Mid-kernel memory clock: `P0 @ 10,601 MHz` across all 6 cards (`941.9-942.9 GB/s` 1 GiB D2D bandwidth)
- 10s sparse-MoE + streaming memory stress: `938.1-939.1 GB/s`, IQR spread `0.39%-0.54%`, `6/6` retry-plateau self-check PASS
- Per-GPU PCIe Gen4 x16 DMA: `H2D 26.02-26.23 GB/s`, `D2H 26.08-26.19 GB/s`, concurrent full-duplex **`BiDir 44.67-45.28 GB/s`**
- `6x6` (`30/30` directed pairs OK) `128 MiB` P2P bandwidth: NVLink4 pairs **`52.50-52.65 GB/s`**, cross-RC/PHB BAR1-P2P **`26.09-26.25 GB/s`**

Practical guidance:
- **NVLink4 rigs** get the largest collective and decode wins (`TP2_NVLINK`, `TP4_HIERAR` v4, and `TP6/TP8_PAIR_HIER`). On `4x` SGLang dense 30B (`Muse-Glimmer-1.5-30B`), `> 12 MiB` prefill chunks route to NCCL so end-to-end throughput is parity (`+0.34%` decode / `+0.10%` prefill) while freeing `/dev/shm`; the larger `+2-7%` end-to-end decode wins appear on vLLM small-message MoE and speculative-decode workloads.
- **2x NVLink SGLang:** leave `SGLANG_TP2_NVLINK` unset by default because stock CustomAR (`62.51` tok/s) beats `TP2_NVLINK` (`61.64` tok/s) on dense 30B.
- **Bridgeless PCIe-only rigs** without full P2P cannot use `CustomAllReduce`. `PCIE_COMM` speeds up small-message decode over stock NCCL with zero bridges and zero P2P. When full BAR1-P2P is active without NVLink pairs, prefer native CustomAR/NCCL P2P over `PCIE_COMM`.

---

## Shareable Before / After Results Card

![Frieza Before/After Results Card](assets/before-after-example.png)

Capture a privacy-sanitized snapshot before tuning (zero hostnames, IPs, usernames, or local paths), then generate a 4-file shareable bundle: `1200x675` dark-theme `.svg`, `.png` (when a rasterizer is available), copyable `.txt`, and `_diff.json` (snapshots include `frieza_version`, `repo_url`, and `generator` metadata):

```bash
./frieza bench --json > before_bench.json
./frieza snapshot --label before --bench-json before_bench.json
# ... apply optimizations and re-benchmark ...
./frieza bench --json > after_bench.json
./frieza snapshot --label after --bench-json after_bench.json --soak-json soak_summary.json
./frieza share --before ~/.config/frieza/snapshots/before.json \
               --after  ~/.config/frieza/snapshots/after.json \
               --out    ./rtx3090-results
```

If you already unlocked your rig before capturing a baseline, omit `--before` to compare against clean stock RTX 3090 reference defaults (clearly labeled `(reference)` on the card and in the `.txt` summary). PNG conversion uses `rsvg-convert`, `inkscape`, `cairosvg`, or headless Chromium when available, and always writes `.svg`, `.txt`, and `_diff.json`.

---

## Persistence & Undo

- **Runtime-only (reset on reboot):** GPU power limits, graphics clock caps, GPC/memory offsets, live `pcie-acs` disables (original register values are backed up to `/var/lib/frieza/acs_orig.json` for `--revert`), non-persistent CPU governor changes, non-persistent persistence mode, and non-persistent `/dev/shm` remounts.
- **Persistent on disk:** User/system CUDA P0 profiles (`~/.nv/nvidia-application-profiles-rc` or `/etc/nvidia/nvidia-application-profiles-rc`), `--persist` systemd units/drop-ins (`cpu-governor`, `persistence-mode`, `shm-hugepages`, `profile systemd`; `shm-hugepages --persist` creates `frieza-shm-hugepages.service` with no `/etc/fstab` edit required), `/etc/security/limits.d/99-frieza-memlock.conf`, bootloader flags (`kernel-flags`, `pcie-relaxed-ordering`, `rebar`), and engine communicator patches (`.frieza_comm_orig` backups).
- **Undo commands:** Run `frieza apply <target> --revert --yes` (add `sudo` for system targets), `frieza comm revert --engine <vllm|sglang> --target-dir <path>`, `sudo frieza profile remove-systemd`, or `sudo frieza profile stock --gpus <ids> --factory-pl` to reset power limits back to NVML factory defaults. Use `--keep-pl` when tuning offsets without changing existing power caps.

---

## Built-In Safety Guardrails

- **CUDA 13.0+ NVML API compatibility:** Uses direct `NVMLClient` calls (`nvmlDeviceGetClockOffsets` / `nvmlDeviceSetClockOffsets`, power limit constraints, replay/NVLink CRC counters, and fan curves) with legacy API fallback.
- **P0 vs P2 `-500 MHz` memory guard:** Validates global application-profile rules (`pattern`), gates P0 detection on driver `>= 595.45.4`, defaults unbinned CLI OC presets to `+1000 MHz` P0 (`+1500 MHz` P2), and enforces `+1700 MHz` ceiling under P0 (`+2200 MHz` under legacy P2).
- **BAR1 `< 24 GiB` P2P warning:** Flags `WARNING_SMALL_BAR1_HANG_RISK` if P2P reports active while any RTX 3090 has BAR1 `< 24 GiB`.
- **260 W power-limit floor & `--pl` validation:** Blocks lower caps by default and checks hardware power constraints before applying.
- **Cap-before-offset ordering:** Locks maximum graphics clock (`-lgc`) before raising GPC V/F offset (`--cap`/`--main-cap`, `--worker-cap`, and `--from-binning` per-GPU specs).
- **Rootless VRAM junction monitoring & optional `--fan-guard`:** Reads GeForce GDDR6X junction and hotspot sensors via read-only user-mode `libnvidia-api.so.1`; `frieza soak --fan-guard` applies a progressive NVML fan curve and restores defaults on exit (skipping 0-fan GPUs).
- **30-minute soak gate & streaming SSE telemetry:** Requires a passing `>= 1800s`, `0`-Xid soak receipt before installing persistent systemd OC units; tracks TTFT, median/p99 ITL, tok/s drift, `hw_power_brake_slowdown`, and NVML replay/CRC deltas.
- **Sparse-MoE stress & retry-plateau detector:** `frieza tune` sweeps against a baseline memory step and rejects higher offsets that regress bandwidth, inflate IQR spread, or bump PCIe replay counters.
- **Communicator safety invariants:** Drops `--use_fast_math`, checks `TORCH_CHECK(nbytes <= cap)` bounds on every kernel dispatcher, preserves FP32 subnormals, verifies `5/5` CUDA-Graph replays, and keeps zero-copy `out=` AllGather.

---

## Platform Support

| Distro / Bootloader | Initramfs | Status |
| --- | --- | --- |
| Ubuntu 24.04 / 26.04 (GRUB2) | `initramfs-tools` | Live-tested on multi-GPU RTX 3090 hardware |
| Arch / Omarchy (Limine & `systemd-boot`) | `mkinitcpio` (`gpu_unlock` before `nvidia`) | Supported & unit-tested |
| Fedora / RHEL (`grubby`) | `dracut` | Supported (`kernel-flags` print-only snippet; unit-tested) |
| Pop!_OS (`kernelstub`) | `initramfs-tools` | Supported (`kernel-flags` print-only snippet; unit-tested) |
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
