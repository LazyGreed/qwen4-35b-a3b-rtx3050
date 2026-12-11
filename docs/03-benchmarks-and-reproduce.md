# Benchmarks, Negative Results & Reproduction

> *Every number below is backed by [`receipts/zako_dual_model_bench_20261211.json`](receipts/zako_dual_model_bench_20261211.json), measured live on the same `engines/zako/zako` binary under strict `< 5 GiB` VRAM, `< 10 GiB` combined host RAM, and `<= 8` pinned CPU core caps.*

<p align="center">
  <img src="assets/hero-throughput.svg" alt="zako dual-model decode throughput comparison" width="100%" />
</p>

---

## 1. End-to-End OpenAI Server Receipts (`131K` Context, `hybrid` Mode)

**Test Harness:** Streaming `/v1/chat/completions` (`temperature=0.0`, `MAX_SEQ=131072`, `KV_MODE=int4`, `MODE=hybrid`, `8/8` pinned cores `CPUs=[0,2,4,6,8,9,10,11]`) with a `200 ms` background telemetry thread polling `nvidia-smi` (`memory.used`) and `ps` (`zako` + `serve_zako.py` combined RSS).

| Configuration | `VERBATIM_EDIT` (decode / e2e / TTFT) | `TOOL_CALLING` (decode / e2e / TTFT) | `RUST_1K` (decode / e2e / TTFT) | Peak VRAM | Peak Combined RSS (`eng + py`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Cyber-Q4_K_M** (`./scripts/launch_zako_cyber.sh`) | `12.64` / `11.57 tok/s` · `2.46s` | `8.99` / `8.37 tok/s` · `2.19s` | `7.68` / `7.28 tok/s` · `2.92s` | `5,013 MiB` (`4.90 GiB`) | `9,764 MiB` (`9,627 + 136`) |
| **LAMQ `sweetspot`** (`./scripts/launch_zako_lamq.sh`) | `34.24` / `26.56 tok/s` · `2.41s` | `27.65` / `24.95 tok/s` · `1.04s` | `22.95` / `22.13 tok/s` · `0.66s` | `4,963 MiB` (`4.85 GiB`) | `9,742 MiB` (`9,600 + 142`) |
| **LAMQ `turbo`** (`ROUTER_MODE=turbo`) | **`41.06`** / `29.61 tok/s` · `2.36s` | **`28.18`** / `25.40 tok/s` · `1.03s` | **`24.36`** / `23.49 tok/s` · `0.62s` | `4,963 MiB` (`4.85 GiB`) | `9,740 MiB` (`9,598 + 141`) |

### Standalone Greedy Parity (`--mode both`, `32K` Context)
- **Cyber-Q4_K_M:** `64/64 exact match (0-DIFF PASS)`
- **LAMQ `sweetspot`:** `128/128 exact match (0-DIFF PASS)` (`prefill 43.6 tok/s`)
- **LAMQ `turbo`:** `128/128 exact match (0-DIFF PASS)` (`prefill 66.0 tok/s`)
- **Hardware Contract Unit Tests (`tests/test_contracts.cpp`):** `ALL PASS`

---

## 2. Layer-Level Roofline Profile (`B = 1`, LAMQ `sweetspot`)

Measured with `BW_PROFILE_LAYERS=1` (`128` decode steps, `BW_GPU_COLD_PCT=100`, `100%` accounted):

| Stage | Time / Step | Share | Notes |
| :--- | :---: | :---: | :--- |
| `gpu_moe` (40 layers × 8 experts) | `26.95 ms` | `55.1%` | 1,426 Tier-1 VRAM + Tier-2 DDR5 UVA + Tier-3 Mapped NVMe |
| `attn` (GDN + QSA-Top2048 INT8-TC) | `15.87 ms` | `32.4%` | Dense `s8tc` packed weights + INT4 KV |
| `lm` (`248,320` vocab LM head) | `3.62 ms` | `7.4%` | GPU resident |
| `router` + `ple` + `comb` + `embed` | `2.50 ms` | `5.1%` | On-demand `O_DIRECT` PLE + `pread` embed caches |
| `cold_d2h` + `cold_avx` + `cold_h2d` | **`0.00 ms`** | **`0.0%`** | Eliminated by GPU-mapped NVMe Clock cache |
| **Total (`B = 1` autoregressive)** | **`48.95 ms`** | **`100%`** | **`20.4–24.5 tok/s`** before DFlash2 speculation |

---

## 3. Negative Results Ledger (What Lost—and Why We Reverted It)

In the spirit of honest systems engineering, every dead end we measured is documented here so nobody wastes a weekend repeating it:

| Experiment | Hypothesis | Measured Outcome | Verdict |
| :--- | :--- | :--- | :--- |
| **CPU AVX2 Gather for LAMQ NVMe Experts** | Offloading `29.8` NVMe experts/step to 8 AVX2 cores would overlap with GPU. | `cold_avx = 103.45 ms` (`901 µs/expert`) vs `11.47 ms` for 290 GPU experts. `_mm256_i32gather_ps` saturates L1 load ports on random 12-bit LUT lookups. | **Replaced** with `cudaHostAllocMapped` GPU-mapped NVMe (`3.5×` faster). |
| **Halving LAMQ Grid (`64 rows/block`, `16` blocks/exp)** | Fewer blocks = half the `s_lut[4096]` shared-memory reloads (`-240 MB` L2/step). | `DFLASH2` dropped **`31.3 → 27.9 tok/s` (`-11%`)**. Fewer concurrent CTAs starved PCIe 4.0 memory-level parallelism on UVA experts. | **Reverted** to `32 rows/block` while keeping `s_x` shared-memory caching. |
| **Router L2-Norm VRAM Priority for LAMQ** | Sorting `ram_mask` experts by `‖router[l,e]‖₂` would isolate the hottest `turbo` experts. | `lamq_meta.bin` inspection showed `turbo` cold mean norm (`1.167`) > hot mean (`1.010`)—routers redirect via cosine alignment, not norm. | **Skipped**; preserved calibrated `ram_mask` priority + reclaimed `304 MiB` stage slab (`+105` VRAM experts). |
| **63-Token Copy-Verify (`M > 8`, Era III P19)** | Longer speculative copy windows would amortize weight reads. | `M > 8` thrashed the 21 VRAM slots/layer budget on 6 GB VRAM. | **Capped** verify width at `T ∈ {2, 4, 6, 8}` via `ConfidenceVerifyPolicy`. |

---

## 4. Exact Reproduction Guide

### Prerequisites
- NVIDIA Ampere GPU (`sm_86`, CUDA Toolkit `/opt/cuda/bin/nvcc`), Linux x86_64 with `AVX2`/`AVX-VNNI`, `g++` (C++17), Python 3.11+ with `tokenizers` (and `safetensors` + `numpy` only if re-packing LAMQ).

### Step 1: Build `zako` & Run Contract Tests
```bash
make -C engines/zako -j4
g++ -O2 -std=c++17 tests/test_contracts.cpp -o /tmp/test_contracts && /tmp/test_contracts && rm -f /tmp/test_contracts
```

### Step 2: Pack LookAtMyQuant Experts (One-Time)
```bash
python3 engines/zako/tools/pack_lamq_experts.py \
  --src /path/to/LookAtMyQuant-5.3-13.5GB \
  --out-experts /path/to/LookAtMyQuant-5.3-13.5GB/lamq_experts.bin \
  --out-meta /path/to/LookAtMyQuant-5.3-13.5GB/lamq_meta.bin
```

### Step 3: Launch Either Model
```bash
# LookAtMyQuant-5.3-13.5GB (sweetspot default, or ROUTER_MODE=turbo|balanced|stock)
./scripts/launch_zako_lamq.sh
ROUTER_MODE=turbo ./scripts/launch_zako_lamq.sh

# Cyber-Q4_K_M
./scripts/launch_zako_cyber.sh
```

### Step 4: Regenerate SVG Figures from Receipts
```bash
python3 scripts/gen_charts.py
```
