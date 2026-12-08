<div align="center">

# Qwen4-35B-A3B on a 6 GB Laptop GPU

**Fitting a 55B-parameter hybrid GDN + QSA + MoE + Engram model onto a single 6 GB PCIe Gen4 x8 laptop at 70.37 mean / 71.43 peak tok/s (`rust_2k`), 85.18 tok/s code-edit peak, zero spill cliff across 32,768 continuous tokens, and 192K deep-spill needle recall.**

[![128K Decode](./docs/assets/badges/decode-128k.svg)](#benchmarks)
[![256K Tiered](./docs/assets/badges/decode-256k.svg)](#benchmarks)
[![VRAM](./docs/assets/badges/vram.svg)](#architecture)
[![Quick Start](./docs/assets/badges/quick-start.svg)](#quick-start)
[![Quality](./docs/assets/badges/quality.svg)](#quality)

[Thesis & Mechanisms](#1-the-physics-of-6-gb-inference) · [Benchmarks](#benchmarks) · [Architecture](#architecture) · [Negative Results](#4-what-didnt-work--and-why) · [Quick Start](#quick-start) · [Profiles](#profiles) · [Quality](#quality) · [Docs](docs/README.md)

</div>

> **Abstract / TL;DR (`HEAD=19b4570`):** Running `Qwen4-35B-A3B` (`35B` sparse MoE trunk with `3B` active parameters across `256` experts × `40` layers, `30` Gated DeltaNet + `10` QSA attention layers, plus a `20.5B` lazy NVMe Engram table) on an **RTX 3050 Laptop 6 GB** (`5,826 MiB` usable, Ampere `sm_86`, PCIe Gen4 x8, Intel Core i5-12450HX, `20 GB` DDR5, NVMe `btrfs nodatacow`, CachyOS, CUDA 13.x) is **not a FLOP-bound problem—it is a PCIe roofline, representational-alignment, and three-tier memory-hierarchy problem.** By attacking those three bottlenecks directly in `engines/llama.cpp`, sustained committed throughput rose **11.0×** over the initial `6.42 tok/s` port (`70.37` mean / `71.43` peak `rust_2k`, `85.18` code-edit peak), sustained **`49.495 tok/s`** across `32,768` continuous tokens with **zero throughput cliff** at the `16K` spill boundary (`49.45 → 49.79 tok/s`, `0 MiB` VRAM drift, `0` thermal throttle), and passed **192K (`201,873` occupied tokens)** deep-spill needle recall at `30.23 tok/s`. All throughput numbers count **committed output tokens only**.

## 1. The Physics of 6 GB Inference

When a `55B`-parameter hybrid model is squeezed into `5,826 MiB` of usable VRAM, intuition derived from datacenter GPUs breaks down. Three physical mechanisms govern almost all end-to-end performance on this machine:

### 1.1 The PCIe Roofline
Once dense projections, GDN recurrent state, and the hot MoE working set sit in VRAM, **GPU compute is no longer the primary wall.** Across decode and speculative verification cycles, `MoE sync_wait` consumes **`21.7–32.5 ms/cyc`** (typically **`~27–33 ms/cyc`** on steady-state 128K workloads—roughly **65% of total step time**) waiting for cold expert weights to cross the `PCIe Gen4 x8` bus.

> **Key Takeaway:** Any optimization that does not shrink `mb/cyc`, hide `sync_wait`, or raise committed tokens per PCIe transfer cycle vanishes behind the bus. This is why `P3-1` (`IQ2_S` `mmq-few.cu`) delivered a **`+15–44%`** Tensor Core microbenchmark speedup yet produced **flat end-to-end throughput** and was reverted.

Real end-to-end gains came from cutting and hiding PCIe synchronization:
- **Stream-specific MoE sync & hit-only H2D event arming (`7b88bfd`):** Avoids stalling compute on unrelated transfers.
- **Basalt #6 DMA kick (`fcbf7c9`):** A single `cudaStreamQuery(copy_stream)` inside `moe_h2d_mark` forces the CUDA driver to flush queued H2D DMA descriptors immediately rather than batching them lazily.
- **Basalt #3 mapped-memory doorbell + bounded SpinWait (`528ca29`):** Replaces coarse CUDA event synchronization in the MoE compute sync path with a zero-copy mapped-memory doorbell kernel and bounded CPU spin-wait (`LLAMA_MOE_DOORBELL`, enabled by default).
- **L2-A future-cone eviction (`f228a58`) + Basalt #7 `40×256` heat-profile warm-start (`19b4570`):** `L2-A` (`LLAMA_LIGHTCONE_MOE=1`) uses an online `(l-1, e_prev) → top-8 (e_next)` transition table to protect next-layer experts from premature eviction (`-6.4%` `mb/cyc`, `+2.01%` to `+8.81%` multi-domain throughput, `+0 MiB` VRAM). Basalt #7 (`LLAMA_MOE_PROFILE_LOAD`, `profiles/slim2_40x256_heat.prof`, `1,745,696` selections) pre-populates the VRAM MoE cache on boot instead of paying a cold-cache ramp.

### 1.2 Representational Alignment in Speculative Decoding
Speculative decoding amortizes the fixed `~27–33 ms` PCIe MoE transfer across multiple committed tokens per verification step—making **mean accepted draft length (`dl`)** a direct multiplier on bus efficiency.

In commit `80938ab`, a 3-line upstream bug in `engines/llama.cpp/src/models/qwen4exp.cpp` was isolated: the target model was tapping `hc_stream_mean(ctx0, res_hc)` **before** Per-Layer Embeddings (PLE) and Hyper-Connection attention mixing, instead of `attn_mix.cur` **after** PLE. Because `DFlash2` was trained on post-PLE representations, feeding it pre-PLE states misaligned its hidden-state conditioning.

> **Key Takeaway:** Moving those 3 lines from pre-PLE `hc_stream_mean` to post-PLE `attn_mix.cur` nearly doubled DFlash2 mean draft length (**`2.21 → 4.14`**) and jumped sustained `rust_2k` throughput by **`+36.7%`** (**`51.49 → 70.37 tok/s`**).

**Basalt #4 (`b3c29b5`)** compounded this gain by replacing a static truncated draft vocabulary with a **`32K + 1,024` dynamic context draft vocabulary**: the top `32,768` base tokens plus up to `1,024` live tokens harvested from the active prompt/generation context (restoring EOS and `</think>` drafting that static `32K` truncation broke). Cutting the draft LM-head read footprint lifted `rust_2k` by **`+4.0%`** and `code_edit` by **`+2.0%`** while simultaneously freeing **`-16 MiB` VRAM**—reaching **`70.37` mean / `71.43` peak tok/s** (`5,357 MiB` VRAM).

### 1.3 Three-Tier Memory Hierarchy & Deep-Spill Fidelity
Static `256K` KV allocation starves the GPU MoE cache and triggers OOMs on `6 GB`. Instead, QSA KV cache is split across three tiers:
1. **Tier 0 (VRAM Resident Pool):** `LLAMA_KV_RESIDENT=16384` keeps the active `16K` QSA KV working set in VRAM alongside GPU `k_stage`/`v_stage` staging buffers, freeing VRAM for `2,816 MiB` of MoE cache.
2. **Tier 1 (Host DDR5):** Reclaimable `mmap` / pinned staging (`32 MiB` pinned ring under `DEV_MODE=1`, locking only `1,152–1,429.83 MiB` `RssAnon` so `14.4 GiB` remains free for `cargo build` / `rust-analyzer`).
3. **Tier 2 (NVMe SSD Spill & Lazy Engram):** `LLAMA_KV_SPILL_DIR` spills cold QSA pages (`720–1,440 MiB`) to `btrfs nodatacow` NVMe, while the `20.5B` Engram table streams lazily via `mmap`.

Across a **`32,768`-token continuous `DEV_MODE=1` soak** (`663.07 s`, `32,901` final occupied tokens, `f228a58`), crossing the `16K` spill threshold produced **zero throughput cliff**: pre-16K resident median **`49.45 tok/s`** → post-16K spilled median **`49.79 tok/s`** (`49.495 tok/s` overall, **`0 MiB` VRAM drift** post-spill `5,607 → 5,607 MiB`, **`0` thermal throttle** at `83.6 °C` median, `RssAnon` peak `1,429.83 MiB <= 2,048 MiB` **PASS**).

At extreme depth (`192K`), an initial sweep (`benchmarks/occupied_context_sweep.json`, `198,565` occupied tokens) failed needle recall because unstaged QSA VRAM pool overflow entries were read with unmasked garbage logits. Commit **`a233df2`** fixed `tail_idxs`, `pool_idxs`, and Tier-0 overflow **`-INFINITY` masking** in `llama-kv-tiered.cpp`, flipping **192K (`201,873` occupied tokens)** deep-spill needle recall (`CENTURION-OCC-192K-VORTEX63` at ~100K spill) to **PASS** at **`30.23 tok/s`** decode (`214.81 tok/s` prefill, `5,561 MiB` VRAM).

<a id="benchmarks"></a>
## 2. Empirical Results & Occupied-Context Scaling

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/benchmarks-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="docs/assets/benchmarks-light.svg">
  <img alt="Qwen4-35B-A3B Phase 3A/3B Benchmarks on RTX 3050 6 GB" src="docs/assets/benchmarks-light.svg">
</picture>

| Configuration | Context | Decode (`tg`) | Prefill (`pp`) | Speedup | Mechanistic Notes |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **`IQ2_S-Slim2` + `DF2 Q4_0`** (`dio`, `mc2816`, `b3c29b5` `32K+1024` DynCtx) | **128K** | **`70.37 / 68.09`** *(peak `71.43 / 70.36`)* | — | **11.0× / 10.6×** | **`rust_2k` record** (`dl=4.14`, `68.72%` acc, `5,357 MiB` VRAM) / `code_edit` (`dl=3.96`, `71.12%` acc); `attn_mix.cur` + Basalt #4 (`+4.0%`/`+2.0%`, `-16 MiB`) + Basalt #6 kick |
| **`IQ2_S-Slim2` + `DF2 Q4_0`** (`dio`, `mc2528`, `VOCAB=32768`) | **128K** | **`85.18 tok/s`** | `422.5 tok/s` | **13.3×** | Code-edit peak (`n-max 7`) |
| **`Heretic-v2-GSQ-RCO-IQ2_S` + `DF2 Q4_0`** (`mc2816`, `b3c29b5`, cal 41-wt) | **128K** | **`67.78 / 67.05`** *(peak `68.26 / 67.16`)* | — | **10.6× / 10.4×** | `rust_2k` (`dl=4.04`) / `code_edit`; **`6/6` PASS**, **`PPL 1.843`**, **`0/5` refusal** |
| **`IQ2_S-Slim2` + `DF2 Q4_0`** (`256K` Tiered 16K QSA KV, `mc2816`) | **256K** | **`71.69` / `53.54`** | `269.3 tok/s` (35K) | **11.2×** | Short-prompt `code_edit` (`73.44%` / `4.44` len) / `rust_2k` (Phase 3A); `128K mc3072`: `55.87 / 62.98` (`90.93%` MoE hit) |
| **`IQ2_S-Slim2` + Native MTP `shared-Q4_0`** (`mc2560`, `KV_RES=16K`, `L2-A`) | **128K** | **`63.64` / `63.83`** | — | **9.9×** | `rust_2k` L2-A peak (`59.89` warm 5-trial median, `p0_p1_p4_verified.json`); `code_edit` `83.90%` / `2.68` len; `5,535 / 291 MiB` free |
| **`IQ2_S-Slim2` + Native MTP `shared-Q2_K`** (`mc2816`, `KV_RES=16K`, `dio`) | **128K** | **`60.92` / `61.39`** | — | **9.5×** | `rust_2k` (`75.99%` / `2.52` len) / `code_edit` (`82.96%` / `2.66` len); FlashHead (`4.95 MiB`, `C=1024, M=243`) shaves `~0.60 ms` sync |
| **`IQ2_S-Slim2` + `DEV_MODE=1` 32K Continuous Soak** (`f228a58`) | **128K** | **`49.495 tok/s`** | — | **7.7×** | **`32,768` continuous tokens**, `0` cliff @ 16K spill (`49.45 → 49.79`), **`0 MiB` VRAM drift**, `0` thermal throttle @ `83.6 °C`, `RssAnon` peak `1,429.83 MiB <= 2048 MiB` **PASS** |
| **`IQ2_S-Slim2` + `DF2 Q4_0` Spilled Long-Context** (`35K / 65K / 96K` occ) | **256K** | **`39.52 / 38.52 / 36.42`** | `269.28 / 173.85 / 132.25` | **6.2×–5.7×** | GPU `k_stage`/`v_stage` + zero dead trigger upload (`+51.5%` @ `35K` vs `26.09`); `96K` `1.5 GiB` NVMe spill, `5,561 / 265 MiB` free, needle `KEY_96K` **PASS** |
| **`IQ3_XXS` + `DF2 Q8_0`** (`mmap`, `mc1280`, `ub512`) | **128K** | **`37.26 tok/s`** | `336.7 tok/s` | **5.8×** | `99.6%` BF16 recovery |
| `Strata 0.1.75.1 Compact` + `MTP.strata` (`128K`, `q4_0`, external control) | **128K** | `16.60 / 23.80` | — | `2.6×` | `rust_2k` / `code_edit`; our `Slim2` MTP `62.65` / DF2 `71.69` is **3.77× / 3.01× faster** |
| `UD-IQ3_XXS` + `MTP` (original baseline) | **256K** | `6.42 tok/s` | — | `1.0×` | Initial 6 GB port |

### 2.1 P0 Genuinely Occupied Context Sweep (`16K` → `192K`)

**Configured capacity** (`-c 262144`) is reported strictly separately from **genuinely occupied context** (`tokens_cached + prompt_n`). Measured on `Slim2 + DFlash2 Q4_0`, `L2-A`, `KV_RES=16K`, `256K` NVMe spill, `mc2816`, `512` committed output tokens per depth ([`benchmarks/occupied_context_sweep.json`](benchmarks/occupied_context_sweep.json) + `a233df2`):

| Target Depth | Occupied Context | Sustained `tg` | Prefill `pp` | DFlash2 Acc | Needle Recall | VRAM Used / Free | `RssAnon` | Telemetry Notes |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **16K** | `16,947` tok | **`44.76 tok/s`** | `272.7 tok/s` | `51.6%` | **PASS** | `5579 / 247 MiB` | `2069.8 MiB` | `NVMe 1440 MiB`, `splits=52` |
| **32K** | `33,801` tok | **`45.64 tok/s`** | `167.3 tok/s` | `50.5%` | **PASS** | `5583 / 243 MiB` | `1541.6 MiB` | `NVMe 1440 MiB`, `splits=54` |
| **64K** | `67,419` tok | **`39.70 tok/s`** | `82.5 tok/s` | `54.5%` | **PASS** | `5595 / 231 MiB` | `691.1 MiB` | `NVMe 1440 MiB`, `splits=54` |
| **128K** | `132,865` tok | **`37.63 tok/s`** | `67.4 tok/s` | `52.3%` | **PASS** | `5557 / 269 MiB` | `761.4 MiB` | `MoE hit 83.11%`, `NVMe 1440 MiB`, `splits=52` |
| **192K** *(fixed `a233df2`)* | `201,873` tok | **`30.23 tok/s`** | `214.81 tok/s` | — | **PASS** @~100K spill | `5561 / 265 MiB` | — | Needle `CENTURION-OCC-192K-VORTEX63` **PASS** (`tail_idxs`, `pool_idxs`, Tier-0 `-INFINITY` mask fix) |

<a id="architecture"></a>
## 3. System Architecture & Memory Hierarchy

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/architecture-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="docs/assets/architecture-light.svg">
  <img alt="Qwen4-35B-A3B 3-Tier Memory Architecture" src="docs/assets/architecture-light.svg">
</picture>

- **Sparse MoE + Lazy Engram:** `256` experts/layer (`8` active, `3B` active of `35B` trunk) plus a `20.5B` n-gram table streamed lazily from NVMe via `mmap`.
- **Centurion GPU Pipeline (`7b88bfd` → `19b4570`):** 41-layer weighted ClassLRU + S3-FIFO + `L2-A` future-cone eviction (`+2.01%` to `+8.81%` multi-domain), pinned ids D2H (`-10.5%` MoE PCIe traffic, `62.17 MB/cyc`, `256.5 GB/s` eff BW in Wave 14), shrunk Multi-Key CUDA graphs (`GGML_CUDA_GRAPH_MULTI_KEY=1`), `LLAMA_HYBRID_COPY=1`, Basalt #6 `cudaStreamQuery` DMA kick (`fcbf7c9`), Basalt #3 mapped-memory doorbell + bounded SpinWait (`528ca29`), and Basalt #7 `40×256` expert heat profile warm-start (`19b4570`, `profiles/slim2_40x256_heat.prof`).
- **C++/CUDA Memory & Correctness Audit (`80938ab`, `a233df2`):** Fixed `gated_delta_net.cu` static `cudaMalloc` UAF/leak, `llama-kv-tiered.cpp` ctor-throw FD/`mmap` leak + auto-`unlink()`, CUDA graph replay `moe_h2d_wait_armed` race, `move_head(0)` age-masking, `launch.sh` `DEV_MODE=1` handling, and `192K` Tier-0 overflow `-INFINITY` masking.
- **Abliterated `Heretic-v2` Parity:** Calibrated `Heretic-v2-GSQ-RCO-IQ2_S + DFlash2` (`mc2816`, 41-float `LLAMA_MOE_CACHE_WEIGHTS`) reaches **`67.78` mean / `68.26` peak tok/s** (`rust_2k`, `dl=4.04`) and **`67.05 / 67.16 tok/s`** (`code_edit`), with **`6/6` PASS**, **`PPL 1.843`** (beating stock `Slim2` `1.930`), and **`0/5` refusal**.

## 4. What Didn't Work — and Why

Negative results are treated as first-class mechanistic findings rather than footnotes. Every rejected hypothesis below was implemented, measured on the target RTX 3050 6 GB laptop, and reverted when the hardware physics refuted it:

| Hypothesis / Experiment | Measured Outcome | Mechanistic Root Cause & Decision |
| :--- | :--- | :--- |
| **`L1` Lightcone-Spec** *(dynamic `n_max ∈ {1..4}`)* | Regressed both workloads at `n_max=4` (`57.45 / 57.83` vs `58.42 / 61.53`); mixed at `n_max=3` (`60.50 / 60.01`) | Clamping `n_max` to `1` cut mean committed length faster than PCIe savings paid back; fixed `n_max=2` MTP already sits near the PCIe amortization optimum (**Rejected & Reverted**). |
| **`L3` Lightcone-KV** *(1-layer-ahead async QSA prefetch)* | `+8.4%` at 35K (`49.69`) but **`-6.5%` at 65K** (`46.82 → 43.80`), **`+22–24 MiB` VRAM** | 65K decode had only `34,120` raw KV misses (`~1.1 ms/stage` H2D) vs `133,568` `posix_madvise` neighbor blocks (~4× wasted readahead overhead) (**Rejected & Reverted**). |
| **`P3-1` `IQ2_S` `mmq-few.cu`** *(Tensor Core kernel)* | **`+15–44%`** microbenchmark speedup, **flat end-to-end** | Compute gains are completely hidden behind `21.7–32.5 ms` PCIe `sync_wait` (**Rejected & Reverted**). |
| **`P2-2` Static / Adaptive MoE Weights** | Did not beat calibrated 41-float `LLAMA_MOE_CACHE_WEIGHTS` | Static/online reweighting failed to outperform empirically calibrated per-layer miss weights (**Rejected & Reverted**). |
| **`P4-1` P-Core Thread Affinity** | No end-to-end decode speedup on `i5-12450HX` | Host CPU scheduling is not the bottleneck at `cpu-share=0` (**Rejected & Reverted**). |
| **`Basalt #1` Scratch Slots** | No net throughput gain + added complexity | Extra slot indirection did not reduce PCIe `mb/cyc` (**Rejected & Reverted**). |
| **`Basalt #2` Token-Sort** | No-op at `cpu-share=0` | CPU MoE token sorting does no work when `100%` of MoE compute runs on GPU (**Rejected & Reverted**). |
| **Kinetic CUDA Port Gate** | Missing Qwen4 HC, QSA, and multi-stream MTP on CUDA | `engines/llama.cpp` continues unlocking end-to-end gains through `19b4570` (**Gate CLOSED**). |

<details>
<summary>Operational & Configuration Pitfalls Verified on RTX 3050 6 GB + 20 GB RAM</summary>

| Pitfall | Measured Consequence / Rule |
| :--- | :--- |
| **`-ctk/-ctv iq4_nl`** | Saves `110 MiB` VRAM but slashes decode **`50.09 → 27.58 tok/s`**; stick to `q4_0`. |
| **`-ub 512` at 256K** | Adds `+402 MiB` VRAM and OOMs at `256K`; safe at `128K` (`422.2 tok/s` pp). |
| **`IQ3_XXS` vs `IQ2_S` on 20 GB RAM** | `IQ2_S` (`~11.4 GB` CPU) avoids `NV_ERR_NO_MEMORY` DMA starvation; `IQ3_XXS` (`15.54 GB`) pushes `buff/cache` to `13.8 GiB`. |
| **`Strata + MTP` on 6 GB** | `MTP.strata` (`358 MiB`) steals `282 MiB` from GPU cache and slows Strata `28.0 → 25.4 tok/s`. |
| **`prefetch-depth 2` / `cpu-share > 0`** | Either hung or regressed decode on this laptop; `ngram-map-k4v` stacking also hung. |
| **`MemoryMax=8G` cgroup** | Thrashes `mmap` down to **`5.76 tok/s`**; `11G/12G` holds `50.94+ tok/s`. |
| **256K + MTP OOM & Looped `T=3` OOM** | Fixed by capping MTP `n_ubatch <= 8`, `-ncmoe 41`, `-ctkd/-ctvd q4_0` (`5.31 GiB`) and scoping `>= 16 MiB` host-weight scratch copies per graph split (`7/7` exact match). |
| **Blackwell-only engines** | Basalt / qwengine require `sm_120` NVFP4 + `>= 16–32 GB` VRAM; incompatible with `sm_86` 6 GB. |

</details>

<a id="quick-start"></a>
## 5. Quick Start & Launch Profiles

```bash
# 1. Build vendored llama.cpp (CUDA SM 8.6)
git clone https://github.com/LazyGreed/qwen4-35b-a3b-rtx3050.git qwen4 && cd qwen4
scripts/build.sh
```

```bash
# 2. Download GSQ-RCO weights + DFlash2 drafter (or requantize DFlash2 Q8_0 -> Q4_0)
mkdir -p "$HOME/qwen4/models/GSQ-RCO-IQ2_S" "$HOME/qwen4/models/DFlash2"
hf download ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF \
  Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00001-of-00002.gguf \
  ngram/Qwen4-35B-A3B-ngram-BF16.gguf --local-dir "$HOME/qwen4/models/GSQ-RCO-IQ2_S"
ln -sf ngram/Qwen4-35B-A3B-ngram-BF16.gguf "$HOME/qwen4/models/GSQ-RCO-IQ2_S/Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00002-of-00002.gguf"
hf download foobarbif/Qwen4-35B-A3B-DFlash2-GGUF dflash2-Qwen4-35B-A3B-Q8_0.gguf --local-dir "$HOME/qwen4/models/DFlash2"
```

```bash
# 3. Launch OpenAI-compatible server (http://127.0.0.1:8080/v1, model="qwen4")
DEV_MODE=1 ./scripts/launch.sh 128k-iq2s-dflash2   # 50.94/54.79 tok/s, 1,152 MiB RssAnon, 14.4 GiB avail
./scripts/launch.sh 128k-iq2s-dflash2              # 128K Slim2 + 32K+1024 DynCtx + 41L weighted MoE + Basalt #7 heat profile
./scripts/launch.sh 256k-iq2s-dflash2              # 256K full context (30.85 tok/s)
```

<a id="profiles"></a>
### Launch Profiles (`scripts/launch.sh`)

All profiles run `-t 8 -tb 12 --flash-attn on --load-mode mmap --lazy-mode on -np 1`:

| Profile | Model | Ctx | KV | Speculative | GPU MoE Cache | Extra Flags / Env |
| :--- | :---: | :---: | :---: | :--- | :---: | :--- |
| **`128k-iq2s-dflash2`** | `Slim2` / `Slim` / `IQ2_S` | `131072` | `q4_0` | GPU-only `DF2 Q4_0` (`n-max 7`, `p_min 0.00`) | `2,816` / `2,528` / `1,792 MiB` | `ub 256`, `KV_RES=16K`, `ECOSPEC`, `32K+1024` DynCtx (`b3c29b5`), `L2-A`, 41L `MOE_CACHE_WEIGHTS`, `HYBRID_COPY`, `MULTI_KEY`, `MOE_PROFILE_LOAD` (`19b4570`) |
| **`128k-dflash2`** | `IQ3_XXS` | `131072` | `q4_0` | `DFlash2 Q8_0` (`p_min 0.80`) | `1,280 MiB` (`-ncmoe 40`) | `b 2048`, `ub 512`, draft `ub 128` |
| **`256k-iq2s-dflash2`** | `IQ2_S` | `262144` | `q4_0` | `DFlash2 Q4_0` (`p_min 0.80`) | `512 MiB` (`-ncmoe 40`) | `ub 128` |
| **`256k-dflash2`** | `IQ3_XXS` | `262144` | `q4_0` | `DFlash2 Q8_0` | `256 MiB` (`-ncmoe 41`) | `ub 128` |
| **`256k-mtp`** | `IQ3_XXS` | `262144` | `q4_0` | Built-in `MTP` (`n-max 2`) | `320 MiB` (`-ncmoe 41`) | `ub 128`, `-ctkd/-ctvd q4_0` |
| **`256k`** | Any | `262144` | `q4_0` | Off | 2 layers (`-ncmoe 38`) | `ub 128` |
| **`quality` / `balanced` / `fast`** | Any | `64K`/`32K`/`16K` | `q8_0` | Built-in `MTP` (`n-max 2`) | 2 / 4 / 6 layers | `ub 128`, `-ncmoe 38`/`36`/`34` |

<a id="quality"></a>
## 6. Quality Parity, Provenance & Reproducible Artifacts

Evaluated on `Slim2` (`scripts/quality_check.py`) and official Qwen4 thinking sampling (`temp=1.0`, `top_p=0.95`, `top_k=20`, `max_tokens=32768`):

| Benchmark | `llama.cpp` `GSQ-RCO` (`Slim2`) | `Strata Compact` | Official / BF16 Reference | Runner |
| :--- | :---: | :---: | :--- | :--- |
| **Quality Parity** (`Slim2` / `Heretic-v2`) | **6/6 PASS** (`Slim2` `PPL 1.930`; **`Heretic-v2` `PPL 1.843`, `0/5` refusal**) | — | `needle@16K`: `52.39 t/s`; `96K` `KEY_96K` **PASS**; **`192K` deep-spill `CENTURION-OCC-192K-VORTEX63` PASS** (`a233df2`) | `scripts/quality_check.py` |
| **BFCL v4** | **100.0%** *(smoke)* | **100.0%** *(smoke)* | `82.1%` *(community F16 n-gram)* | `scripts/bench_suite.py` |
| **LiveCodeBench v6** | **100.0%** *(smoke)* | `50.0%` *(failed `min_ops`)* | `70.86%` BF16 · `71.24%` `IQ3_XXS` · `68.38%` `IQ2_S` | `scripts/eval_lcb_v6.py` |
| **ContextBench** *(256K NIAH)* | **100.0%** (`192 tok/s` pp) | **100.0%** (`424.7 tok/s` pp) | — | `scripts/bench_suite.py` |

### Verified Artifact & SHA-256 Fingerprints (`benchmarks/p0_p1_p4_verified.json`)

| Artifact | Size (Bytes) | SHA-256 Fingerprint |
| :--- | :---: | :--- |
| `Qwen4-35B-A3B-GSQ-RCO-IQ2_S-Slim2-00001-of-00002.gguf` | `12,973,187,360` | `3fe33056d84159c43288c6667cdc2121464b6efed8447af80b53815978de45b7` |
| `Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00002-of-00002.gguf` *(Engram)* | `40,960,917,696` | *(lazy NVMe mmap shard)* |
| `mtp-Qwen4-35B-A3B-shared-Q4_0.gguf` | `523,464,064` | `e345fe9dd214f88a472c11321967d00c8a4f6cae8610b6d535700d3d1fe1bc15` |
| `dflash2-Qwen4-35B-A3B-Q4_0.gguf` | `233,599,008` | `079e71e3fdf8e4dac2a7413c5e12fd486b04672df6d2ef05841556aa0edbc817` |

### Target Hardware, Documentation & References

| Component | Specification |
| :--- | :--- |
| **GPU / CPU** | RTX 3050 Laptop 6 GB (`5,826 MiB` usable, `sm_86`, PCIe Gen4 x8, `79.7–86.6 °C @ 74.7–86.7 W`) · Intel Core i5-12450HX (`-t 8` / `-tb 12`) |
| **RAM / Storage / OS** | 20 GB DDR5 (`19.2 GB` ZRAM) · NVMe (`btrfs nodatacow`) · CachyOS, CUDA 13.x |

Full technical index: **[docs/README.md](docs/README.md)** · **[Benchmarking Methodology & Ledger](docs/benchmarking.md)** · **[Project Centurion Roadmap](docs/project-centurion-roadmap.md)** · **[Project Lightcone Research](docs/project-lightcone.md)**.

- [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) · [ISTA-DASLab GSQ-RCO-GGUF](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF) · [RadixArk DFlash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) · [foobarbif DFlash2-GGUF](https://huggingface.co/foobarbif/Qwen4-35B-A3B-DFlash2-GGUF) · [Strata](https://modelscope.cn/models/strata-engine/Qwen4-35B-A3B-Strata) · [llama.cpp](https://github.com/ggml-org/llama.cpp)
