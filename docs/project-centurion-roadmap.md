# Project Centurion — Roadmap to 100+ Sustained TPS on RTX 3050 6 GB

> **Target Hardware (Exclusive):** NVIDIA GeForce RTX 3050 Laptop 6 GB (`5,826 MiB` usable, Ampere `sm_86`, PCIe Gen4 x8) • Intel Core i5-12450HX (4 P-cores + 4 E-cores, 12 threads) • 20 GB DDR5 RAM • NVMe SSD (`btrfs nodatacow`) • CachyOS Linux, CUDA 13.x.
> **Target Model:** `Qwen4-35B-A3B` (35B MoE / 3B active, 256 experts × 40 layers, 20.5B n-gram table, hybrid 30 GDN + 10 QSA).

---

## 0. Verified Baseline & Physics Roofline (`HEAD=b3c29b5`)

| Metric | Phase 3A/3B Measured (`Slim2`, `LLAMA_KV_RESIDENT=16384`, `dio`) | Wave 14 / Rust-Dev (`DEV_MODE=1`, `mmap` + `32 MiB` ring) |
| :--- | :---: | :---: |
| **128K `rust_2k` / `code_edit` Record (`Slim2 + DFlash2`, `mc2816`, `b3c29b5`)** | **`70.37 / 68.09 tok/s` mean** (peak **`71.43 / 70.36`**; `dl=4.14 / 3.96`, `acc=68.72% / 71.12%`, `5,357 MiB` VRAM) | `attn_mix.cur` + Basalt #4 (`32K+1024`, `+4.0%`/`+2.0%`, `-16 MiB`) + Basalt #6 kick |
| **128K Native MTP (`shared-Q4_0`, `mc2560`, `L2-A`)** | **`63.64 tok/s`** peak (`59.89` warm 5-trial median, `p0_p1_p4_verified.json`) / `63.83` `code_edit` | Wave 14 DF2: `57.59` / `32K` continuous `DEV_MODE=1`: **`49.495 tok/s`** (`RssAnon 1,429.83 MiB`) |
| **128K `code_edit` (MTP `shared-Q4_0` / `shared-Q2_K` `mc2816`)** | **`63.83 tok/s`** (`83.90%` / `2.68` len) · `Q2_K`: `60.92 / 61.39` (`75.99%` / `82.96%`) | Wave 14 DF2: `68.40` / `DEV_MODE=1`: **`54.79 tok/s`** |
| **128K Code-Edit Peak (`Slim2` + `DF2`, `VOCAB=32768`)** | **`85.18 tok/s`** (`13.3×` vs `6.42`, `n-max 7`) | — |
| **256K Tiered 16K QSA KV Short-Prompt (`Slim2 + DF2`, `mc2816`, `splits=42`)** | **`71.69 tok/s`** `code_edit` (`73.44%` / `4.44` len), `53.54` `rust_2k`; `128K mc3072`: `55.87 / 62.98` (`90.93%` MoE hit, `270.63 GB/s`) | Pre-3A 256K (`mc512`): `30.85 tok/s` |
| **256K Spilled Occupied (`35K / 65K / 96K` tok, `splits=52/131`)** | **`39.52 / 38.52 / 36.42 tok/s`** (`pp 269.28 / 173.85 / 132.25`; **`+51.5%`** @ `35K` vs `26.09`; `96K` `1.5 GiB` NVMe spill, `KEY_96K` **PASS**) | — |
| **`Heretic-v2-GSQ-RCO-IQ2_S` (`128K`, `mc2816`, `b3c29b5`, cal 41-wt)** | **`67.78 / 67.05 tok/s` mean** (peak **`68.26 / 67.16`**; `rust_2k` `dl=4.04` / `code_edit`); **`6/6` PASS**, **`PPL 1.843`**, **`0/5` refusal** | Calibrated 41-float weights in `launch.sh` (Phase 3B pre-fix: `56.37 / 70.54`) |
| **192K Deep-Spill Occupied (`a233df2`, `201,873` tok)** | **`30.23 tok/s`** decode (`pp 214.81 tok/s`, `5,561 MiB` VRAM), needle @ ~100K deep NVMe spill **PASS** (`CENTURION-OCC-192K-VORTEX63`) | Fixed `tail_idxs`, `pool_idxs`, and Tier-0 overflow `-INFINITY` masking |
| **External Control (`Strata 0.1.75.1` Compact + `MTP.strata`, `128K q4_0`)** | `16.60` `rust_2k` / `23.80` `code_edit` (our `Slim2` MTP `62.65` / DF2 `71.69` is **3.77× / 3.01× faster**) | — |
| **VRAM Used (Free / `5,826 MiB`) & Locked RAM** | MTP boot `5,535 / 291 MiB` free · `96K` spill `5,561 / 265 MiB` free | `DEV_MODE=1`: `5,591 / 235 MiB`, **`1,152 MiB` `RssAnon` / `14.4 GiB` free** |

- **FlashHead (`slim2-c1024-m243.fh.gguf`, `4.95 MiB`, `C=1024, M=243`, C-accel CPU build `~61.3s`):** shaves `~0.60 ms` sync (`+1.44 tok/s` on `code_edit` at `mc2304`), dense wins `rust_2k`; `Heretic-v2` index built (`4.95 MiB`, `mean_cos=0.5226`).
- **Wave 14 steady-state reference (`6,800` cycles):** `TGT 30.98 ms` (`28.58 ms` async + `2.40 ms` sync), GPU-only `DF2 1.35 ms`, `MoE 90.33%` hit (`90.93%` @ `mc3072`, `eff_bw 270.63 GB/s`), `62.17 MB/cyc` (`-10.5%` MoE PCIe traffic).

---

## 1. Hard Constraints & Two-Tier Benchmark Protocol

### Hard Constraints
1. **Primary Context:** Full **128K (`131,072`)** context capacity + **32K (`32,768`)** max generation (`256K` kept as secondary compatibility check).
2. **Quality Preservation:** Preserve Qwen4 coding, reasoning, and tool-calling fidelity (`Slim2` `quality_check.py` `6/6 PASS`, PPL `1.930`; baseline `GSQ-RCO-IQ2_S` `96.8%` BF16 recovery / `68.38%` LCB v6; exact optimizations must pass `sha256` greedy parity; approximate optimizations evaluated separately on held-out suites).
3. **Developer Coexistence (`DEV_MODE=1`):** Keep locked private RAM `RssAnon <= 2 GiB` under `mmap` (`1,152 MiB` actual, `14.4 GiB` available for `cargo build` / `rust-analyzer`).
4. **Honest Counting:** Count **committed output tokens only** — never rejected drafts or prefill tokens.

### Two-Tier Evaluation Loop (Fast Iteration + Rigorous Milestones)
- **Fast Inner Gate (~30s per experiment):** Fixed coding prompt (`220–512` tokens) + `1.8K` long-code prompt + exact `sha256` greedy parity + VRAM/RSS check. Immediately revert any patch that regresses warm or long-code TPS (as done with our rejected `llama-moe-cache.cpp` CPU staging ring).
- **Milestone Gate (Run at 65 / 80 / 100 / 120 TPS):**
  - Occupied contexts: **8K, 32K, 128K** (plus **224K input + 32K output** stress test at `256K` compatibility).
  - **5 trials × 2,048–4,096+ sustained output tokens** per configuration.
  - Metrics logged to `benchmarks/centurion_*.json`: median TPS, p95 inter-token latency, acceptance rate, mean committed length, peak VRAM/RSS/swap, NVMe read bytes, GPU clock/temp/throttle mask, and held-out coding/reasoning/tool-calling scores.

---

## 2. Execution Phases

### Phase 0 — Cycle-Level Profiler & True Roofline *(Shipped)*
- [x] **Profiler & Audit (`benchmarks/centurion_phase0_profile.json`):** Instrumented `llama-moe-cache.cpp` and `common/speculative.cpp` with per-cycle `draft_ms`, `verify_gpu_ms`, `moe_h2d_ms`, hit rate, and occupied 8K / 32K / 128K ceilings.

### Phase 1 — Dynamic VRAM Redistribution & Zero-Waste Drafting *(Shipped)*
- [x] **1A. Dynamic KV (`Q4_0` + QSA, `LLAMA_KV_DYNAMIC=1`):** `7.031 MiB/1K` (`16K→128K`), reclaiming unused KV VRAM directly for `--moe-cache-mib` (`2,528 MiB` on `Slim2`).
- [x] **1B. GPU-Only DFlash2 `Q4_0` Draft Head (`1.35 ms/cyc`):** `222.78 MiB` drafter with `1.0×` scale skip; `LLAMA_DFLASH2_VOCAB=65536` default (`32768` peaks at `85.18 tok/s`).
- [x] **1C. Multi-Key CUDA Graphs (`GGML_CUDA_GRAPH_MULTI_KEY=1`):** Eliminates mid-generation graph realloc stalls across variable draft/verify shapes.

### Phase 2 — Breaking the PCIe Wall, EcoSpec & Waves 12–14 *(Shipped)*
- [x] **2A. MoE Overlap, Cache & Staging (`LLAMA_HYBRID_COPY=1`, `32 MiB` pinned ring):** Overlaps H2D expert transfers with GPU compute; keeps `DEV_MODE=1` at `50.94 / 54.79 tok/s` with `1,152 MiB` `RssAnon` and `14.4 GiB` free.
- [x] **2B. GDN Replay Fusion, MMF Small-N & MMVQ 16-Lane:** Cuts GPU-side Gated DeltaNet and small-batch `IQ2_S` matmul latency on `sm_86`.
- [x] **2C. EcoSpec Calibration & Buckets (`LLAMA_ECOSPEC=1`, `n-max 7`):** Cost-aware speculation across coding and sustained generation.
- [x] **2D. Waves 12–14 (`252537d` → `8d2b5f8`):**
  - **Wave 12:** Per-layer MoE miss telemetry + 40-layer `LLAMA_MOE_CACHE_WEIGHTS` slot weighting + DFlash2 `1.0×` scale skip.
  - **Wave 13:** Shrunk CUDA graph `node_properties` — fixed false EcoSpec warmup resets (`TGT 30.98 ms = 28.58 async + 2.40 sync`).
  - **Wave 14:** ClassLRU verify-batch hit weighting + S3-FIFO cold demotion + pinned ids D2H (**`-10.5%` MoE PCIe traffic**, `90.33%` hit, `62.17 MB/cyc`, `eff_bw 256.5 GB/s`); `scripts/launch.sh` updated to `Slim2` / `mc2528` / `VOCAB=65536` / GPU-only DF2 / 40-layer weights defaults.

### Phase 3 — Tiered QSA KV Spill, Native MTP I/O Sharing & FlashHead *(3A/3B Shipped @ `050ce5f`)*
- [x] **3A. Tiered 16K QSA KV + 256K NVMe Spill (`9f3532c` → `050ce5f`):**
  - `LLAMA_KV_RESIDENT=16384` + `LLAMA_KV_SPILL_DIR` with GPU `k_stage`/`v_stage`, `4 MiB` `rows_host`, and zero dead trigger upload (`splits=42` direct / `52` spilled decode / `131` prefill).
  - Unlocks `mc2816` at 256K (**`71.69 tok/s`** `code_edit`, `53.54` `rust_2k`) and `mc3072` at 128K (`55.87 / 62.98 tok/s`, `90.93%` MoE hit, `270.63 GB/s`), and sustains **`39.52 tok/s`** @ `35K` (`+51.5%` vs `26.09`, needle **PASS**), **`38.52 tok/s`** @ `65K`, and **`36.42 tok/s`** @ `96K` (`1.5 GiB` NVMe spill, `5,561 / 265 MiB` free, needle `KEY_96K` **PASS** `CENTURION-96K-OK`).
- [x] **3B. Native MTP I/O Sharing, FlashHead & `Heretic-v2`:**
  - Native MTP `shared-Q4_0` (`mc2560`, `n_max=2`, `KV_RES=16K`, `dio`) sets a **new all-time `rust_2k` record at `62.65 tok/s`** (`+5.06` vs Wave 14 `57.59`, `77.03%` acc / `2.54` len) and `63.83 tok/s` `code_edit` (`83.90%` / `2.68` len, `5,535 / 291 MiB` free).
  - Native MTP `shared-Q2_K` (`mc2816`): `60.92 / 61.39 tok/s`. FlashHead (`slim2-c1024-m243.fh.gguf`, `4.95 MiB`, `C=1024, M=243`, C-accel CPU build `~61.3s`) shaves `~0.60 ms` sync (`+1.44 tok/s` `code_edit` @ `mc2304`), dense wins `rust_2k`.
  - Abliterated `Heretic-v2-GSQ-RCO-IQ2_S` (calibrated 41-float `LLAMA_MOE_CACHE_WEIGHTS` wired in `scripts/launch.sh`): **`56.37 / 70.54 tok/s`** (`DF2 Q4_0 mc2816`, `KV_RES=16K`, `dio`; **`+5.35 tok/s` / `+8.21%`** `code_edit` vs uncal `65.19`, `eff_bw 281.04 / 284.61 GB/s`, boot `5,557 / 269 MiB` free), `56.32 / 58.23` (`MTP Q2_K mc2304`), **`6/6` PASS**, **`PPL 1.843`**, **`0/5` refusal**, FlashHead `heretic-v2-c1024-m243.fh.gguf` (`4.95 MiB`, `mean_cos=0.5226`).
- [ ] **3C. Remaining Ceiling Push (SM 8.6 Kernel Fusion, Mixed-Bit Hot/Cold Experts & P/E-Core Hybrid Scheduling):**
  - Fuse 4-stream rank-256 hyper-connections, GDN updates, and `IQ2_S` dequant; compress tail experts to cut PCIe miss bytes; pin latency-critical threads to P-cores and overflow miss compute to E-cores (`i5-12450HX`).

### Phase 4 — Kinetic Migration *(Gate CLOSED)*
- **Status:** **CLOSED** — `engines/kinetic` currently lacks Qwen4 Hyper-Connections (HC), QSA attention, and multi-stream MTP on CUDA, while `engines/llama.cpp` continues to unlock end-to-end wins through `b3c29b5` (`70.37` mean / `71.43` peak tok/s).
- **Trigger:** Re-open **only** if `llama.cpp`'s static graph allocator or synchronous buffer model becomes a proven hard blocker for dynamic KV↔MoE paging or dual-stream cross-layer prefetching.

---

## 3. Immediate Next Action & Experimental Research (Post-Phase 3A/3B)

1. Profile remaining `sm_86` kernel and `sync_wait` bottlenecks after Phase 3A/3B (`62.65` `rust_2k` MTP record, `71.69` 256K / `36.42@96K` spill, `85.18` peak).
2. Evaluate **3C (SM 8.6 Kernel Fusion, Hot/Cold Mixed-Bit Experts & P/E-Core Hybrid Scheduling)** gated on held-out LCB v6 / BFCL v4 / `quality_check.py` parity.
3. Explore **[Project Lightcone](project-lightcone.md)** (experimental quantum-inspired classical scheduling & quantization track: `L1` dynamic speculation depth, `L2` cross-layer MoE prefetch & future-cone eviction, `L3` 1-layer-ahead async QSA KV spill prefetch, and `L4` perturbation-amplification `IQ2_XS` mixed-bit allocation).

---

## 4. P0–P4 Execution Checklist (Post-L2-A / Pre-100 TPS)

### P0 — Sustained TPS & Benchmark Integrity *(Completed @ `f228a58` + `a233df2`)*
- [x] **Streaming SSE Rolling-TPS & Integrity Harness (`scripts/bench_p0_occupied.py`):** Per-token/chunk wall-clock timestamps, rolling `512`-token and `1,024`-token sustained TPS curves (`min`/`median`/`p10`/`p90`/`mean`, peak vs. sustained, cold vs. warm), explicit configured `-c` vs. genuinely occupied (`tokens_cached + prompt_n`) accounting, `5`-trial & `32K` (`--max-tokens 32768`) continuous-generation support, L2-A ON vs. OFF multi-domain suite (`rust_2k`, `code_edit`, `reasoning`, `tool_calling`), per-trial GPU/RSS/VmSwap/NVMe-spill telemetry, model GGUF metadata + SHA-256 fingerprint, and raw JSONL trace emission (`benchmarks/traces/<run_id>.jsonl`).
- [x] **P0 Genuinely Occupied Context Sustained Throughput Sweep (`benchmarks/occupied_context_sweep.json`):** Explicitly distinguishes **configured capacity** (`-c 262144`) from **genuinely occupied context** (`Slim2 + DFlash2 Q4_0`, `L2-A`, `KV_RES=16K`, `256K` NVMe spill, `mc2816`, `512` committed output tokens per depth):

  | Target Depth | Occupied Context | Sustained `tg` | Prefill `pp` | DFlash2 Acc | Needle Recall | VRAM Used / Free | `RssAnon` | Telemetry Notes |
  | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
  | **16K** | `16,947` tok | **`44.76 tok/s`** | `272.7 tok/s` | `51.6%` | **PASS** | `5579 / 247 MiB` | `2069.8 MiB` | `NVMe 1440 MiB`, `splits=52` |
  | **32K** | `33,801` tok | **`45.64 tok/s`** | `167.3 tok/s` | `50.5%` | **PASS** | `5583 / 243 MiB` | `1541.6 MiB` | `NVMe 1440 MiB`, `splits=54` |
  | **64K** | `67,419` tok | **`39.70 tok/s`** | `82.5 tok/s` | `54.5%` | **PASS** | `5595 / 231 MiB` | `691.1 MiB` | `NVMe 1440 MiB`, `splits=54` |
  | **128K** | `132,865` tok | **`37.63 tok/s`** | `67.4 tok/s` | `52.3%` | **PASS** | `5557 / 269 MiB` | `761.4 MiB` | `MoE hit 83.11%`, `NVMe 1440 MiB`, `splits=52` |
  | **192K** *(fixed `a233df2`)* | `201,873` tok | **`30.23 tok/s`** | `214.81 tok/s` | — | **PASS** @~100K spill | `5561 / 265 MiB` | — | Needle `CENTURION-OCC-192K-VORTEX63` **PASS** (`tail_idxs`, `pool_idxs`, Tier-0 `-INFINITY` mask fix) |

- [x] **5-Trial Cold/Warm Curves, SHA-256 Fingerprints & Raw JSONL Traces (`f228a58`, `benchmarks/p0_p1_p4_verified.json`):** Archived SHA-256 model hashes, raw traces in `benchmarks/traces/` (`p0_mtp_5trial.jsonl`, `p0_df2_5trial.jsonl`, `p4_32k_telemetry.jsonl`), 5-trial cold vs. warm curves (`MTP`: `58.63 → 59.89` warm median; `DF2` pre-fix: `53.27 → 53.78`), and `32K` continuous generation (`49.495 tok/s`).
- [x] **192K Deep-Spill Needle Recall Fixed (`a233df2`):** Fixed `tail_idxs`, `pool_idxs`, and Tier-0 overflow `-INFINITY` masking in `llama-kv-tiered.cpp` — `201,873` occupied tokens, needle @ ~100K deep NVMe spill **PASS** (`CENTURION-OCC-192K-VORTEX63`), `30.23 tok/s` decode (`pp 214.81 tok/s`, `5,561 MiB` VRAM).

### P1 — L2-A Validation & Launch Profile Sync *(Completed @ `f228a58`)*
- [x] **Reproducible Launch Profiles (`scripts/launch.sh`):** Added `mtp-l2a`, `256k-spill`, and `heretic-l2a`, synced Basalt #4 `32K + 1,024` DynCtx defaults (`b3c29b5`), and fixed `DEV_MODE=1` handling (`80938ab`).
- [x] **Multi-Domain L2-A ON vs. OFF Gate (`f228a58`, `benchmarks/p0_p1_p4_verified.json`):** Verified **`+2.01%` to `+8.81%`** sustained gains (`rust_2k@0K` `+3.10%`, `reasoning@0K` `+2.01%`, `tool_calling@0K` `+3.49%`, `32K` spilled `rust_2k` `+8.81%`; `code_edit@0K` `-2.38%`).

### P2 — PCIe / MoE / KV & C++/CUDA Audit *(Shipped through `b3c29b5`)*
- [x] **P2-1 & Basalt #6 / #4 (`7b88bfd`, `fcbf7c9`, `b3c29b5`):** Stream-specific MoE PCIe sync + hit-only H2D event arming (`7b88bfd`), Basalt #6 `cudaStreamQuery(copy_stream)` DMA kick (`fcbf7c9`), and Basalt #4 `32K + 1,024` dynamic context draft vocab (`b3c29b5`: `+4.0%` `rust_2k`, `+2.0%` `code_edit`, `-16 MiB` VRAM). Combined with `80938ab` `attn_mix.cur` fix: **`Slim2 + DF2` `70.37` mean / `71.43` peak** (`rust_2k`, `5,357 MiB` VRAM) and **`68.09 / 70.36`** (`code_edit`); **`Heretic-v2 + DF2` `67.78 / 68.26`** (`rust_2k`) and **`67.05 / 67.16`** (`code_edit`).
- [x] **C++/CUDA Memory Audit & Leak Fixes (`80938ab`):** Fixed `gated_delta_net.cu` static `cudaMalloc` UAF/leak, `llama-kv-tiered.cpp` ctor-throw FD/`mmap` leak + auto-`unlink()`, CUDA graph replay `moe_h2d_wait_armed` race, `move_head(0)` age-masking, and `launch.sh` `DEV_MODE=1`.
- [x] **Belady Optimal Eviction Simulator (`scripts/sim_moe_belady.py`):** Offline trace-driven oracle for quantifying remaining MoE cache eviction headroom vs. ClassLRU + L2-A.
- [ ] **Further MoE / KV Spill Headroom:** Use `scripts/sim_moe_belady.py` traces to evaluate whether any online eviction policy can close the remaining gap to Belady without inflating `sync_wait`.

### P3 — Kinetic GPU Port & SM 8.6 Kernels *(Gated / CLOSED)*
- [x] **P3-1 `IQ2_S` `mmq-few.cu` Evaluated & Reverted:** `+15–44%` microbenchmark speedup, but flat end-to-end behind PCIe `sync_wait` — reverted.
- [ ] **Kinetic Port Gate — CLOSED:** Remains closed because `engines/kinetic` lacks HC, QSA, and multi-stream MTP on CUDA.

### P4 — i5-12450HX Affinity & Thermal / `DEV_MODE` Sustainability *(Soak PASS @ `f228a58`)*
- [x] **32,768-Token Continuous `DEV_MODE=1` Soak (`f228a58`, `benchmarks/p0_p1_p4_verified.json`):** Sustained **`49.495 tok/s`** across `32,768` continuous tokens (`663.07 s`), **`0` cliff @ 16K spill** (`49.45 → 49.79 tok/s`), **`0 MiB` VRAM drift** post-spill (`5,607 → 5,607 MiB`), **`0` thermal throttle** at `83.6 °C` median, and `RssAnon` peak **`1,429.83 MiB <= 2,048 MiB`** (**PASS**).
- [x] **P4-1 P-Core Affinity Evaluated & Reverted:** No end-to-end gain on `i5-12450HX` — reverted.

### Rejected & Reverted (Honest Ledger)

| Experiment | Measured Outcome | Decision |
| :--- | :--- | :--- |
| **`P2-2` Static / Adaptive MoE Weights** | Did not beat calibrated 41-float weights end-to-end | **Rejected & Reverted** |
| **`P4-1` P-Core Thread Affinity** | No end-to-end decode speedup on `i5-12450HX` | **Rejected & Reverted** |
| **`P3-1` `IQ2_S` `mmq-few.cu`** | `+15–44%` kernel microbenchmark, flat end-to-end behind PCIe `sync_wait` | **Rejected & Reverted** |
| **`Basalt #1` Scratch Slots** | No net gain / added complexity | **Rejected & Reverted** |
| **`Basalt #2` Token-Sort** | No-op at `cpu-share=0` | **Rejected & Reverted** |
| **Kinetic CUDA Port Gate** | Missing HC, QSA, and multi-stream MTP on CUDA | **CLOSED** |

### Deferred — L4 Lightcone-Quant
- [ ] **L4 Perturbation-Amplification Mixed-Bit Requantization *(Deferred)*:** Offline 40-layer sensitivity analysis and `llama-quantize` recipes (`scripts/l4_balanced_tensor_types.txt`, `scripts/l4_fast_tensor_types.txt`, `benchmarks/l4_lightcone_quant_plan.json`) are ready; blocked on downloading full `Q8_0`/`BF16` source GGUF + matching `.imatrix` on a faster link, then gated on `quality_check.py` / LCB v6 / BFCL v4 parity.
