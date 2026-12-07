# Project Centurion — Roadmap to 100+ Sustained TPS on RTX 3050 6 GB

> **Target Hardware (Exclusive):** NVIDIA GeForce RTX 3050 Laptop 6 GB (`5,826 MiB` usable, Ampere `sm_86`, PCIe Gen4 x8) • Intel Core i5-12450HX (4 P-cores + 4 E-cores, 12 threads) • 20 GB DDR5 RAM • NVMe SSD (`btrfs nodatacow`) • CachyOS Linux, CUDA 13.x.
> **Target Model:** `Qwen4-35B-A3B` (35B MoE / 3B active, 256 experts × 40 layers, 20.5B n-gram table, hybrid 30 GDN + 10 QSA).

---

## 0. Verified Wave 12–14 Baseline & Physics Roofline (`HEAD=8d2b5f8`)

| Metric | Wave 14 Measured (`Slim2`, `dio`, `mc2528`, `VOCAB=65536`, 40L) | Rust-Dev Mode (`DEV_MODE=1`, `Slim2`, `mmap` + `32 MiB` ring, `mc2528`) |
| :--- | :---: | :---: |
| **128K `rust_2k` (2048 tok, 5-trial median)** | **`57.59 tok/s`** (`9.0×` vs `6.42`; min `55.81`, max `60.17`; trials `55.81, 57.59, 58.44, 60.17, 57.42`) | **`50.94 tok/s`** (`7.9×`, `cgroup 11G/12G`) |
| **128K `code_edit` (1024 tok, 5-trial median)** | **`68.40 tok/s`** (`10.7×`; min `64.39`, max `77.24`; trials `68.40, 64.39, 77.24, 69.67, 65.63`) | **`54.79 tok/s`** (`8.5×`) |
| **128K Code-Edit Peak (`Slim2`, `VOCAB=32768`)** | **`85.18 tok/s`** (`13.3×` vs `6.42`, `n-max 7`) | — |
| **128K 16K Prefill / Decode (`needle@16384`, `--no-thinking`)** | **`422.5 tok/s` pp / `52.39 tok/s` tg** | `383.0 tok/s` pp |
| **256K Warm Decode (`IQ2_S` + `DF2 Q4_0`, `mc512`)** | **`30.85 tok/s`** (`4.8×` vs `6.42`) | **`30.85 tok/s`** |
| **VRAM Used (Free / `5,826 MiB`) & Thermals** | `5,611–5,655 MiB` (`171–215 MiB` free) · `79.7–86.6 °C @ 74.7–86.7 W` | `5,591 MiB` (`235 MiB` free) |
| **Locked Private RAM (`RssAnon`) / `MemAvailable`** | `dio` pinned | **`1,152 MiB` `RssAnon` / `14,773 MiB` (`14.4 GiB`) free** |
| **Quality Parity (`scripts/quality_check.py`, `Slim2`)** | **`6/6 PASS`** (`coding/merge_sorted` `72.41 tok/s`, `math`, `tool`, `structured`, `needle@4096/16384`, PPL `1.930`) | Same weights (`Slim2`) |

- **Steady-state (6,800 cycles):** `TGT 30.98 ms` (`28.58 ms` async + `2.40 ms` sync), GPU-only `DF2 1.35 ms`, `MoE 90.33%` hit, `62.17 MB/cyc` (`-10.5%` MoE PCIe traffic), `sync_wait 23.09 ms`, `eff_bw 256.5 GB/s`.
- **Dynamic KV (`Q4_0` + QSA):** `7.031 MiB/1K` (`16K→128K`, `LLAMA_KV_DYNAMIC=1`).
- **Remaining ceiling:** Pushing from **`57.59` sustained / `68.40` median (`85.18` peak)** toward **`100+ TPS`** shifts focus to **Phase 3** (SM 8.6 kernel fusion, mixed-bit hot/cold experts, and P/E-core hybrid CPU scheduling).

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

### Phase 3 — SM 8.6 Kernel Fusion, Mixed-Bit Experts & Hybrid Scheduling *(Target: **100+ TPS**)*
- **3A. Ampere SM 8.6 Specialized CUDA Kernels:**
  - Fuse 4-stream rank-256 hyper-connections, Gated DeltaNet state updates, QSA sparse index scoring, and `IQ2_S` dequantization; pre-warm dual-bank CUDA graphs to eliminate mid-generation `graph reallocs`.
- **3B. Hot/Cold Expert-Specific Mixed-Bit Quantization:**
  - Keep the top-20% hottest experts at `3.25–4.0 bpw` (VRAM-resident) while compressing cold/tail experts to `1.8–2.25 bpw` — cuts PCIe miss bytes by **~30%** without Strata Compact's global coding degradation (strictly gated on held-out LCB v6 / tool-calling evals).
- **3C. P/E-Core-Aware Hybrid CPU Miss Execution (AVX-VNNI):**
  - Pin latency-critical decode & CUDA launch threads to the **4 P-cores** (`i5-12450HX`) and schedule overflow CPU-miss matmuls + background n-gram/expert warming on the **4 E-cores** so CPU compute overlaps PCIe transfers without adding launch jitter.
- **Exit Criteria:** `>= 100 TPS` sustained on target workloads (or empirically proved hardware ceiling per context/workload with full ablation table).

### Phase 4 — Kinetic Migration *(Strictly Gated)*
- **Rule:** Do **not** rewrite Qwen4 from scratch in `engines/kinetic` while `engines/llama.cpp` can express Phases 0–3.
- **Trigger:** Migrate into Kinetic **only** if `llama.cpp`'s static graph allocator or synchronous buffer model blocks dynamic KV↔MoE paging or dual-stream cross-layer prefetching—and port only proven, benchmarked optimizations.

---

## 3. Immediate Next Action (Phase 3 Kickoff)

1. Profile remaining `sm_86` kernel and `sync_wait` (`23.09 ms/cyc`) bottlenecks after Wave 14 (`57.59` sustained / `68.40` median / `85.18 tok/s` peak).
2. Prototype **3B (Hot/Cold Mixed-Bit Experts)** and **3C (P/E-Core Hybrid CPU Miss Execution)** gated on held-out LCB v6 / BFCL v4 / `quality_check.py` parity.
