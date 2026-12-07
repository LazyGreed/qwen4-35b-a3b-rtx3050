# Project Centurion — Roadmap to 100+ Sustained TPS on RTX 3050 6 GB

> **Target Hardware (Exclusive):** NVIDIA GeForce RTX 3050 Laptop 6 GB (`5,826 MiB` usable, Ampere `sm_86`, PCIe Gen4 x8) • Intel Core i5-12450HX (4 P-cores + 4 E-cores, 12 threads) • 20 GB DDR5 RAM • NVMe SSD (`btrfs nodatacow`) • CachyOS Linux, CUDA 13.x.
> **Target Model:** `Qwen4-35B-A3B` (35B MoE / 3B active, 256 experts × 40 layers, 20.5B n-gram table, hybrid 30 GDN + 10 QSA).

---

## 0. Verified Wave 11 Baseline & Physics Roofline

| Metric | Wave 11 Measured Peak (`dio`, `mc2432`) | Rust-Dev Mode (`DEV_MODE=1`, `mmap`, `mc2112`) |
| :--- | :---: | :---: |
| **128K Sustained 2K Rust** (`IQ2_S-Slim` + `DF2 Q4_0`) | **`56.48 tok/s`** (`8.8×` vs `6.42`) | **`48.25 tok/s`** (`cgroup 11G/12G`) |
| **128K Code-Edit Peak** (`LLAMA_ECOSPEC_BUCKETS=1`) | **`74.35 tok/s`** (`11.6×` vs `6.42`, `n-max 7`) | — |
| **128K Long-Code Prefill** | **`422.7 tok/s`** | **`383.0 tok/s`** |
| **256K Warm Decode** (`IQ2_S` + `DF2 Q4_0`, `mc512`) | **`30.85 tok/s`** (`4.8×` vs `6.42`) | **`30.85 tok/s`** |
| **Locked Private RAM (`RssAnon`) / Sys Avail** | `1,085 MiB` / `2.68 GiB` avail | **`1,256 MiB` `RssAnon` / `13.38 GiB` avail** |

- **DFlash2 `Q4_0`:** `222.78 MiB`, `1.63–1.79 ms/cyc` (`LLAMA_DFLASH2_VOCAB=32768`).
- **Dynamic KV (`Q4_0` + QSA):** `7.031 MiB/1K` (`16K→128K`, `LLAMA_KV_DYNAMIC=1`).
- **Remaining ceiling:** Pushing from **`56.48 / 74.35 tok/s`** toward **`100+ TPS`** shifts focus to **Phase 3** (SM 8.6 kernel fusion, mixed-bit hot/cold experts, and P/E-core hybrid CPU scheduling).

---

## 1. Hard Constraints & Two-Tier Benchmark Protocol

### Hard Constraints
1. **Primary Context:** Full **128K (`131,072`)** context capacity + **32K (`32,768`)** max generation (`256K` kept as secondary compatibility check).
2. **Quality Preservation:** Preserve Qwen4 coding, reasoning, and tool-calling fidelity (baseline `GSQ-RCO-IQ2_S` `96.8%` BF16 recovery / `68.38%` LCB v6; exact optimizations must pass `sha256` greedy parity; approximate optimizations evaluated separately on held-out suites).
3. **Developer Coexistence (`DEV_MODE=1`):** Keep locked private RAM `RssAnon <= 2 GiB` under `mmap` (`>= 12 GiB` available for `cargo build` / `rust-analyzer`).
4. **Honest Counting:** Count **committed output tokens only** — never rejected drafts or prefill tokens.

### Two-Tier Evaluation Loop (Fast Iteration + Rigorous Milestones)
- **Fast Inner Gate (~30s per experiment):** Fixed coding prompt (`220–512` tokens) + `1.8K` long-code prompt + exact `sha256` greedy parity + VRAM/RSS check. Immediately revert any patch that regresses warm or long-code TPS (as done with our rejected `llama-moe-cache.cpp` CPU staging ring).
- **Milestone Gate (Run at 65 / 80 / 100 / 120 TPS):**
  - Occupied contexts: **8K, 32K, 128K** (plus **224K input + 32K output** stress test at `256K` compatibility).
  - **5 trials × 4,096+ sustained output tokens** per configuration.
  - Metrics logged to `benchmarks/centurion_*.json`: median TPS, p95 inter-token latency, acceptance rate, mean committed length, peak VRAM/RSS/swap, NVMe read bytes, GPU clock/temp/throttle mask, and held-out coding/reasoning/tool-calling scores.

---

## 2. Execution Phases

### Phase 0 — Cycle-Level Profiler & True Roofline *(Shipped)*
- [x] **Profiler & Audit (`benchmarks/centurion_phase0_profile.json`):** Instrumented `llama-moe-cache.cpp` and `common/speculative.cpp` with per-cycle `draft_ms`, `verify_gpu_ms`, `moe_h2d_ms`, hit rate, and occupied 8K / 32K / 128K ceilings.

### Phase 1 — Dynamic VRAM Redistribution & Zero-Waste Drafting *(Shipped)*
- [x] **1A. Dynamic KV (`Q4_0` + QSA, `LLAMA_KV_DYNAMIC=1`):** `7.031 MiB/1K` (`16K→128K`), reclaiming unused KV VRAM directly for `--moe-cache-mib` (`2,112 MiB` `mmap` / `2,432 MiB` `dio`).
- [x] **1B. 32K Truncated DFlash2 Draft Head (`LLAMA_DFLASH2_VOCAB=32768`):** `DFlash2 Q4_0` (`222.78 MiB`, `1.63–1.79 ms/cyc`) cuts draft LM-head bandwidth.
- [x] **1C. Multi-Key CUDA Graphs (`GGML_CUDA_GRAPH_MULTI_KEY=1`):** Eliminates mid-generation graph realloc stalls across variable draft/verify shapes.

### Phase 2 — Breaking the PCIe Wall & EcoSpec *(Shipped)*
- [x] **2A. MoE Overlap, Cache & Staging (`LLAMA_HYBRID_COPY=1`, `mc2112`/`mc2432`):** Overlaps H2D expert transfers with GPU compute and eliminates CPU staging bottlenecks.
- [x] **2B. GDN Replay Fusion, MMF Small-N & MMVQ 16-Lane:** Cuts GPU-side Gated DeltaNet and small-batch `IQ2_S` matmul latency on `sm_86`.
- [x] **2C. EcoSpec Calibration & Buckets (`LLAMA_ECOSPEC=1`, `LLAMA_ECOSPEC_BUCKETS=1`, `n-max 7`):** Cost-aware speculation reaches **`56.48 tok/s`** sustained 2K Rust and **`74.35 tok/s`** code-edit peak @ 128K.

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

1. Profile remaining `sm_86` kernel bottlenecks after Wave 11 (`56.48` sustained / `74.35 tok/s` peak).
2. Prototype **3B (Hot/Cold Mixed-Bit Experts)** and **3C (P/E-Core Hybrid CPU Miss Execution)** gated on held-out LCB v6 / BFCL v4 parity.
