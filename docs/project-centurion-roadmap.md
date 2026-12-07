# Project Centurion — Roadmap to 100+ Sustained TPS on RTX 3050 6 GB

> **Target Hardware (Exclusive):** NVIDIA GeForce RTX 3050 Laptop 6 GB (`5,826 MiB` usable, Ampere `sm_86`, PCIe Gen4 x8) • Intel Core i5-12450HX (4 P-cores + 4 E-cores, 12 threads) • 20 GB DDR5 RAM • NVMe SSD (`btrfs nodatacow`) • CachyOS Linux, CUDA 13.x.
> **Target Model:** `Qwen4-35B-A3B` (35B MoE / 3B active, 256 experts × 40 layers, 20.5B n-gram table, hybrid 30 GDN + 10 QSA).

---

## 0. Verified Starting Baseline & Physics Roofline

| Metric | Current Measured Peak (`34dc31a`) | Rust-Dev Mode (`DEV_MODE=1`) |
| :--- | :---: | :---: |
| **128K Warm Decode** (`IQ2_S` + `DF2 Q4_0` + `selcpu`) | **`52.44 tok/s`** (`--load-mode dio`, `mc1984`) | **`48.34 tok/s`** (`mmap`, `mc1792`, `cgroup 11G/12G`) |
| **128K Long-Code Decode / Prefill** | **`38.59 tok/s`** / **`422.2 tok/s`** (`ub512`) | **`35.83 tok/s`** / **`285.5 tok/s`** |
| **256K Warm Decode** | **`30.85 tok/s`** (`mc512`, `477 MiB` free) | **`30.85 tok/s`** |
| **Locked Private RAM (`RssAnon`) / Avail for `cargo`** | `12.1 GiB` pinned / `2.7 GiB` avail | **`1.26 GiB` locked / `13.4 GiB` avail** |

### Why We Are at `52.4 tok/s` Today (`~58 ms` per 3-token cycle)
- **`~41.5 ms` (73%):** PCIe Gen4 x8 uploading missed routed experts (`1,792–1,984 MiB` GPU cache holds only **~15–17%** of `10,240` experts; ~450 MiB transferred per 3-token verify step at ~11 GB/s).
- **`~15.0 ms` (27%):** GPU attention, GDN, dense projections, DFlash2 draft pass, and CUDA sync (~200 tok/s theoretical ceiling if 100% VRAM-resident).
- **Core implication:** Reaching **65 → 80 → 100+ TPS** requires attacking **PCIe expert miss volume & overlap** first, then **increasing committed tokens per verify cycle**, then **SM 8.6 kernel fusion**.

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

### Phase 0 — Cycle-Level Profiler & True Roofline *(Baseline Audit)*
- **Goal:** Replace estimates with exact microsecond attribution before writing optimization code.
- **Work:**
  - Instrument `engines/llama.cpp/src/llama-moe-cache.cpp` (per-layer hit rate, miss count, bytes uploaded, H2D duration, eviction churn) and `common/speculative.cpp` (DFlash2 draft ms vs target verify ms vs rollback ms).
  - Run `nsys` / CUDA event timers on occupied **8K, 32K, and 128K** contexts to measure exact GPU compute vs PCIe DMA vs CUDA sync vs QSA/GDN latency.
  - Publish `benchmarks/centurion_phase0_profile.json` with empirical hardware ceilings per context length.
- **Exit Criteria:** `<5%` unaccounted cycle time; verified baseline median TPS at occupied 8K / 32K / 128K.

### Phase 1 — Dynamic VRAM Redistribution & Zero-Waste Drafting *(Target: **65+ TPS**)*
- **1A. Dynamic Paged KV ↔ MoE Cache Lending *(Highest ROI)*:**
  - Currently `128K q4_0 KV` reserves `~720 MiB` VRAM upfront even when only 8K tokens are occupied (~94% wasted).
  - Implement paged KV allocation (growing in `8K–16K` blocks) and lend unoccupied KV pages directly to `--moe-cache-mib` (`1.8 GiB → ~2.45 GiB` at 8K–32K, shrinking smoothly as context fills toward 128K).
- **1B. 32K Truncated / L2-Resident DFlash2 Draft Head (`d2t`):**
  - Build a frequency-ranked `32,768`-token `d2t` mapping + dynamic per-sequence prompt supplement for `dflash2-Qwen4-35B-A3B-Q4_0.gguf` (leverages `llama.cpp`'s existing `d2t` path in `src/models/dflash.cpp`), cutting draft LM-head bandwidth **~8×**.
- **1C. 3-Bit KV Cache (`turbo3` / QSA-Aware KV):**
  - Port 3-bit KV quantization (inspired by `llama-cpp-turboquant`) to reclaim `~220 MiB` even at **fully occupied 128K**, pushing `--moe-cache-mib` past `2.05 GiB` at 128K occupied.
- **Exit Criteria:** `>= 65 TPS` sustained at 8K–32K occupied, `>= 58 TPS` at 128K occupied, `0` accuracy regression on exact path.

### Phase 2 — Breaking the 73% PCIe Wall *(Target: **80+ TPS**)*
- **2A. Dual-Stream Cross-Layer Async VRAM Prefetcher:**
  - Add a dedicated CUDA H2D copy stream (`cudaStream_t`) + lightweight 1-layer-ahead routing predictor (or draft-token router lookahead) so layer `L+1` expert misses upload **in parallel** with layer `L` GPU compute (zero CPU-side `memcpy` serialization).
- **2B. Expert-Cost-Aware Speculation + Expert-Grouped Verify Dedup:**
  - Replace static `n_max=3` with a dynamic cost model choosing draft depth `k ∈ [1..7]` maximizing `E[committed(k)] / (t_gpu(k) + t_pcie(unique_misses(k)))`.
  - Deduplicate expert loads across all `k+1` verified positions and execute one fused grouped GEMM per unique expert.
- **2C. Hybrid Drafting (DFlash2 + Cost-Gated Code-Copy / Prompt Lookup):**
  - Diagnose and fix why `ngram-map-k4v,draft-dflash2` hung on 6 GB; implement a lightweight zero-VRAM prompt-lookup / code-copy drafter that automatically takes over during edits/refactors/repetitive tool JSON, targeting **`>= 4.5–6.0` committed tokens per cycle**.
- **Exit Criteria:** `>= 80 TPS` sustained on coding/agentic workloads at 8K–32K occupied, `>= 68 TPS` at 128K occupied.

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

## 3. Immediate Next Action (Phase 0 Kickoff)

1. Build `scripts/profile_centurion.py` + minimal timing counters in `llama-moe-cache.cpp` and `common/speculative.cpp`.
2. Capture exact per-cycle breakdown (`draft_ms`, `verify_gpu_ms`, `moe_h2d_ms`, `hit_rate`, `unique_misses_per_step`) at **8K, 32K, and 128K occupied contexts**.
3. Use those measured bottlenecks to kick off **Phase 1A (Dynamic Paged KV ↔ MoE Cache)** or **Phase 1B (32K `d2t` DFlash2 head)**—whichever Phase 0 proves has the largest `ms/step` win.
