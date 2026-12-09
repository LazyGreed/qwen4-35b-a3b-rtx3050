# Qwen4-35B-A3B-Cyber on RTX 3050 6 GB

**Hardware-specific inference research on one machine:** `NVIDIA GeForce RTX 3050 Laptop 6 GB` (`sm_86`, `5,826 MiB` usable VRAM), `Intel Core i5-12450HX` (`AVX2` + `AVX-VNNI`, `12` threads), `19.2 GiB DDR5`, `NVMe` (`nvme0n1` + `nvme1n1`).

[Research report](docs/architecture.md) · [Historical evidence ledger](docs/benchmarking.md) · [Reproduction guide](docs/reproduce.md)

## Active Target & Frozen Contract

- **Exclusive Model:** [`sergiogmn/Qwen4-35B-A3B-Cyber-GGUF`](https://huggingface.co/sergiogmn/Qwen4-35B-A3B-Cyber-GGUF) (pinned revision `2632aa1e9d49e6f005868d53ce26115cf102750d`)
  - **Primary:** `Qwen4-35B-A3B-Cyber-Q4_K_M.gguf` (`32,891,809,632 B` / `30.63 GiB`, SHA-256 `ec9f7bb8f191c4e89771199f17a8f32d0472d8fcd2707f4c9daffeab073e6d4a`)
  - **Fallback:** `Qwen4-35B-A3B-Cyber-IQ4_XS.gguf` (`31,885,045,600 B` / `29.70 GiB`, SHA-256 `c387a3c7382bc1f7ab3b9e4fe8e5fd7bb41a83fd3288b8ed4115927f50776dbf`)
- **Frozen Context & Generation:** `131,072` context (`-c 131072`), `16,384` max generation (`256K` optimization retired).
- **Engine Pivot (`engines/tintero/`):** Forked and stripped [`GodGMN/tintero`](https://github.com/GodGMN/tintero) (`qwen4-native` CUDA, `sm_86` + `AVX-VNNI`, HIP/Metal/tests stripped), replacing `llama.cpp` (`43` graph splits, CPU-mediated MoE cache syncs) with:
  - Elastic CUDA VMM (`ElasticBuf`) dynamically balancing KV cache and VRAM expert cache pool
  - Tier-2 pinned `HostExpertStore` + `O_DIRECT` parallel NVMe cold tail (`-mavx2 -mfma -mavxvnni`)
  - GPU-side `d_row_of` lookup, double-buffered cold-miss bypass, and split hit/miss overlap
  - Native `DFlash2` / `MTP` speculative decoding + 4-bit QSA KV (`TINTERO_QWEN4_KV=q4_0`)

## Quick Start

```bash
# 1. Build stripped sm_86 native engine
./scripts/build.sh

# 2. Download Qwen4-35B-A3B-Cyber Q4_K_M (pinned) + DFlash2 drafter
./scripts/download.sh Q4_K_M

# 3. Serve OpenAI-compatible HTTP API (http://127.0.0.1:8080/v1, 131K ctx)
./scripts/launch.sh q4km-dflash2

# 4. Run frozen-contract occupied-context & quality suite (8K..112K+16K)
python3 scripts/bench_cyber_occ.py --url http://127.0.0.1:8080
```

## Historical Findings (Retired `llama.cpp` + `256K` Track)

Prior `llama.cpp` `Slim2` / `UD-IQ1_M` / `256K` experiments, `p0_p1_p4_verified.json`, and `occupied_context_sweep.json` are preserved verbatim in [`docs/benchmarking.md`](docs/benchmarking.md) and [`benchmarks/`](benchmarks/).

## Verified `Cyber-Q4_K_M` + `tintero` Findings (RTX 3050 6 GB)

- **`HOST_EMBD=1` (`token_embd.weight` on host, ~500 MiB VRAM freed -> `834` `VramPool` expert slots) + `DFlash2 Q8_0` + `COLD_CAP=4`:**
  - `256`-token code edit: **42.04 tok/s** (up from **24.56 tok/s** without `HOST_EMBD=1`, **11.3 tok/s** `q4km-base` `M=1`, **7.3 tok/s** stock `k=8`).
  - `1024`-token 5-trial edit (`bench_cyber_occ.py`): **19.10 tok/s** median (`14.29–20.75 tok/s`, `TTFT=2.77–3.29s`).
  - `quality_check.py`: **9/10** with `--no-thinking`, **10/10** (`100%`) with thinking enabled (`coding`, `math`, `tool`, `structured`, `6/6` needle `1024/4096`).
- **Standardized workload smoke (`scripts/bench_workloads.py`, `--trials 1`):** `RUST_1K` **23.11 tok/s** (`1024 tok`, `ok=True`), `VERBATIM_EDIT` **22.74 tok/s** (`308 tok`, `ok=True`), `TOOL_CALLING` **7.53 tok/s** (`53 tok`, `ok=True`).
- **`TINTERO_QWEN4_KV_HOST=1` (`cudaHostAllocMapped` Q4_0 KV):**
  - Default GPU elastic VMM KV hit `out of VRAM growing elastic KV cache` at **65,536** tokens (`VramPool` `min_rows = n_experts + bypass = 460 MiB` floor).
  - With `KV_HOST=1` + `HOST_CACHE_MIB=8192`: **`96K` (`85,767` prompt tokens)** passed at **8.5 tok/s** (`CYBER-96K-ECHO` exact match, `5,559 MiB` VRAM, `0 kB` swap).
  - With `KV_HOST=1` + `HOST_CACHE_MIB=8192`: **`128K` (`100,396` prompt + `4,263` completion = `104,659` total tokens)** passed at **17.48 tok/s** sustained (`TTFT=413.47s`, `needle_pass=True`: `KEY_112K_16K=CYBER-128K-FOXTROT`, peak `10.4G` RAM / `1.1G` swap; [`benchmarks/cyber_q4km_128k_verified.json`](benchmarks/cyber_q4km_128k_verified.json)).
- **`DRAFT_N` × `COLD_CAP` Pareto Ablation (`KV_HOST=1`, `HOST_EMBD=1`, warm `HOST_CACHE_MIB=10240`, `temp=0`, [`benchmarks/cyber_q4km_draft_n_ablation.json`](benchmarks/cyber_q4km_draft_n_ablation.json)):**
  - `DRAFT_N=7, COLD_CAP=4` (stock DFlash2): `25.97 tok/s` `EDIT` (256 tok), `18.16 tok/s` `RUST` (512 tok).
  - **`DRAFT_N=3, COLD_CAP=4` (quality-gated winner, now default in `scripts/launch.sh`):** `25.82 tok/s` `EDIT`, **`31.77 tok/s` `RUST` (+74.9%)** — capping draft length to 3 prevents rejected speculative tokens from thrashing the 853-slot VRAM expert cache (`72.4%` vs `55.4%` decode hit, `17.74 GiB` vs `35.21 GiB` PCIe upload).
  - `DRAFT_N=4, COLD_CAP=4`: `25.36 tok/s` `EDIT`, `26.69 tok/s` `RUST`. `DRAFT_N=2, COLD_CAP=4`: `24.10` / `24.12 tok/s`.
  - `DRAFT_N=3, COLD_CAP=3`: `33.44 tok/s` `EDIT`, `27.79 tok/s` `RUST` (rejected by quality gate below).
- **Preserved Negative Results:**
  - `COLD_MASS=0.85`: **10.87 tok/s** `EDIT`, `MATH` failed (`6.08 tok/s`).
  - `DFlash2 Q4_0` (`223 MiB`, `QUANT_Q4_0` added): **35.59 tok/s** (`COLD_CAP=4`), slower than `DFlash2 Q8_0` (`412 MiB`, **41.88–42.05 tok/s**) due to lower draft acceptance and scalar `Q4_0` GEMV.
  - `CPU_MOE=1` (AVX-VNNI `Q4_K x Q8_K`, **32.1 GB/s** standalone): **12.32 tok/s** lossless `k=8` w/ `DFlash2` (+69% vs `7.3` stock), **33.98 tok/s** w/ `COLD_CAP=4` (slower than async GPU overlap **42.05 tok/s** when `COLD_CAP=4`).
  - `COLD_CAP=3` + `DRAFT_N=3`: failed `tool/weather_paris` in `quality_check.py` (**8/10** `--no-thinking`; [`benchmarks/quality_cap3_draft3.json`](benchmarks/quality_cap3_draft3.json)) — rejected in favor of `COLD_CAP=4`.
  - `BYPASS_VERIFY=1` (`M > 1` verify bypass in `gpu_engine.cu`): **31.6 tok/s** (`68.5%` decode hit, `7,842` bypass) and **30.4 tok/s** (`MIN_FREQ=2`, `66.7%` hit) vs **32.1 tok/s** (`72.4%` hit) with `BYPASS_VERIFY=0` — bypassing cold misses prevented newly relevant experts from warming the VRAM cache.

## Priority Roadmap P1–P9 Verified Results (`Cyber-Q4_K_M`, `sm_86`)

All nine priorities from the memory-hierarchy & adaptive-speculation roadmap are implemented, verified, and archived under [`benchmarks/`](benchmarks/):

- **P1 (Benchmark Methodology):** Fixed `AGENTIC_REAL` Turn-2 prefill subtraction + realistic `src/lru.py` edit, added `--warmup-trials 1` excluded from medians, added `e2e_tps` + per-trial VRAM/RAM/SSD `io_read_bytes` (`scripts/bench_workloads.py`).
- **P2 (Unpruned Lossless Baseline + Native `logprobs` PPL):**
  - `q4km-lossless` (`COLD_CAP=0`, `ADAPTIVE_DRAFT=1`, `HOST_CACHE_MIB=8192`): **35/35 PASS** across all 7 workloads ([`benchmarks/cyber_q4km_lossless_5trial.json`](benchmarks/cyber_q4km_lossless_5trial.json)); **9/10** `--no-thinking` quality gate ([`benchmarks/quality_lossless_baseline.json`](benchmarks/quality_lossless_baseline.json)).
  - Native exact `log_softmax` `logprobs` (`INFO logprobs=20` / `LP`) wired in `protocol.cpp` + `serve/server.py`: `perplexity/fixed_text` (64 greedy tok) = **`1.441`** (`COLD_CAP=0`, `5.77 tok/s`), **`1.293`** (`COLD_CAP=4`, `7.54 tok/s`), **`1.518`** (`COLD_CAP=4, COLD_MID_CAP=3 [6..34)`, `8.56 tok/s`).
- **P3 (Portability & `IQ4_XS` Fallback):** Removed hardcoded paths in `scripts/launch.sh`, added `q4km-lossless` profile, portable tokenizer auto-fallback, `iq4xs-dflash2` preflight check, and `HOST_CACHE_MIB=8192` default.
- **P4 (Adaptive DFlash2 Depth `1–7`):** `TINTERO_QWEN4_ADAPTIVE_DRAFT=1` (`1..7`, `streak_full >= 2` ramp-up, immediate backoff on `>= 2` rejections) in `engines/tintero/src/qwen4/protocol.cpp`.
- **P5 (Layer-Wise Cold-Expert Budgets) + P6 (Hybrid GPU-Hot / Host-Cold KV):**
  - `TINTERO_QWEN4_COLD_MID_CAP=3` on middle layers `[6..34)` with outer layers `[2..6)` and `[34..38)` protected at `COLD_CAP=4` **passed `quality_check.py` `9/10` (`tool/weather_paris PASS`, `6/6` needle PASS)** — fixing uniform `COLD_CAP=3`'s tool-calling failure ([`benchmarks/quality_p56_midcap3_kvgpu4.json`](benchmarks/quality_p56_midcap3_kvgpu4.json)).
  - `TINTERO_QWEN4_KV_GPU_LAYERS=4` keeps the first 4/10 attention layers on GPU elastic VMM and 6/10 on host-mapped RAM: boosted `92.6K` occupied-context sustained decode from **`17.48 tok/s`** to **`23.82 tok/s` (`+36.3%`)** with `needle_pass=True` and `5,607 / 6,144 MiB` VRAM (zero OOM; [`benchmarks/cyber_q4km_128k_p56_kvgpu4.json`](benchmarks/cyber_q4km_128k_p56_kvgpu4.json)).
- **P7 (Cross-Layer VRAM Eviction Protection):** Two-pass cyclic Belady lookahead (`TINTERO_QWEN4_PROTECT_AHEAD=8`) in `pick_vram_victim` protects upcoming layers `(L+1..L+8) mod 40` from decode eviction, lifting `RUST_1K` cold warmup `29.48 -> 33.48 tok/s` (`+13.6%`) and steady decode to **`39.19–40.28 tok/s`** ([`benchmarks/cyber_q4km_p7_iso_rust.json`](benchmarks/cyber_q4km_p7_iso_rust.json)).
- **P8 (Prefix Caching & Incremental Prefill):** Opt-in `TINTERO_QWEN4_PREFIX=1` ([`benchmarks/cyber_q4km_p78_smoke.json`](benchmarks/cyber_q4km_p78_smoke.json)): `TOOL_CALLING` TTFT **`5.80s -> 0.132s` (`43.9x`)**, E2E **`6.96 -> 25.20 tok/s` (`3.62x`)**, SSD **`5,226 -> 103.5 MB` (`50.5x`)**; `VERBATIM_EDIT` TTFT **`5.60s -> 0.004s` (`1,400x`)**, E2E **`22.37 -> 37.35 tok/s` (`+70%`)**; `AGENTIC_REAL` TTFT **`6.37s -> 5.20s` (`-1.1s`)** (trades `~128 MiB` VRAM / `~3–4 tok/s` raw decode, so opt-in via `TINTERO_QWEN4_PREFIX=1`).
- **P9 (`sm_86` DFlash2 Kernel Fusion):** Fused `dflash2_k::add_rmsnorm_rows_kernel` (`engines/tintero/src/qwen4/dflash2.cuh`) + single-pass shared-activation `Q8_1` quantization across DFlash2 `wq/wk/wv` and `ffn_gate/ffn_up` (30 fewer kernel launches/draft step; verified `4/4 ok=True`, `RUST_1K` `39.13–40.12 tok/s`, `VERBATIM_EDIT` `38.26–39.72 tok/s` in [`benchmarks/cyber_q4km_p9_smoke.json`](benchmarks/cyber_q4km_p9_smoke.json)).

### Matched 5-Trial Workload Comparison (`warmup=1, trials=5`, `HOST_CACHE_MIB=8192`)

| Workload | Lossless (`CAP=0`) Median | **P5+P6+P7 Default** Median | Speedup | P5+P6+P7 Pass |
|---|---:|---:|---:|---:|
| `RUST_1K` | 13.07 tok/s | **37.97 tok/s** | **2.91x** | 5/5 |
| `CODE_EDIT_1K` | 12.16 tok/s | **30.34 tok/s** | **2.50x** | 3/5 |
| `VERBATIM_EDIT` | 12.92 tok/s | **40.78 tok/s** | **3.16x** | 5/5 |
| `SUSTAINED_2K` | 11.96 tok/s | **31.42 tok/s** | **2.63x** | 5/5 |
| `AGENTIC_REAL` | 11.51 tok/s | **30.06 tok/s** | **2.61x** | 5/5 |
| `REASONING_4K` | 14.51 tok/s | **38.61 tok/s** | **2.66x** | 5/5 |
| `TOOL_CALLING` | 8.55 tok/s | **28.01 tok/s** | **3.28x** | 5/5 |

## P11 + P12, Strict Section-6 Benchmark Audit & Exact `114.7K` Multi-Needle (`c433e52`)

- **P11 (`TINTERO_QWEN4_COST_DRAFT=1`) & P12 (`TINTERO_QWEN4_COPY_DRAFT=1`):** Online EWMA cost-aware draft depth controller (`D* = argmax_D (committed / cycle_ms)`) + `0.00 ms` `5–6`-token suffix-copy drafter with 8-round cooldown on `<2` accepts (100% lossless via `verify+keep` in `engines/tintero/src/qwen4/protocol.cpp`).
- **Strict Section-6 Validators (`scripts/bench_workloads.py`):** Real `rustc --edition 2021 --test` compilation on `RUST_1K`, Python `ast.parse` on code workloads, strict DAG `(a) 14 (0->1->3->4->5)` + `(b) 8` verification on `REASONING_4K`, hard failure on missing `usage.completion_tokens`, and split `prefill_ssd_mb` vs `decode_ssd_mb`.
- **Exact `128K` Contract Multi-Needle (`scripts/bench_128k_exact.py`, [`benchmarks/cyber_q4km_128k_exact_p11_p12.json`](benchmarks/cyber_q4km_128k_exact_p11_p12.json)):**
  - `server_prompt_tokens = 114,699` (`114,688 + 16,384 = 131,072` contract) using completely non-repetitive 10-domain technical filler + 3 distinct vault keys at `10% / 50% / 90%` depth.
  - **`3/3` needles PASS**, **`21.38 tok/s`** decode (`TTFT = 675.99s`), `prefill_ssd = 472,020 MB` vs `decode_ssd = 803.34 MB` (`12.55 MB/tok`), `5,563 / 6,144 MiB` VRAM (zero OOM).
- **Critical Negative Finding — `HOST_CACHE_MIB=10240` Swap-Onset Regression:**
  - Although `HOST_CACHE_MIB=10240` lifted cold single-workload `RUST_1K` by `+45.9%` in the short 2D sweep (`benchmarks/exp3_ram_vram_sweep.json`, `0.0 MiB` swap), full multi-workload 5-trial runs filled host cache + host-mapped 131K KV + OS memory past `19.2 GiB`, triggering **`913–947 MiB` `VmSwap`** (`zram0`) and collapsing Exact `SUSTAINED_2K` from `11.96` to `6.32 tok/s`. Default in `scripts/launch.sh` is reverted to **`8192 MiB`**.
- **Strict 5-Trial Receipts (`HOST_CACHE_MIB=10240`, [`cyber_q4km_p11_p12_strict_5trial.json`](benchmarks/cyber_q4km_p11_p12_strict_5trial.json) & [`cyber_q4km_exact_10g_strict_5trial.json`](benchmarks/cyber_q4km_exact_10g_strict_5trial.json)):**
  - **`VERBATIM_EDIT`:** **`43.67 tok/s`** Approx (`5/5` Python AST PASS — new 5-trial record, `+2.89 tok/s` over P7 via P12 copy-draft) / `13.49 tok/s` Exact (`5/5` AST PASS).
  - **`REASONING_4K`:** **`34.67 tok/s`** Approx (`5/5` strict DAG PASS) / `11.75 tok/s` Exact (`5/5` strict DAG PASS).
  - **`AGENTIC_REAL`:** **`28.86 tok/s`** (`e2e 20.62`, `5/5` tool+AST PASS) / `11.18 tok/s` Exact (`5/5` PASS).
  - **`TOOL_CALLING`:** **`28.09 tok/s`** (`5/5` PASS) / `8.03 tok/s` Exact (`5/5` PASS).
  - **`SUSTAINED_2K`:** **`31.52 tok/s`** (`5/5` PASS) / `6.32 tok/s` Exact (`5/5` PASS, swap-throttled at `947 MiB`).
  - **`RUST_1K` (`36.28` / `12.79`) & `CODE_EDIT_1K` (`29.90` / `12.15`):** `0/5` under strict compile/AST because `max_tokens=1024` truncated outputs before the closing code fence (`max_tokens` subsequently bumped to `2048` in `scripts/bench_workloads.py`).

## P13 — Concurrent Split CPU-RAM + GPU-PCIe MoE Miss Dispatch (100% Lossless)

- **Mechanism (`engines/tintero/src/qwen4/gpu_engine.cu` + `moe_cpu_avx.cpp`):**
  - `TINTERO_QWEN4_CPU_SPLIT_PCT` (`0..100`, default `80` in `q4km-lossless`, `0` in `q4km-dflash2`): concurrently splits decode misses between **GPU PCIe H2D DMA** (multi-token shared / hot / disk-cold experts) and **12-thread AVX-VNNI CPU** (single-token RAM-resident cold experts, skipping `stage_ev` GPU sync when all CPU experts are in RAM), overlapping DDR5 (`32 GB/s`) with PCIe DMA + GPU VRAM-hit compute simultaneously.
  - Switched `moe_cpu_avx.cpp` OpenMP loops from `schedule(static)` to `schedule(guided, 16)` to eliminate Alder Lake P+E core barrier stalls.
- **Measured Sweep (`HOST_CACHE_MIB=8192`, `RUST` 192-tok greedy, [`benchmarks/p13_cpu_gpu_split_sweep.json`](benchmarks/p13_cpu_gpu_split_sweep.json)):**
  - **Approx (`COLD_CAP=4, MID=3`):** `GPU_0` `30.76 tok/s` vs `SPLIT_50` `28.26 tok/s` (kept `CPU_MOE=0` on `q4km-dflash2` since pruned layers have only 1–2 misses/layer where OpenMP wakeup outweighs 1-expert DMA).

| `CPU_SPLIT_PCT` (Exact `CAP=0`, `8G RAM`) | Warm Decode | VRAM Hit | PCIe Upload | TTFT |
|---|---:|---:|---:|---:|
| `0` (GPU only) | 10.40 tok/s | 24.9% | 260.7 MiB/tok | 0.84s |
| `35` | 12.16 tok/s | 30.4% | 165.9 MiB/tok | 0.87s |
| `50` | 14.76 tok/s | 35.9% | 114.1 MiB/tok | 0.85s |
| `65` | 15.16 tok/s | 28.0% | 81.9 MiB/tok | 0.83s |
| **`80` (default in `q4km-lossless`)** | **17.77 tok/s (+70.9%)** | **37.4%** | **51.0 MiB/tok (5.1x less)** | **0.60s** |

## P14 — Skip-Sync on RAM-Only GPU Batches & CPU AVX-VNNI Kernel Ceiling (Preserved Negative)

- **Kept (`engines/tintero/src/qwen4/gpu_engine.cu`):** Skip `cudaEventSynchronize(cache.stage_ev[bank])` when all GPU miss-batch experts are already resident in `HostExpertStore` RAM (`APPROX_GPU_0` cold `22.92 -> 23.38 tok/s`, warm `30.76 -> 30.89 tok/s`, verify `upload` `17.90 -> 17.56 ms/tok`; [`benchmarks/p14_avx_superkernel.json`](benchmarks/p14_avx_superkernel.json)).
- **Preserved Negative (`moe_cpu_avx.cpp` reverted to P13):** Branchless Q4_K scale unpack + 1-reduce/block + fused `gate+up` + row-tiled Phase 3 ran **`1.40x` faster** (`3.290 -> 2.352 ms/layer`, `max_rel = 2.31e-7`) inside L3 cache, but full 40-layer inference (`1.08 GB` footprint >> `12 MB` L3) is strictly DDR5-bandwidth bound and row-tiling degraded DRAM streaming (`upload` `38.89 -> 43.75 ms/tok`, `17.77 -> 15.65 tok/s`). Kept P13's contiguous streaming kernel.
