# Evidence Ledger

All active measurements target [`sergiogmn/Qwen4-35B-A3B-Cyber-GGUF`](https://huggingface.co/sergiogmn/Qwen4-35B-A3B-Cyber-GGUF) (`Q4_K_M`, rev `2632aa1e9d49e6f005868d53ce26115cf102750d`) at `131,072` context on `tintero`. Historical `llama.cpp` + `256K` records are preserved in the archive section below and never mixed into active headlines.

## Measurement Contract

- **Decode TPS:** `completion_tokens / (total_s - ttft_s)` using server-reported `usage.completion_tokens` (missing/invalid usage raises a hard error; no chunk-count fallback).
- **End-to-End TPS (`e2e_tps`):** `completion_tokens / total_s` including prompt prefill and Turn-2 prefill (`AGENTIC_REAL`).
- **SSD I/O Split:** `/proc/<pid>/io` `read_bytes` sampled at request start, first token arrival (`prefill_ssd_mb`), and completion (`decode_ssd_mb`).
- **Strict Validators (`scripts/bench_workloads.py`):** `rustc --edition 2021 --test` on `RUST_1K`; Python `ast.parse` on `CODE_EDIT_1K`, `VERBATIM_EDIT`, and `AGENTIC_REAL`; exact DAG `(a) shortest=14 (0->1->3->4->5)` + `(b) 8 distinct paths` on `REASONING_4K`.

## 1. Matched 5-Trial Suites (`warmup=1, trials=5`)

### Clean `HOST_CACHE_MIB=8192` Baseline vs. `P5+P6+P7`

Sources: [`cyber_q4km_lossless_5trial.json`](../benchmarks/cyber_q4km_lossless_5trial.json) (Exact `CAP=0`, `35/35 PASS`) · [`cyber_q4km_p7_5trial.json`](../benchmarks/cyber_q4km_p7_5trial.json) (Approx `P5–P7`).

| Workload | Exact (`CAP=0`) | Approx (`P5–P7`) | Speedup | Approx Pass |
|---|---:|---:|---:|---:|
| `RUST_1K` | 13.07 tok/s | **37.97 tok/s** | 2.91x | 5/5 |
| `CODE_EDIT_1K` | 12.16 tok/s | **30.34 tok/s** | 2.50x | 3/5 |
| `VERBATIM_EDIT` | 12.92 tok/s | **40.78 tok/s** | 3.16x | 5/5 |
| `SUSTAINED_2K` | 11.96 tok/s | **31.42 tok/s** | 2.63x | 5/5 |
| `AGENTIC_REAL` | 11.51 tok/s | **30.06 tok/s** | 2.61x | 5/5 |
| `REASONING_4K` | 14.51 tok/s | **38.61 tok/s** | 2.66x | 5/5 |
| `TOOL_CALLING` | 8.55 tok/s | **28.01 tok/s** | 3.28x | 5/5 |

### Strict Section-6 5-Trial Audit (`P11+P12`, `HOST_CACHE_MIB=10240`)

Sources: [`cyber_q4km_p11_p12_strict_5trial.json`](../benchmarks/cyber_q4km_p11_p12_strict_5trial.json) · [`cyber_q4km_exact_10g_strict_5trial.json`](../benchmarks/cyber_q4km_exact_10g_strict_5trial.json).

| Workload | Approx Decode (E2E) | Exact Decode (E2E) | Prefill + Decode SSD (Approx) | Strict Pass (Approx / Exact) |
|---|---:|---:|---:|---|
| `VERBATIM_EDIT` | **43.67** (29.46) | 13.49 (11.65) | `3,168 + 795 MB` | 5/5 / 5/5 (AST) |
| `REASONING_4K` | **34.67** (33.90) | 11.75 (11.62) | `1,718 + 1,734 MB` | 5/5 / 5/5 (DAG `14`+`8`) |
| `SUSTAINED_2K` | **31.52** (30.62) | 6.32 (6.25)* | `1,720 + 2,112 MB` | 5/5 / 5/5 |
| `AGENTIC_REAL` | **28.86** (20.62) | 11.18 (9.30) | `6,311 + 1,330 MB` | 5/5 / 5/5 (tool+AST) |
| `TOOL_CALLING` | **28.09** (9.69) | 8.03 (5.13) | `3,369 + 371 MB` | 5/5 / 5/5 |
| `RUST_1K` | 36.28 (34.33) | 12.79 (12.46) | `1,095 + 895 MB` | 0/5 / 0/5 (`1024`-tok cap truncated fence) |
| `CODE_EDIT_1K` | 29.90 (27.46) | 12.15 (11.73) | `2,781 + 1,656 MB` | 0/5 / 0/5 (`1024`-tok cap truncated fence) |

*\*Exact `SUSTAINED_2K` hit `947 MiB` `VmSwap` under `HOST_CACHE_MIB=10240`; default reverted to `8192 MiB`. `RUST_1K` and `CODE_EDIT_1K` `max_tokens` bumped to `2048` post-audit.*

## 2. Long-Context & Quality Receipts

| Receipt | Prompt / Gen Tokens | Decode TPS | TTFT | SSD Read | VRAM / Swap | Verification |
|---|---:|---:|---:|---:|---:|---|
| [`cyber_q4km_128k_exact_p11_p12.json`](../benchmarks/cyber_q4km_128k_exact_p11_p12.json) | `114,699` / `64` (10-domain filler) | **21.38 tok/s** | `675.99s` | `472,020 + 803 MB` | `5,563 MiB` / `945 MiB` | **`3/3` needles PASS** (`10%/50%/90%`) |
| [`cyber_q4km_128k_p56_kvgpu4.json`](../benchmarks/cyber_q4km_128k_p56_kvgpu4.json) | `92.6K` occupied | **23.82 tok/s** | `461.0s` | — | `5,607 MiB` / `0` OOM | `needle_pass=True` (`+36.3%` vs `KV_GPU=0`) |
| [`cyber_q4km_128k_verified.json`](../benchmarks/cyber_q4km_128k_verified.json) | `100,396` / `4,263` (`104.7K` total) | 17.48 tok/s | `413.47s` | — | `10.4G` RAM | `needle_pass=True` (`KV_HOST=1`) |
| [`quality_lossless_baseline.json`](../benchmarks/quality_lossless_baseline.json) | Exact `CAP=0` (`--no-thinking`) | 5.77 tok/s | — | — | — | **9/10 PASS**, `PPL 1.441` (64 greedy tok) |
| [`quality_p56_midcap3_kvgpu4.json`](../benchmarks/quality_p56_midcap3_kvgpu4.json) | Approx `CAP=4, MID=3` (`--no-thinking`) | 8.56 tok/s | — | — | — | **9/10 PASS** (`tool/weather_paris PASS`, `6/6` needle), `PPL 1.518` |

## 3. Targeted Sweeps (P13, P14, Exp #3)

- **P13 CPU+GPU MoE Split (`8G RAM`, `RUST` 192-tok greedy, [`p13_cpu_gpu_split_sweep.json`](../benchmarks/p13_cpu_gpu_split_sweep.json)):**
  - Exact (`CAP=0`): `GPU_0` `10.40` -> `SPLIT_35` `12.16` -> `SPLIT_50` `14.76` -> `SPLIT_65` `15.16` -> **`SPLIT_80` `17.77 tok/s` (`+70.9%`, `37.4%` VRAM hit, `51.0 MiB/tok` PCIe)**.
  - Approx (`P5–P12`): `GPU_0` `30.76` > `SPLIT_50` `28.26 tok/s` (`CPU_MOE=0` retained for Approx).
- **Exp #3 2D RAM × VRAM Sweep ([`exp3_ram_vram_sweep.json`](../benchmarks/exp3_ram_vram_sweep.json)):**
  - Exact (`CAP=0`, cold 1-workload): `6G` `9.63` -> `8G` `12.95` -> `10G` `18.89` (`0 MiB` swap on single workload) -> `12G` `18.91` (`195.7 MiB` swap).
  - Approx: `4G` `22.02` -> `6G` `27.14` -> `8G` `31.26` -> `10G` `32.09` -> `12G` `31.54`; `VRAM_RES=1024M` dropped to `23.97`.
- **P8 Prefix Caching Smoke ([`cyber_q4km_p78_smoke.json`](../benchmarks/cyber_q4km_p78_smoke.json)):** `TOOL_CALLING` TTFT `5.80s -> 0.132s` (`43.9x`), E2E `6.96 -> 25.20 tok/s`, SSD `5,226 -> 103.5 MB`; `VERBATIM_EDIT` TTFT `5.60s -> 0.004s` (`1,400x`), E2E `+70%`.

## 4. Historical Archive (Retired `llama.cpp` + `256K` Track)

Preserved for provenance from pre-pivot baseline `6a513d8` (`Slim2` / `UD-IQ1_M` / `llama.cpp`); not comparable to `Cyber-Q4_K_M` on `tintero`.

- **Archived integrity suite ([`p0_p1_p4_verified.json`](../benchmarks/p0_p1_p4_verified.json), `7b88bfd`):** MTP/Rust `59.89` warm median (`5/5`, `5,581 MiB` VRAM); DFlash2/edit `53.78` warm median (`2/5`); `32K` continuous MTP soak `49.495 tok/s` (`32,768` tok / `663.07s`, `49.45 -> 49.79` across `16K` spill, `0` thermal throttle, swap `199 -> 1,344 MiB`).
- **Pre-fix occupied-context sweep ([`occupied_context_sweep.json`](../benchmarks/occupied_context_sweep.json), `Slim2 + DF2 Q4_0`, `256K` configured):** `16K` `44.76`, `32K` `45.64`, `64K` `39.70`, `128K` `37.63` (excerpt incomplete), `192K` `34.22` (needle FAIL prior to overflow-mask fix `a233df2`).

![Archived llama.cpp occupied-context sweep](assets/occupied-context.svg)
