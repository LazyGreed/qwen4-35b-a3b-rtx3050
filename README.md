# Qwen4-35B-A3B-Cyber on RTX 3050 6 GB

Serving a `30.63 GiB` sparse MoE at `131,072` context on a `5,826 MiB` VRAM laptop is a **data-movement problem**, not a GPU FLOPs problem. This repository documents hardware-specific inference research on one machine using a stripped, `sm_86` + `AVX-VNNI` fork of [`GodGMN/tintero`](https://github.com/GodGMN/tintero) (`engines/tintero/`).

[Architecture & Roofline](docs/architecture.md) · [Evidence Ledger](docs/benchmarking.md) · [Reproduce](docs/reproduce.md)

## Frozen Contract & Hardware

| Dimension | Specification |
|---|---|
| **GPU** | `NVIDIA GeForce RTX 3050 Laptop 6 GB` (`sm_86`, `5,826 MiB` usable VRAM, `192 GB/s` GDDR6, PCIe 4.0 ×8 = `12.74 GB/s` H2D) |
| **CPU / RAM** | `Intel Core i5-12450HX` (`8C/12T`, `AVX2`, `FMA`, `AVX-VNNI` `32.1 GB/s`), `19.2 GiB DDR5` (`zram0`) |
| **Storage** | `nvme0n1` Micron QLC (`/nixcord/data`, `0.43 GB/s` QD1 / `0.75 GB/s` QD3 `O_DIRECT`), `nvme1n1` Samsung PM9A1 TLC (`/`) |
| **Exclusive Model** | [`sergiogmn/Qwen4-35B-A3B-Cyber-GGUF`](https://huggingface.co/sergiogmn/Qwen4-35B-A3B-Cyber-GGUF) (rev `2632aa1e9d49e6f005868d53ce26115cf102750d`) |
| **Primary / Fallback** | `Q4_K_M` (`30.63 GiB`, SHA-256 `ec9f7bb8...6d4a`) / `IQ4_XS` (`29.70 GiB`, SHA-256 `c387a3c7...6dbf`) |
| **Context / Gen** | `131,072` context, `16,384` max generation (`llama.cpp` + `256K` retired; preserved in [ledger](docs/benchmarking.md)) |

## Headline Results (Two-Track Discipline)

Exact (`COLD_CAP=0`, unpruned `k=8`) and Approximate (`COLD_CAP=4`, middle layers `[6..34)` at `COLD_MID_CAP=3` with L2-RMS renormalization) are tracked separately across all receipts.

### Matched 5-Trial Medians (`HOST_CACHE_MIB=8192`, `warmup=1, trials=5`)

| Workload | Exact Baseline (`CAP=0`) | Approx Default (`P5–P7`) | Speedup | P11+P12 Strict 5-Trial (`AST`/`DAG`) |
|---|---:|---:|---:|---|
| `VERBATIM_EDIT` | 12.92 tok/s | 40.78 tok/s | 3.16x | **43.67 tok/s** (`5/5` AST, P12 copy-draft record) |
| `REASONING_4K` | 14.51 tok/s | **38.61 tok/s** | 2.66x | 34.67 tok/s (`5/5` strict DAG `14` + `8` paths) |
| `RUST_1K` | 13.07 tok/s | **37.97 tok/s** | 2.91x | 36.28 tok/s (`max_tokens` bumped to `2048` post-audit) |
| `SUSTAINED_2K` | 11.96 tok/s | 31.42 tok/s | 2.63x | **31.52 tok/s** (`5/5`) |
| `CODE_EDIT_1K` | 12.16 tok/s | **30.34 tok/s** | 2.50x | 29.90 tok/s (`max_tokens` bumped to `2048` post-audit) |
| `AGENTIC_REAL` | 11.51 tok/s | **30.06 tok/s** | 2.61x | 28.86 tok/s (`e2e 20.62`, `5/5` tool+AST) |
| `TOOL_CALLING` | 8.55 tok/s | 28.01 tok/s | 3.28x | **28.09 tok/s** (`5/5`) |

### Key Verified Milestones

- **Lossless Exact Breakthrough (P13 — Concurrent CPU-RAM + GPU-PCIe MoE Split):** Splitting `80%` of single-token RAM-resident misses to 12-thread AVX-VNNI while PCIe DMA uploads shared/hot/disk misses lifts Exact (`COLD_CAP=0`, `8G RAM`) from **`10.40 -> 17.77 tok/s` (`+70.9%`)**, cutting PCIe traffic **`5.1x`** (`260.7 -> 51.0 MiB/tok`) with zero approximation ([`p13_cpu_gpu_split_sweep.json`](benchmarks/p13_cpu_gpu_split_sweep.json)).
- **Exact `128K` Contract Multi-Needle:** `114,699` prompt tokens (`114,688 + 16,384 = 131,072`) of non-repetitive 10-domain filler with 3 vault keys (`10% / 50% / 90%` depth) passed **`3/3` needles** at **`21.38 tok/s`** decode (`TTFT 675.99s`, `5,563 MiB` VRAM, zero OOM; [`cyber_q4km_128k_exact_p11_p12.json`](benchmarks/cyber_q4km_128k_exact_p11_p12.json)).
- **Quality & Perplexity:** `9/10` `--no-thinking` quality gate (`tool/weather_paris PASS`, `6/6` needle PASS) on both Exact (`PPL 1.441`) and Approx (`PPL 1.518`; [`quality_p56_midcap3_kvgpu4.json`](benchmarks/quality_p56_midcap3_kvgpu4.json)).
- **Falsified Hypotheses Preserved:** `HOST_CACHE_MIB=10240` boosted cold 1-workload runs (`+45.9%`) but triggered `945 MiB` `VmSwap` on sustained 5-trial suites (reverted to `8192 MiB`); lower RAM/VRAM caps, `BYPASS_VERIFY=1`, `DFlash2 Q4_0`, uniform `COLD_CAP=3`, and L3-tuned CPU row-tiling (`P14`) all regressed on silicon ([full ledger](docs/architecture.md#6-falsified-hypotheses)).

## Quick Start

```bash
./scripts/build.sh                          # Build stripped sm_86 + AVX-VNNI tintero
./scripts/download.sh Q4_K_M                # Fetch pinned Q4_K_M + DFlash2 Q8_0
./scripts/launch.sh q4km-dflash2            # Approx default (or q4km-lossless for Exact+P13)
python3 scripts/bench_workloads.py          # Strict 7-workload suite (rustc, AST, DAG, split SSD)
```
