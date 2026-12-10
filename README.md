# Qwen4-35B-A3B-Cyber on RTX 3050 6 GB

Serving a `30.63 GiB` sparse MoE at `131,072` context on a `5,826 MiB` VRAM laptop is a **data-movement problem**, not a GPU FLOPs problem. This repository documents hardware-specific inference research on one machine using a stripped, `sm_86` + `AVX-VNNI` fork of [`GodGMN/tintero`](https://github.com/GodGMN/tintero) (`engines/tintero/`).

[Architecture & Roofline](docs/architecture.md) · [Evidence Ledger](docs/benchmarking.md) · [Reproduce](docs/reproduce.md)

## Frozen Contract & Hardware

| Dimension | Specification |
|---|---|
| **GPU** | `NVIDIA GeForce RTX 3050 Laptop 6 GB` (`sm_86`, `5,826 MiB` usable VRAM, `192 GB/s` GDDR6, PCIe 4.0 ×8 = `12.74 GB/s` H2D) |
| **CPU / RAM** | `Intel Core i5-12450HX` (`4P+4E = 8C/12T`, `AVX2`, `FMA`, `AVX-VNNI` `32.1 GB/s`), `19.2 GiB DDR5` (`zram0`) |
| **Storage** | `nvme1n1` Samsung PM9A1 TLC (`/`, `1.78 / 3.41 / 4.55 GB/s` QD1/3/6 `O_DIRECT`, primary); `nvme0n1` Micron QLC (`/nixcord/data`, `0.68–0.90 GB/s`) |
| **Exclusive Model** | [`sergiogmn/Qwen4-35B-A3B-Cyber-GGUF`](https://huggingface.co/sergiogmn/Qwen4-35B-A3B-Cyber-GGUF) (rev `2632aa1e9d49e6f005868d53ce26115cf102750d`) |
| **Primary / Fallback** | `Q4_K_M` (`30.63 GiB`, SHA-256 `ec9f7bb8...6d4a`) / `IQ4_XS` (`29.70 GiB`, SHA-256 `c387a3c7...6dbf`) |
| **Context / Gen** | `131,072` context, `16,384` max generation (`llama.cpp` + `256K` retired; preserved in [ledger](docs/benchmarking.md)) |

## Headline Results (Two-Track Discipline)

Exact (`COLD_CAP=0`, unpruned `k=8`) and Approximate (`COLD_CAP=4`, middle layers `[6..34)` at `COLD_MID_CAP=3` with L2-RMS renormalization) are tracked strictly separately across all receipts.

### Strict 5-Trial Medians on Samsung PM9A1 (`HOST_CACHE_MIB=8192`, `warmup=1, trials=5`)

| Workload | Exact P15 PM9A1 (`CAP=0`) | Exact P18 PM9A1 (`P16+P17+P18`) | Approx P18 PM9A1 (`CAP=4/3`) | Exact Gain vs P15 |
|---|---:|---:|---:|---:|
| `REASONING_4K` | 16.67 tok/s (`5/5`) | **19.44 tok/s** (`5/5`, peak `20.02`) | **33.35 tok/s** (`5/5`, peak `34.14`) | **+16.6%** |
| `VERBATIM_EDIT` | 12.78 tok/s (`5/5`) | **16.04 tok/s** (`5/5`) | **41.71 tok/s** (`5/5`) | **+25.5%** |
| `RUST_1K` | 14.05 tok/s (`0/5`*) | **16.70 tok/s** (`0/5`*) | 32.68 tok/s (`0/5`*) | **+18.9%** |
| `TOOL_CALLING` | 15.26 tok/s (`5/5`) | **16.43 tok/s** (`5/5`) | 28.34 tok/s (`5/5`) | **+7.7%** |
| `SUSTAINED_2K` | 13.88 tok/s (`5/5`) | **15.87 tok/s** (`5/5`) | 28.92 tok/s (`5/5`) | **+14.3%** |
| `CODE_EDIT_1K` | 12.06 tok/s (`0/5`*) | **13.91 tok/s** (`0/5`*) | **29.99 tok/s** (`0/5`*) | **+15.3%** |
| `AGENTIC_REAL` | 10.95 tok/s (`5/5`) | **12.87 tok/s** (`5/5`) | 27.34 tok/s (`5/5`) | **+17.5%** |

*\*`RUST_1K` / `CODE_EDIT_1K` spend ~2,000 tokens in `<think>...</think>` at `max_tokens=2048` before emitting the code block.*

### Key Verified Milestones

- **P15–P18 Exact (`COLD_CAP=0`) Breakthrough:** Flattened `O_DIRECT` PM9A1 reads (`P15`), async CPU-RAM || GPU-Miss overlap (`P16`), persistent `4P+4E` `ColdMoeWorkerPool` + zero-barrier Phase 1->2 `AVX-VNNI` (`P17`), and zero-alloc `get_ram_ptr_touch` (`P18`) lifted single-prompt Exact from `10.40` -> **`25.82 tok/s` (`2.48x`)** and strict 5-trial Exact `REASONING_4K` to **`19.44 tok/s`**.
- **6 GB Silicon Roofline:** Usable VRAM holds `21` experts/layer (`8.2%` of MoE). Zero-overhead hardware floor on `Q4_K_M` is **`~133 tok/s`** (`57 MiB/tok` PCIe `4.5 ms` + `3.8 MB/tok` SSD `0.8 ms` + `2.91 GiB` dense `2.2 ms`). Widening `M > 8` (`P19` 63-token copy-verify) thrashes the `21`-slot cache (`40.52 -> 29.49 tok/s`) and was reverted.
- **Exact `128K` Needle Gate (`114,699` tok, 10-domain filler):** **`21.38 tok/s`** decode, **`3/3` needles PASS** (`10%/50%/90%`), `5,563 MiB` VRAM ([receipt](benchmarks/cyber_q4km_128k_exact_p11_p12.json)).
- **Quality Gate (10-case + PPL):** Both Exact (`CAP=0`, `PPL 1.441`) and Approx (`CAP=4, MID=3`, `PPL 1.518`) score **`9/10` PASS** (`6/6` needle, `tool/weather_paris` PASS).

## Quick Start

```bash
./scripts/build.sh
./scripts/download.sh Q4_K_M
./scripts/launch.sh q4km-dflash2   # Approx default (~28–41 tok/s, auto-prefers PM9A1)
./scripts/launch.sh q4km-lossless  # Exact 100% unpruned k=8 (13–19.4 tok/s 5-trial, 25.8 single-prompt)
```
