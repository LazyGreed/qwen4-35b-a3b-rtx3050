# Reproduction Guide

Target hardware: `RTX 3050 Laptop 6 GB` (`sm_86`, `5,826 MiB` usable VRAM), `Intel Core i5-12450HX` (`AVX-VNNI`, `12` threads), `19.2 GiB DDR5`, NVMe, CUDA `13.5`.

## 1. Build & Download

```bash
./scripts/build.sh                  # Compiles engines/tintero/build/tintero (sm_86 + AVX-VNNI)
./scripts/download.sh Q4_K_M        # Primary 30.63 GiB GGUF + DFlash2 Q8_0 (rev 2632aa1e...)
# ./scripts/download.sh IQ4_XS      # Optional 29.70 GiB fallback
```

## 2. Launch Profiles (`131,072` Context, `16,384` Max Gen)

| Profile | Command | Description |
|---|---|---|
| **Approx Default** | `./scripts/launch.sh q4km-dflash2` | `Q4_K_M` + DFlash2 `Q8_0`, `COLD_CAP=4`, `COLD_MID_CAP=3 [6..34)`, `KV_GPU_LAYERS=4`, `PROTECT_AHEAD=8`, `COST_DRAFT=1`, `COPY_DRAFT=1`, `HOST_CACHE_MIB=8192` |
| **Exact Lossless** | `./scripts/launch.sh q4km-lossless` | Unpruned `k=8` (`COLD_CAP=0`) + **P13** (`CPU_MOE=1`, `CPU_SPLIT_PCT=80`), `HOST_CACHE_MIB=8192` |
| **No Speculation** | `./scripts/launch.sh q4km-base` | Unpruned `k=8`, `M=1`, no drafter |
| **IQ4_XS Fallback** | `./scripts/launch.sh iq4xs-dflash2` | `IQ4_XS` with Approx default settings |

Optional prefix caching (faster multi-turn/repeated prompts, `~128 MiB` VRAM):
```bash
TINTERO_QWEN4_PREFIX=1 ./scripts/launch.sh q4km-dflash2
```

## 3. Benchmarks & Quality Gates

```bash
# Strict 7-workload suite (rustc, Python AST, DAG 14+8, split prefill/decode SSD I/O)
.venv/bin/python scripts/bench_workloads.py --url http://127.0.0.1:8080 --trials 5 --warmup-trials 1

# Tokenizer-exact 114,688-token 3-needle diverse-filler 128K test
.venv/bin/python scripts/bench_128k_exact.py --url http://127.0.0.1:8080 --prompt-tokens 114688 --max-tokens 256

# 10-case quality + native logprobs perplexity gate
.venv/bin/python scripts/quality_check.py --url http://127.0.0.1:8080 --no-thinking
```
