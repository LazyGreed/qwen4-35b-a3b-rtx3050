# Reproduction Guide

Everything below targets an `sm_86` 6 GB NVIDIA GPU + `AVX-VNNI` x86-64 Linux host (`CUDA 13.5`, `CMake`, `Ninja`, Python 3.12+).

## 1. Build & Download

```bash
./scripts/build.sh                # Builds stripped tintero CUDA sm_86 + AVX-VNNI engine
./scripts/download.sh Q4_K_M      # Fetches Qwen4-35B-A3B-Cyber Q4_K_M (30.63 GiB) + DFlash2 Q8_0
# ./scripts/download.sh IQ4_XS    # Optional 29.70 GiB fallback
```

For full PM9A1 TLC NVMe throughput (`4.55 GB/s` QD6 `O_DIRECT` vs `0.90 GB/s` QLC), place `Qwen4-35B-A3B-Cyber-Q4_K_M.gguf` (+ `tokenizer/`) on the fast TLC NVMe at `/home/k/.cache/qwen4/models/Cyber-Q4_K_M/`; `scripts/launch.sh` auto-detects and prefers it.

## 2. Launch Profiles (`131,072` Context, `16,384` Max Gen)

```bash
# Default Approx profile (COLD_CAP=4, MID=3 [6..34), KV_GPU=4, HOST_CACHE=8192 MiB)
./scripts/launch.sh q4km-dflash2

# Exact 100% unpruned k=8 (COLD_CAP=0, CPU_MOE=1, SPLIT_70, 4P+4E ColdMoeWorkerPool)
./scripts/launch.sh q4km-lossless

# Pure base without DFlash2 speculation
./scripts/launch.sh q4km-base
```

The server exposes OpenAI-compatible (`/v1/chat/completions`, `/v1/responses`) and Anthropic (`/v1/messages`) endpoints on `http://127.0.0.1:8080`.

## 3. Benchmarks & Quality Gates

```bash
# Strict 7-workload suite (rustc, Python AST, DAG 14+8, split prefill/decode SSD I/O)
.venv/bin/python scripts/bench_workloads.py --trials 5 --warmup-trials 1 --out benchmarks/run.json

# Tokenizer-exact 114,688-token 3-needle diverse-filler 128K test
.venv/bin/python scripts/bench_128k_exact.py --out benchmarks/128k_run.json

# 10-case quality + native logprobs perplexity gate
.venv/bin/python scripts/quality_gate.py --out benchmarks/quality_run.json
```
