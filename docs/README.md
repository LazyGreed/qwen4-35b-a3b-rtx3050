# 📚 Documentation Hub

New here? Follow this reading path from top to bottom—every guide explains *why* each optimization matters in plain English before diving into code and measurements.

```mermaid
flowchart TD
    A["1. Root README.md\nQuick Start, 256K Architecture & Speed Chart"] --> B["2. benchmarking.md\nHow We Measure Speed, VRAM, Swap & Quality"]
    B --> C["3. g02-memory-pressure.md\n20 GB RAM, ZRAM & Page-Cache Behavior"]
    C --> D["4. qwen4-port.md\nVendored llama.cpp & Kinetic CUDA Engine Status"]
    D --> E["5. Deep-Dive Research\nCompact Formats, Looped T=3, Mubit & Strata"]
```

## Guide Index

| Document | Audience | What You'll Learn |
| :--- | :--- | :--- |
| **[../README.md](../README.md)** | Everyone | 3-step setup, visual 6 GB VRAM memory map, `25.07 tok/s` 256K leaderboard, profiles |
| **[benchmarking.md](benchmarking.md)** | Everyone | How to run reproducible speed (`ab_256k.py`, `bench_dflash2.py`) and quality (`bench_suite.py`, `eval_lcb_v6.py`) evals against `official-baselines.json` |
| **[g02-memory-pressure.md](g02-memory-pressure.md)** | Systems / Linux | How 20 GB RAM + ZRAM + NVMe page cache behave under 35B MoE + lazy engram loads |
| **[qwen4-port.md](qwen4-port.md)** | Engine Devs | Vendored `llama.cpp` patches (`speculative.cpp`, `ggml-backend.cpp`) & Kinetic Rust/CUDA `q4_0` KV + `O_DIRECT` engram status |
| **[loop-integration.md](loop-integration.md)** | Engine Devs | Looped Qwen4 (`T=3`) architecture, exact-match verification, and split-scoped scratch buffer fix |
| **[research-compact-formats.md](research-compact-formats.md)** | Quantization | Sub-4-bit MoE formats, GSQ-RCO vs Unsloth Dynamic, and bit-width vs quality tradeoffs |
| **[lookatmyquant-qwen4.md](lookatmyquant-qwen4.md)** | Quantization | Per-tensor quantization analysis of Qwen4-35B-A3B |
| **[research-qwen4-looped-mubit.md](research-qwen4-looped-mubit.md)** | Research | Analysis of Looped Qwen4 adapters and MubitLabs 512-fact sparse n-gram memory patches (and why Mubit doesn't affect speed) |
| **[strata-techniques.md](strata-techniques.md)** | Engine Devs | MoE caching, prefetching, and hybrid CPU+GPU scheduling techniques |
