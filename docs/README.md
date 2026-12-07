# 📚 Documentation Hub

New here? Follow this reading path from top to bottom—every guide explains *why* each optimization matters in plain English before diving into code and measurements.

![Documentation Reading Path](assets/docs-map.svg)

## Guide Index

| Document | Audience | What You'll Learn |
| :--- | :--- | :--- |
| **[../README.md](../README.md)** | Everyone | 3-step setup, visual 6 GB VRAM memory map, `50.85 tok/s` 128K & `30.85 tok/s` 256K leaderboards, profiles |
| **[benchmarking.md](benchmarking.md)** | Everyone | How to run reproducible speed (`bench_128k_max.py`, `bench_iq2s_combo.py`, `bench_strata_256k.py`, `ab_256k.py`) and quality (`bench_suite.py`, `eval_lcb_v6.py`) evals against `official-baselines.json` |
| **[g02-memory-pressure.md](g02-memory-pressure.md)** | Systems / Linux | How 20 GB RAM + ZRAM + NVMe page cache behave under 35B MoE + lazy engram loads |
| **[qwen4-port.md](qwen4-port.md)** | Engine Devs | Vendored `llama.cpp` patches (`speculative.cpp`, `ggml-backend.cpp`) & Kinetic Rust/CUDA `q4_0` KV + `O_DIRECT` engram status |
| **[loop-integration.md](loop-integration.md)** | Engine Devs | Looped Qwen4 (`T=3`) architecture, exact-match verification, and split-scoped scratch buffer fix |
| **[research-compact-formats.md](research-compact-formats.md)** | Quantization | Sub-4-bit MoE formats, GSQ-RCO vs Unsloth Dynamic, and bit-width vs quality tradeoffs |
| **[lookatmyquant-qwen4.md](lookatmyquant-qwen4.md)** | Quantization | Per-tensor quantization analysis of Qwen4-35B-A3B |
| **[research-qwen4-looped-mubit.md](research-qwen4-looped-mubit.md)** | Research | Analysis of Looped Qwen4 adapters and MubitLabs 512-fact sparse n-gram memory patches (and why Mubit doesn't affect speed) |
| **[strata-techniques.md](strata-techniques.md)** | Engine Devs | MoE caching, prefetching, and hybrid CPU+GPU scheduling techniques |
| **[project-centurion-roadmap.md](project-centurion-roadmap.md)** | Engine Devs | **Project Centurion:** Phased engineering roadmap from `52.44 tok/s` toward `100+ TPS` on RTX 3050 6 GB |
