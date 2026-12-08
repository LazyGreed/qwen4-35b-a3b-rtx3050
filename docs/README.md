# Documentation Hub

Technical guides, benchmark methodology, and engine architecture notes for Qwen4-35B-A3B on RTX 3050 6 GB.

## Guide Index

| Document | Audience | What You'll Learn |
| :--- | :--- | :--- |
| **[../README.md](../README.md)** | Everyone | 3-step setup, 6 GB VRAM memory map, Phase 3A/3B leaderboards (`62.65` `rust_2k` MTP record, `71.69` 256K / `36.42@96K` NVMe spill, calibrated `Heretic-v2` `56.37/70.54` & `PPL 1.843`), profiles |
| **[benchmarking.md](benchmarking.md)** | Everyone | Reproducible speed (`bench_centurion_occupied.py`, `bench_128k_max.py`, `bench_iq2s_combo.py`, `bench_strata_256k.py`) & quality (`bench_suite.py`, `eval_lcb_v6.py`) evals |
| **[g02-memory-pressure.md](g02-memory-pressure.md)** | Systems / Linux | How 20 GB RAM + ZRAM + NVMe page cache behave under 35B MoE + lazy engram loads |
| **[qwen4-port.md](qwen4-port.md)** | Engine Devs | Kinetic Rust/CUDA `qwen4exp` port (`f16`/`q8_0`/`q4_0` KV on CPU & CUDA, engram, QSA) |
| **[loop-integration.md](loop-integration.md)** | Engine Devs | Looped Qwen4 (`T=3` landed, `7/7` exact match), cache-layer layout, and split-scoped scratch fix |
| **[research-compact-formats.md](research-compact-formats.md)** | Quantization | Sub-4-bit MoE formats, GSQ-RCO (`Slim2` / `Heretic-v2`) vs Unsloth Dynamic, and bit-width vs quality tradeoffs |
| **[lookatmyquant-qwen4.md](lookatmyquant-qwen4.md)** | Quantization | Per-tensor quantization analysis of Qwen4-35B-A3B |
| **[research-qwen4-looped-mubit.md](research-qwen4-looped-mubit.md)** | Research | Analysis of Looped Qwen4 adapters and MubitLabs 512-fact sparse n-gram memory patches |
| **[strata-techniques.md](strata-techniques.md)** | Engine Devs | MoE caching, Tiered 16K QSA KV + 256K NVMe spill, and Strata `0.1.75.1` external control (`3.77× / 3.01×` slower) |
| **[project-centurion-roadmap.md](project-centurion-roadmap.md)** | Engine Devs | **Project Centurion:** Phase 3A/3B shipped (`62.65` `rust_2k` MTP record, `71.69` 256K / `36.42@96K` spill, calibrated `Heretic-v2` `56.37/70.54`) & Phase 4 roadmap |
| **[project-lightcone.md](project-lightcone.md)** | Research / Engine Devs | **Project Lightcone:** Quantum-inspired classical inference optimization (`L1`–`L4`: dynamic spec, cross-layer MoE prefetch, async QSA KV prefetch, mixed-bit quant) |
