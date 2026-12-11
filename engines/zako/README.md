# `engines/zako` — Inference Core Bounded Context

Developer reference for the `zako` C++/CUDA (`sm_86`) inference engine. For high-level architecture, benchmarks, and the full 180-commit research chronicle, see [`../../docs/02-architecture.md`](../../docs/02-architecture.md).

## Source Map
| File | Responsibility |
| :--- | :--- |
| `csrc/engine_contracts.hpp` | Compile- & runtime invariants (`MemoryBudgetContract`, `SpeculativeStateGuard`, `ConfidenceVerifyPolicy`) |
| `csrc/engine_iq.cu` | Unified dual-model runtime (Cyber-Q4_K_M + LookAtMyQuant), CUDA Graphs, 4-tier memory manager |
| `csrc/kernels_lamq_sm86.cuh` | Native `sm_86` `rtr3`/`rtr4` FWHT + trellis LUT + CUDA-Graph-safe grouped `B > 1` kernels |
| `csrc/kernels_iq_sm86.cuh` | Native `sm_86` `s8tc` dense GEMM/GEMV, `Q4_K` MoE, `INT4` KV, & `QSA-Top2048` attention |
| `csrc/lamq_rtr_common.hpp` | Packed `lamq_meta.bin` / `lamq_experts.bin` wire schema & FWHT helpers |
| `csrc/model_format_iq.hpp` | `.q4iq` binary container schema for Cyber-Q4_K_M & DFlash2 |
| `csrc/cpu_cold_moe.hpp` | Persistent 8-core pinned AVX2/AVX-VNNI cold MoE worker pool (Cyber mode) |
| `csrc/cpu_cold_lamq.hpp` | 8-core AVX2 LAMQ reference / fallback kernel |
| `tools/pack_lamq_experts.py` | Packs `LookAtMyQuant-5.3-13.5GB` safetensors into 4K-aligned `lamq_experts.bin` + `lamq_meta.bin` |
| `tools/pack_q4km.py` | Packs `Cyber-Q4_K_M` GGUF into `.q4iq` |
| `tools/serve_zako.py` | Lightweight Rust-`tokenizers` OpenAI-compatible HTTP server (`~139 MiB` RSS) |

## Build & Contract Test
```bash
make -C engines/zako -j4
g++ -O2 -std=c++17 tests/test_contracts.cpp -o /tmp/test_contracts && /tmp/test_contracts && rm -f /tmp/test_contracts
```

## Key CLI Flags
```bash
./engines/zako/zako \
  --model <cyber_q4km.q4iq> \
  --ple-gguf <Qwen4-35B-A3B-Cyber-Q4_K_M.gguf> \
  --dflash <dflash2_q4.q4iq> \
  [--lamq-experts <lamq_experts.bin> --lamq-meta <lamq_meta.bin> --router-mode stock|balanced|sweetspot|turbo] \
  --max-seq 131072 --kv int8 --mode hybrid
```
