<div align="center">

# `zako`

**A ruthless native `sm_86` C++/CUDA inference engine for Qwen4-35B-A3B on a 6 GB laptop GPU.**

[![Architecture](https://img.shields.io/badge/CUDA-sm__86%20Ampere-76B900?style=flat-square&logo=nvidia&logoColor=white)](docs/02-architecture.md)
[![VRAM Cap](https://img.shields.io/badge/Peak%20VRAM-%3C%205%20GiB%20(4.85%20GiB)-f43f5e?style=flat-square)](docs/03-benchmarks-and-reproduce.md)
[![RAM Cap](https://img.shields.io/badge/Combined%20RAM-%3C%2010%20GiB%20(9.51%20GiB)-38bdf8?style=flat-square)](docs/03-benchmarks-and-reproduce.md)
[![CPU Cap](https://img.shields.io/badge/CPU%20Cores-%E2%89%A4%208%20Pinned-f59e0b?style=flat-square)](tests/test_contracts.cpp)
[![Parity](https://img.shields.io/badge/Parity-128%2F128%200--DIFF-10b981?style=flat-square)](docs/03-benchmarks-and-reproduce.md)
[![License](https://img.shields.io/badge/License-MIT-64748b?style=flat-square)](LICENSE)

*One binary. Two quantization worlds (`LookAtMyQuant` Rotated Trellis + `Cyber-Q4_K_M`). 131K context. Up to **41.06 tok/s** on an RTX 3050 6 GB Laptop.*

[The 180-Commit Journey](docs/01-the-journey.md) · [Systems Architecture](docs/02-architecture.md) · [Benchmarks & Reproduction](docs/03-benchmarks-and-reproduce.md) · [Engine Reference](engines/zako/README.md)

</div>

---

<p align="center">
  <img src="docs/assets/hero-throughput.svg" alt="zako dual-model decode throughput on RTX 3050 6GB Laptop" width="100%" />
</p>

## Why `zako` Exists

Running a **35-billion-parameter Mixture-of-Experts model** (`10,240` experts across `40` layers, `131,072` context window) on a consumer laptop with **6 GB of VRAM** and **< 10 GiB of host RAM** usually means choosing between an OOM crash and unusable 2–5 tok/s swapping.

`zako` refuses that trade-off. Built from the ground up for **NVIDIA Ampere (`sm_86`)** and **hybrid Intel cores (`AVX2`/`AVX-VNNI`)**, it enforces strict compile-time and runtime hardware contracts while natively executing **both** `LookAtMyQuant-5.3-13.5GB` (`rtr3`/`rtr4` Rotated Trellis experts + 4 switchable routers) and `Cyber-Q4_K_M` (`Q4_K_M`/`IQ4_NL`) through a single OpenAI-compatible server.

> **Hardware Invariants (Enforced by `MemoryBudgetContract` & `tests/test_contracts.cpp`)**
> - **Peak VRAM:** `< 5 GiB` (`4,963–5,013 MiB` verified via live `nvidia-smi`)
> - **Combined Host RAM (`zako` + `serve_zako.py`):** `< 10 GiB` (`9,740–9,764 MiB` verified via live `ps`)
> - **CPU Topology:** `<= 8` pinned physical cores (`CPUs=[0,2,4,6,8,9,10,11]`, `0` pinning errors)
> - **Numerical Fidelity:** `128/128` exact greedy parity (`0-DIFF PASS`), `2.794e-08` max abs diff vs official LAMQ Python reference

---

## Verified Dual-Model Benchmarks

All measurements taken on the **same `engines/zako/zako` binary** (`131,072` context, `INT4` KV cache, `QSA-Top2048 INT8-TC`, `hybrid` DFlash2 + 4-gram AIMD) on **RTX 3050 6 GB Laptop + i5-12450HX + Samsung PM9A1 NVMe**. Full receipt: [`docs/receipts/zako_dual_model_bench_20261211.json`](docs/receipts/zako_dual_model_bench_20261211.json).

| Model / Router Mode | `VERBATIM_EDIT` | `TOOL_CALLING` | `RUST_1K` | Peak VRAM | Peak Combined RSS | Greedy Parity |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Cyber-Q4_K_M** (`4-bit GGUF`) | `12.64 tok/s` *(TTFT 2.46s)* | `8.99 tok/s` *(TTFT 2.19s)* | `7.68 tok/s` *(TTFT 2.92s)* | `5,013 MiB` | `9,764 MiB` | `64/64` 0-DIFF |
| **LAMQ `sweetspot`** (`rtr3/rtr4`) | `34.24 tok/s` *(2.71×)* | `27.65 tok/s` *(3.08×)* | `22.95 tok/s` *(2.99×)* | `4,963 MiB` | `9,742 MiB` | `128/128` 0-DIFF |
| **LAMQ `turbo`** (`rtr3/rtr4`) | **`41.06 tok/s`** *(3.25×)* | **`28.18 tok/s`** *(3.13×)* | **`24.36 tok/s`** *(3.17×)* | `4,963 MiB` | `9,740 MiB` | `128/128` 0-DIFF |

---

## Architecture at a Glance

<p align="center">
  <img src="docs/assets/memory-hierarchy.svg" alt="zako 4-tier memory and GPU-mapped NVMe architecture" width="100%" />
</p>

1. **Native `sm_86` Rotated Trellis (`rtr3`/`rtr4`) + FWHT Kernels:** Fused shared-memory Sylvester Fast Walsh–Hadamard Transform (`d_fwht_smem<512|1024|2048>`) with 12-bit trellis codebook lookup in shared memory (`s_lut[4096]`) and cached input activations (`s_x`).
2. **GPU-Mapped NVMe Clock Cache (`BW_GPU_COLD_PCT=100`):** Eliminates the `103.45 ms` CPU AVX2 gather bottleneck by registering the `772 MiB` 8-way Clock `O_DIRECT` NVMe cache via `cudaHostAllocMapped`, executing **100% of LAMQ experts on the GPU** (`3.5×` instant jump).
3. **CUDA-Graph-Safe Expert-Grouped `B > 1` Dispatch:** `k_lamq_group_slots` clusters active slots across `DFlash2` verify blocks (`B = 2..8`) and prefill chunks (`B = 32`) on-device with zero CPU sync—streaming each shared UVA/VRAM expert over PCIe **once** instead of once per token (`+40%` prefill throughput).
4. **Lightweight OpenAI Server (`139 MiB` RSS):** `serve_zako.py` bypasses `torch`/`transformers` completely using Rust `tokenizers` directly, reclaiming `~790 MiB` of host RAM for DDR5 UVA experts.

---

## Quick Start

### 1. Build & Verify Contracts
```bash
make -C engines/zako -j4
g++ -O2 -std=c++17 tests/test_contracts.cpp -o /tmp/test_contracts && /tmp/test_contracts && rm -f /tmp/test_contracts
```

### 2. Launch the OpenAI-Compatible Server (`:8080`)
```bash
# LookAtMyQuant-5.3-13.5GB (quality-first default: stock router + INT8 KV; override with sweetspot | turbo)
./scripts/launch_zako_lamq.sh
ROUTER_MODE=turbo ./scripts/launch_zako_lamq.sh

# Cyber-Q4_K_M (4-bit GGUF/q4iq)
./scripts/launch_zako_cyber.sh
```

### 3. Query via Any OpenAI Client
```bash
curl http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "qwen4-35b-a3b",
    "messages": [{"role": "user", "content": "Write a lock-free SPSC ring buffer in Rust."}],
    "max_tokens": 384,
    "temperature": 0.0
  }'
```

---

## Repository Layout (Domain-Driven Design)

Each top-level directory represents a single **Bounded Context** with strict ownership and zero cross-layer leakage:

```text
.
├── engines/zako/                   # [Inference Core & Model Serving]
│   ├── csrc/
│   │   ├── engine_contracts.hpp    # Hardware & speculative invariants (Design by Contract)
│   │   ├── engine_iq.cu            # Unified dual-model runtime orchestrator
│   │   ├── kernels_lamq_sm86.cuh   # Native sm_86 rtr3/rtr4 + FWHT + Grouped B>1 kernels
│   │   ├── kernels_iq_sm86.cuh     # Native sm_86 INT8-TC dense, Q4_K, & QSA attention
│   │   ├── lamq_rtr_common.hpp     # LookAtMyQuant binary wire schema & FWHT reference
│   │   ├── model_format_iq.hpp     # Cyber-Q4_K_M binary wire schema
│   │   ├── cpu_cold_moe.hpp        # 8-core pinned AVX2/AVX-VNNI Cyber cold MoE pool
│   │   └── cpu_cold_lamq.hpp       # 8-core AVX2 LAMQ fallback & bit-exact reference
│   ├── profiles/                   # Calibrated expert frequency profiles
│   └── tools/                      # Binary packers (pack_lamq_experts.py, pack_q4km.py) & serve_zako.py
├── scripts/                        # [Operations & Benchmarking]
│   ├── launch_zako_lamq.sh         # LookAtMyQuant launcher (4 router modes)
│   ├── launch_zako_cyber.sh        # Cyber-Q4_K_M launcher
│   ├── bench_workloads.py          # OpenAI-compatible workload benchmark harness
│   ├── quality_check.py            # Coherence & logprobs quality suite
│   └── gen_charts.py               # Reproducible SVG figure generator from docs/receipts/
├── tests/                          # [Contract Verification]
│   └── test_contracts.cpp          # Hardware cap & SpeculativeStateGuard unit tests
└── docs/                           # [Research Essays & Verified Evidence]
    ├── 01-the-journey.md           # From Commit #1 (45501cc) to zako: 180 commits of systems engineering
    ├── 02-architecture.md          # Deep dive: 4-tier memory, rtr3/rtr4 FWHT, GPU-mapped NVMe, DDD
    ├── 03-benchmarks-and-reproduce.md # Roofline math, negative results ledger, & exact reproduction
    ├── assets/                     # Publication-grade SVG diagrams & charts
    └── receipts/                   # Single authoritative JSON benchmark receipt
```

---

## Deep-Dive Research Essays

Written in the spirit of **Distill.pub** and **Goodfire AI**—complete with roofline derivations, exact commit archaeology, and honest post-mortems of every dead end:

1. [**The 180-Commit Journey (`45501cc` → `zako`)**](docs/01-the-journey.md) — Seven days, five architectural eras, and every dead end from our first `llama.cpp` bring-up to native `sm_86` Rotated Trellis kernels.
2. [**Inside `zako`: Memory, Math, and Contracts**](docs/02-architecture.md) — How we compress 10,240 experts into `< 5 GiB` VRAM and `< 10 GiB` RAM, why GPU-mapped NVMe beats AVX2 gather by `10×`, and how `B > 1` expert grouping saturates PCIe 4.0.
3. [**Benchmarks, Negative Results & Reproduction**](docs/03-benchmarks-and-reproduce.md) — Complete dual-model receipts, roofline analysis, every optimization that *lost* (and why we reverted it), and step-by-step reproduction.
