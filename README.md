# `zako` — Qwen4-35B-A3B Native `sm_86` Engine for RTX 3050 6GB

Native C++/CUDA (`sm_86`) inference engine for **Qwen4-35B-A3B** supporting **both** `LookAtMyQuant-5.3-13.5GB` (`rtr3`/`rtr4` Rotated Trellis + 4 switchable routers: `stock`, `balanced`, `sweetspot`, `turbo`) and `Cyber-Q4_K_M` (`Q4_K_M`/`IQ4_NL`) under strict hardware caps:

- **CPU Cores:** `<= 8` pinned physical cores (`CPUs=[0,2,4,6,8,9,10,11]`, `errors=0`)
- **Combined Host RAM:** `< 10 GiB` (`zako` + `serve_zako.py`, `BW_RAM_CAP_MB=9700`)
- **Peak VRAM:** `< 5 GiB` (`BW_VRAM_CAP_MB=5050`)
- **Context:** `131,072` (`INT4 KV`, `QSA-Top2048 INT8-TC`, `hybrid` DFlash2 + Wave 4.5 4-gram AIMD)

## Quick Start
```bash
# Build zako & verify hardware contract tests
make -C engines/zako -j4
g++ -O2 -std=c++17 tests/test_contracts.cpp -o /tmp/test_contracts && /tmp/test_contracts && rm -f /tmp/test_contracts

# Launch OpenAI-compatible server on :8080 (LookAtMyQuant, default sweetspot or turbo)
./scripts/launch_zako_lamq.sh
ROUTER_MODE=turbo ./scripts/launch_zako_lamq.sh

# Launch OpenAI-compatible server on :8080 (Cyber-Q4_K_M)
./scripts/launch_zako_cyber.sh
```

## Verified Dual-Model Benchmarks (`docs/receipts/zako_dual_model_bench_20261211.json`)
Measured on NVIDIA GeForce RTX 3050 6GB Laptop + Intel Core i5-12450HX (`131K` INT4 KV, `MODE=hybrid`, `8/8` pinned cores):

| Model / Router | `VERBATIM_EDIT` | `TOOL_CALLING` | `RUST_1K` | Peak VRAM | Peak Combined RSS | Parity |
|---|---|---|---|---|---|---|
| **Cyber-Q4_K_M** | `12.64 tok/s` (`2.46s` TTFT) | `8.99 tok/s` (`2.19s`) | `7.68 tok/s` (`2.92s`) | `5,013 MiB` | `9,764 MiB` | `64/64` 0-DIFF |
| **LAMQ `sweetspot`** | `34.24 tok/s` (`2.41s`) | `27.65 tok/s` (`1.04s`) | `22.95 tok/s` (`0.66s`) | `4,963 MiB` | `9,742 MiB` | `128/128` 0-DIFF |
| **LAMQ `turbo`** | **`41.06 tok/s`** (`2.36s`) | **`28.18 tok/s`** (`1.03s`) | **`24.36 tok/s`** (`0.62s`) | `4,963 MiB` | `9,740 MiB` | `128/128` 0-DIFF |

See [`engines/zako/README.md`](engines/zako/README.md) for architecture and build details.
