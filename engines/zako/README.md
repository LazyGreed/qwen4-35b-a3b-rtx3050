# `zako` — Native `sm_86` Dual-Model Qwen4-35B-A3B Engine

Single native C++/CUDA (`sm_86`) inference engine supporting **both** `Cyber-Q4_K_M` (`Q4_K_M`/`IQ4_NL`) and `LookAtMyQuant-5.3-13.5GB` (`rtr3`/`rtr4` Rotated Trellis + 4 switchable routers: `stock`, `balanced`, `sweetspot`, `turbo`) on RTX 3050 6GB Laptop + i5-12450HX under hard hardware caps:
- **CPU Cores:** `<= 8` pinned cores (`CPUs=[0,2,4,6,8,9,10,11]`, `errors=0`)
- **Combined Host RAM:** `< 10 GiB` (`zako` + `serve_zako.py`, `BW_RAM_CAP_MB=9700`)
- **Peak VRAM:** `< 5 GiB` (`BW_VRAM_CAP_MB=5050`)
- **Context:** `131,072` (`INT4 KV`, `QSA-Top2048 INT8-TC`, `hybrid` DFlash2 + Wave 4.5 4-gram AIMD)

## Build & Test
```bash
make -C engines/zako -j4
g++ -O2 -std=c++17 tests/test_contracts.cpp -o /tmp/test_contracts && /tmp/test_contracts && rm -f /tmp/test_contracts
```

## Launchers (OpenAI-Compatible Server on `:8080`)
```bash
# LookAtMyQuant-5.3-13.5GB (default ROUTER_MODE=sweetspot; also supports turbo|balanced|stock)
./scripts/launch_zako_lamq.sh
ROUTER_MODE=turbo ./scripts/launch_zako_lamq.sh

# Cyber-Q4_K_M
./scripts/launch_zako_cyber.sh
```

## Verified Dual-Model Receipts (`docs/receipts/zako_dual_model_bench_20261211.json`)
Same `zako` binary, `131K` INT4 KV, `MODE=hybrid`, `8/8` pinned cores:

| Model / Router | `VERBATIM_EDIT` | `TOOL_CALLING` | `RUST_1K` | Peak VRAM | Peak Combined RSS |
|---|---|---|---|---|---|
| **Cyber-Q4_K_M** | `12.64 tok/s` (TTFT `2.46s`) | `8.99 tok/s` (TTFT `2.19s`) | `7.68 tok/s` (TTFT `2.92s`) | `5,013 MiB` | `9,764 MiB` |
| **LAMQ `sweetspot`** | `34.24 tok/s` (TTFT `2.41s`) | `27.65 tok/s` (TTFT `1.04s`) | `22.95 tok/s` (TTFT `0.66s`) | `4,963 MiB` | `9,742 MiB` |
| **LAMQ `turbo`** | **`41.06 tok/s`** (TTFT `2.36s`) | **`28.18 tok/s`** (TTFT `1.03s`) | **`24.36 tok/s`** (TTFT `0.62s`) | `4,963 MiB` | `9,740 MiB` |
