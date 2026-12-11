# `ampere_q4km` — Qwen4-35B-A3B Engine for RTX 3050 6GB + i5-12450HX

Custom CUDA (`sm_86`) + AVX-VNNI C++20 inference engine refactored from `blackwell_q4km` specifically for the RTX 3050 6GB Laptop GPU (`20 SMs`, `5.69 GiB` usable VRAM) and Intel Core i5-12450HX (`8` physical cores: 4P+4E, `avx_vnni`, `19.2 GiB` DDR5, NVMe).

## Frozen Hardware Caps (`csrc/engine_contracts.hpp`)
- **CPU Cores:** `<= 8` physical cores (`MAX_CPU_THREADS_HARD = 8`, sysfs-pinned `CPUs=[0,2,4,6,8,9,10,11]`, `errors=0`)
- **Host RAM:** `< 10 GiB` (`MAX_RAM_CAP_MB_HARD = 10000`, `scripts/launch_ampere.sh` uses `BW_RAM_CAP_MB=9700` + `LightweightQwen4Tokenizer` `139 MiB` RSS so combined `ampere_q4km` + `serve_q4km.py` stays `< 10 GiB`)
- **Peak VRAM:** `< 5 GiB` (`MAX_VRAM_CAP_MB_HARD = 5050`, `BW_GPU_COLD_PCT=0`)
- **Context & Fidelity:** `131,072` context (`INT4 KV`, `QSA-Top2048 INT8-TC`), `hybrid` mode (DFlash2 + Wave 4.5 4-gram AIMD)

## Key Optimizations
1. **In-Place Ampere `s8tc` Packed Dense Weights:** Replaces raw dense weights (`0.43 GiB raw + 2.09 GiB s8tc_packed`) for 2x faster verify.
2. **Dynamic 4-Tier Expert Placement:** `388` permanent Tier-1 VRAM hot experts (`0.64 GiB`) + `421.9 MiB` async H2D / decode VRAM cache (`~638` effective VRAM experts) + `7.21 GiB` DDR5 UVA warm experts (`4,377` experts) + `5,475/10,240` NVMe `O_DIRECT` cold experts.
3. **2-Pass Batch-Pinned 8-Way Clock (Second-Chance) NVMe Cache + Parallel QD8 `O_DIRECT`:** `64 sets x 8 ways = 512 slots` (`864 MiB`) with reference-bit eviction protection and batch-pinned hits, plus 8-thread `pread()` and routed-only prefill staging.
4. **Ampere+NVMe Calibrated `ConfidenceVerifyPolicy` (`T in {2, 4, 6, 8}`):** Drops verify width to `T=2` when draft confidence collapses and scales to `T=8` on high-confidence spans (2.0x faster on hard Rust code).
5. **Lightweight Rust `tokenizers` Server:** Bypasses `transformers`/`torch` in `serve_q4km.py`, slashing server RSS from `929 MiB -> 139 MiB` (`-790 MiB` reclaimed for DDR5 experts) and startup from `22s -> 17s`.

## Build & Run
```bash
# Build engine & contract tests
make -C engines/ampere_q4km
g++ -O2 -std=c++20 -Iengines/ampere_q4km/csrc tests/test_contracts.cpp -o /tmp/test_contracts && /tmp/test_contracts && rm -f /tmp/test_contracts

# Launch OpenAI-compatible server on :8080 (hybrid mode, <5GiB VRAM, <10GiB combined RAM, <=8 cores)
./scripts/launch_ampere.sh
```

## Verified Receipts (2026-12-11, v2 Tortured)
- **OpenAI Server (`./scripts/launch_ampere.sh`, `docs/receipts/ampere_q4km_bench_20261211.json`):**
  - `VERBATIM_EDIT`: **`20.08 tok/s`** decode (`15.64 tok/s` e2e, `88 tok/s` prefill, `7.14x` accept, `TTFT 4.35s`, `308` tok, `ok=True`)
  - `TOOL_CALLING`: **`11.0 tok/s`** decode (**+75%** vs v1), `7.33 tok/s` e2e (**+51%**), `107 tok/s` prefill, `TTFT 7.23s`, `53` tok, `finish=tool_calls`, `ok=True`
  - **Combined Process Peaks (`ampere_q4km` + `serve_q4km.py`):** `PEAK_VRAM=5,017 MiB` (`4.90 GiB < 5 GiB`), `PEAK_ENG_RSS=9,668 MiB`, `PEAK_SRV_RSS=139 MiB`, `PEAK_TOT_RSS=9,808 MiB` (`9.58 GiB < 10 GiB`), `8/8` pinned cores (`errors=0`), `17s` ready
- **Standalone C++ (`max_new=64`, `131K` INT4 KV):**
  - Real Rust SPSC prompt (`hybrid`): **`14.4 tok/s`** (**2.0x** vs v1 `7.2 tok/s`), `nospec`: `13.7 tok/s` (+33%)
  - Default benchmark (`dflash2`): **`47.9 tok/s`** (+28% vs v1 `37.5 tok/s`), `nospec`: `27.7 tok/s` (+33%)

## Native LookAtMyQuant (`rtr3`/`rtr4`) C++/CUDA Backend
Native `sm_86` Rotated Trellis (`rtr3`/`rtr4`) MoE backend with 4 switchable routers (`stock`, `balanced`, `sweetspot`, `turbo`), bit-exact against official LAMQ (`max_abs_diff = 2.794e-08`), GPU-mapped NVMe Clock cache (`BW_GPU_COLD_PCT=100`, 100% GPU expert execution), and CUDA-Graph-safe expert-grouped `B > 1` kernels (`k_lamq_group_slots` + `k_moe_{gu,dn}_lamq_grouped_sm86`).

```bash
# Launch native LAMQ OpenAI server on :8080 (default ROUTER_MODE=sweetspot; override with ROUTER_MODE=turbo)
./scripts/launch_lamq.sh
ROUTER_MODE=turbo ./scripts/launch_lamq.sh
```

### Verified LAMQ Receipts (`docs/receipts/lamq_native_rtx3050_20261211.json`)
- **Standalone Parity (`--mode both --max-new 128`, `32K` ctx):** `sweetspot` & `turbo` both **`128/128 exact match (0-DIFF PASS)`**, prefill `43.6 tok/s` (`sweetspot`) / `66.0 tok/s` (`turbo`).
- **OpenAI Server (`./scripts/launch_lamq.sh`, `131K` INT4 KV, `MODE=hybrid`, `8/8` pinned cores):**
  - `sweetspot`: `VERBATIM_EDIT` **`37.2 tok/s`** decode (`26.72` e2e, **1.85x** vs Q4_K_M), `TOOL_CALLING` **`29.9 tok/s`** decode (`25.09` e2e, **2.72x** vs Q4_K_M), `RUST_1K` **`21.6 tok/s`** decode (`20.22` e2e) | `PEAK_VRAM=4,977 MiB (< 5 GiB)`, `PEAK_TOT_RSS=9,723 MiB (< 10 GiB)`
  - `turbo`: `VERBATIM_EDIT` **`40.31 tok/s`** decode (`29.22` e2e, **2.01x** vs Q4_K_M), `TOOL_CALLING` **`27.37 tok/s`** decode (`23.56` e2e), `RUST_1K` **`25.71 tok/s`** decode (`23.85` e2e) | `PEAK_VRAM=4,977 MiB (< 5 GiB)`, `PEAK_TOT_RSS=7,626 MiB (< 10 GiB)`
