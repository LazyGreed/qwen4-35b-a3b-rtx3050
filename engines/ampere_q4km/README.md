# `ampere_q4km` — Qwen4-35B-A3B Engine for RTX 3050 6GB + i5-12450HX

Custom CUDA (`sm_86`) + AVX-VNNI C++20 inference engine refactored from `blackwell_q4km` specifically for the RTX 3050 6GB Laptop GPU (`20 SMs`, `5.69 GiB` usable VRAM) and Intel Core i5-12450HX (`8` physical cores: 4P+4E, `avx_vnni`, `19.2 GiB` DDR5, NVMe).

## Frozen Hardware Caps (`csrc/engine_contracts.hpp`)
- **CPU Cores:** `<= 8` physical cores (`MAX_CPU_THREADS_HARD = 8`, sysfs-pinned `CPUs=[0,2,4,6,8,9,10,11]`, `errors=0`)
- **Host RAM:** `< 10 GiB` (`MAX_RAM_CAP_MB_HARD = 10000`, `scripts/launch_ampere.sh` defaults to `BW_RAM_CAP_MB=8800` so combined `ampere_q4km` + `serve_q4km.py` stays `< 10 GiB`)
- **Peak VRAM:** `< 5 GiB` (`MAX_VRAM_CAP_MB_HARD = 5000`, `BW_GPU_COLD_PCT=0`)
- **Context & Fidelity:** `131,072` context (`INT4 KV`, `QSA-Top2048 INT8-TC`), `0-DIFF` exact greedy parity (`nospec` vs `dflash2`)

## Key Optimizations
1. **In-Place Ampere `s8tc` Packed Dense Weights:** Replaces raw dense weights (`0.43 GiB raw + 2.09 GiB s8tc_packed`) for 2x faster DFlash2 verify and bit-exact greedy parity.
2. **Dynamic 4-Tier Expert Placement:** VRAM hot experts (`311/10,240`, `0.51 GiB`) + async H2D staging slab (`423.6 MiB`) + DDR5 UVA warm experts (`6.05 GiB`) + NVMe `O_DIRECT` cold experts (`6,255/10,240`, 4-way 512-slot `864 MiB` cache).
3. **Parallel QD8 `O_DIRECT` NVMe Fetch + Routed-Only Prefill Staging:** 8-thread `pread()` with 4K-aligned thread-local buffers fetches only router-selected NVMe experts during prefill and decode/verify.
4. **Zero-VRAM Codebooks & On-Demand PLE/Embeddings:** `embed_tokens` (`128 MiB` cache) and `IQ4_NL` PLE table (`160 MiB` cache) stream on-demand via `O_DIRECT`.

## Build & Run
```bash
# Build engine & contract tests
make -C engines/ampere_q4km
g++ -O2 -std=c++20 -Iengines/ampere_q4km/csrc tests/test_contracts.cpp -o /tmp/test_contracts && /tmp/test_contracts

# Pack GGUF weights (one-time)
python3 engines/ampere_q4km/tools/pack_q4km.py \
  /home/k/.cache/qwen4/models/Cyber-Q4_K_M/Qwen4-35B-A3B-Cyber-Q4_K_M.gguf \
  /home/k/.cache/qwen4/models/Cyber-Q4_K_M/cyber_q4km.q4iq
python3 engines/ampere_q4km/tools/pack_q4km.py --dflash-gguf \
  /nixcord/data/qwen4/models/DFlash2/dflash2-Qwen4-35B-A3B-Q4_0.gguf \
  /home/k/.cache/qwen4/models/Cyber-Q4_K_M/dflash2_q4.q4iq

# Launch OpenAI-compatible server on :8080
./scripts/launch_ampere.sh
```

## Verified Receipts (2026-12-11)
- **Standalone C++ (`max_new=64`, `131K` INT4 KV):**
  - `nospec`: `20.8 tok/s`, prefill `42.5 tok/s` (`TTFT 0.918s`), `PEAK_VRAM=4,889 MiB` (`4.77 GiB`), `PEAK_RSS=9,536 MiB` (`9.31 GiB`)
  - `dflash2`: `37.5 tok/s` (`accept=5.909`), prefill `41.9 tok/s` (`TTFT 0.932s`), `PEAK_VRAM=4,889 MiB`, `PEAK_RSS=9,685 MiB`
  - **Greedy Parity (`nospec` vs `dflash2`):** `0-DIFF` exact match across all 64 tokens
- **OpenAI Server (`BW_RAM_CAP_MB=8800`, `docs/receipts/ampere_q4km_bench_20261211.json`):**
  - `VERBATIM_EDIT`: `18.39 tok/s` decode (`14.46 tok/s` e2e, `84 tok/s` prefill, `7.14x` accept, `308` tokens, `ok=True`)
  - `TOOL_CALLING`: `100 tok/s` prefill (`4.84 tok/s` e2e, `6.3 tok/s` decode, `53` tokens, `finish=tool_calls`, `ok=True`)
  - **Combined Process Peaks (`ampere_q4km` + `serve_q4km.py`):** `PEAK_VRAM=4,887 MiB` (`4.77 GiB < 5 GiB`), `PEAK_ENG_RSS=8,484 MiB` (`8.29 GiB`), `PEAK_TOT_RSS=9,413 MiB` (`9.19 GiB < 10 GiB`), `8/8` pinned cores (`errors=0`)
