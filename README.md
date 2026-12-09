# Qwen4-35B-A3B-Cyber on RTX 3050 6 GB

**Hardware-specific inference research on one machine:** `NVIDIA GeForce RTX 3050 Laptop 6 GB` (`sm_86`, `5,826 MiB` usable VRAM), `Intel Core i5-12450HX` (`AVX2` + `AVX-VNNI`, `12` threads), `19.2 GiB DDR5`, `NVMe` (`nvme0n1` + `nvme1n1`).

[Research report](docs/architecture.md) · [Historical evidence ledger](docs/benchmarking.md) · [Reproduction guide](docs/reproduce.md)

## Active Target & Frozen Contract

- **Exclusive Model:** [`sergiogmn/Qwen4-35B-A3B-Cyber-GGUF`](https://huggingface.co/sergiogmn/Qwen4-35B-A3B-Cyber-GGUF) (pinned revision `2632aa1e9d49e6f005868d53ce26115cf102750d`)
  - **Primary:** `Qwen4-35B-A3B-Cyber-Q4_K_M.gguf` (`32,891,809,632 B` / `30.63 GiB`, SHA-256 `ec9f7bb8f191c4e89771199f17a8f32d0472d8fcd2707f4c9daffeab073e6d4a`)
  - **Fallback:** `Qwen4-35B-A3B-Cyber-IQ4_XS.gguf` (`31,885,045,600 B` / `29.70 GiB`, SHA-256 `c387a3c7382bc1f7ab3b9e4fe8e5fd7bb41a83fd3288b8ed4115927f50776dbf`)
- **Frozen Context & Generation:** `131,072` context (`-c 131072`), `16,384` max generation (`256K` optimization retired).
- **Engine Pivot (`engines/tintero/`):** Forked and stripped [`GodGMN/tintero`](https://github.com/GodGMN/tintero) (`qwen4-native` CUDA, `sm_86` + `AVX-VNNI`, HIP/Metal/tests stripped), replacing `llama.cpp` (`43` graph splits, CPU-mediated MoE cache syncs) with:
  - Elastic CUDA VMM (`ElasticBuf`) dynamically balancing KV cache and VRAM expert cache pool
  - Tier-2 pinned `HostExpertStore` + `O_DIRECT` parallel NVMe cold tail (`-mavx2 -mfma -mavxvnni`)
  - GPU-side `d_row_of` lookup, double-buffered cold-miss bypass, and split hit/miss overlap
  - Native `DFlash2` / `MTP` speculative decoding + 4-bit QSA KV (`TINTERO_QWEN4_KV=q4_0`)

## Quick Start

```bash
# 1. Build stripped sm_86 native engine
./scripts/build.sh

# 2. Download Qwen4-35B-A3B-Cyber Q4_K_M (pinned) + DFlash2 drafter
./scripts/download.sh Q4_K_M

# 3. Serve OpenAI-compatible HTTP API (http://127.0.0.1:8080/v1, 131K ctx)
./scripts/launch.sh q4km-dflash2

# 4. Run frozen-contract occupied-context & quality suite (8K..112K+16K)
python3 scripts/bench_cyber_occ.py --url http://127.0.0.1:8080
```

## Historical Findings (Retired `llama.cpp` + `256K` Track)

Prior `llama.cpp` `Slim2` / `UD-IQ1_M` / `256K` experiments, `p0_p1_p4_verified.json`, and `occupied_context_sweep.json` are preserved verbatim in [`docs/benchmarking.md`](docs/benchmarking.md) and [`benchmarks/`](benchmarks/).

## Verified `Cyber-Q4_K_M` + `tintero` Findings (RTX 3050 6 GB)

- **`HOST_EMBD=1` (`token_embd.weight` on host, ~500 MiB VRAM freed -> `834` `VramPool` expert slots) + `DFlash2 Q8_0` + `COLD_CAP=4`:**
  - `256`-token code edit: **42.04 tok/s** (up from **24.56 tok/s** without `HOST_EMBD=1`, **11.3 tok/s** `q4km-base` `M=1`, **7.3 tok/s** stock `k=8`).
  - `1024`-token 5-trial edit (`bench_cyber_occ.py`): **19.10 tok/s** median (`14.29–20.75 tok/s`, `TTFT=2.77–3.29s`).
  - `quality_check.py`: **9/10** with `--no-thinking`, **10/10** (`100%`) with thinking enabled (`coding`, `math`, `tool`, `structured`, `6/6` needle `1024/4096`).
- **Standardized workload smoke (`scripts/bench_workloads.py`, `--trials 1`):** `RUST_1K` **23.11 tok/s** (`1024 tok`, `ok=True`), `VERBATIM_EDIT` **22.74 tok/s** (`308 tok`, `ok=True`), `TOOL_CALLING` **7.53 tok/s** (`53 tok`, `ok=True`).
- **`TINTERO_QWEN4_KV_HOST=1` (`cudaHostAllocMapped` Q4_0 KV):**
  - Default GPU elastic VMM KV hit `out of VRAM growing elastic KV cache` at **65,536** tokens (`VramPool` `min_rows = n_experts + bypass = 460 MiB` floor).
  - With `KV_HOST=1` + `HOST_CACHE_MIB=8192`: **`96K` (`85,767` prompt tokens)** passed at **8.5 tok/s** (`CYBER-96K-ECHO` exact match, `5,559 MiB` VRAM, `0 kB` swap).
  - With `KV_HOST=1` + `HOST_CACHE_MIB=8192`: **`128K` (`100,396` prompt + `4,263` completion = `104,659` total tokens)** passed at **17.48 tok/s** sustained (`TTFT=413.47s`, `needle_pass=True`: `KEY_112K_16K=CYBER-128K-FOXTROT`, peak `10.4G` RAM / `1.1G` swap; [`benchmarks/cyber_q4km_128k_verified.json`](benchmarks/cyber_q4km_128k_verified.json)).
- **`DRAFT_N` × `COLD_CAP` Pareto Ablation (`KV_HOST=1`, `HOST_EMBD=1`, warm `HOST_CACHE_MIB=10240`, `temp=0`, [`benchmarks/cyber_q4km_draft_n_ablation.json`](benchmarks/cyber_q4km_draft_n_ablation.json)):**
  - `DRAFT_N=7, COLD_CAP=4` (stock DFlash2): `25.97 tok/s` `EDIT` (256 tok), `18.16 tok/s` `RUST` (512 tok).
  - **`DRAFT_N=3, COLD_CAP=4` (quality-gated winner, now default in `scripts/launch.sh`):** `25.82 tok/s` `EDIT`, **`31.77 tok/s` `RUST` (+74.9%)** — capping draft length to 3 prevents rejected speculative tokens from thrashing the 853-slot VRAM expert cache (`72.4%` vs `55.4%` decode hit, `17.74 GiB` vs `35.21 GiB` PCIe upload).
  - `DRAFT_N=4, COLD_CAP=4`: `25.36 tok/s` `EDIT`, `26.69 tok/s` `RUST`. `DRAFT_N=2, COLD_CAP=4`: `24.10` / `24.12 tok/s`.
  - `DRAFT_N=3, COLD_CAP=3`: `33.44 tok/s` `EDIT`, `27.79 tok/s` `RUST` (rejected by quality gate below).
- **Preserved Negative Results:**
  - `COLD_MASS=0.85`: **10.87 tok/s** `EDIT`, `MATH` failed (`6.08 tok/s`).
  - `DFlash2 Q4_0` (`223 MiB`, `QUANT_Q4_0` added): **35.59 tok/s** (`COLD_CAP=4`), slower than `DFlash2 Q8_0` (`412 MiB`, **41.88–42.05 tok/s**) due to lower draft acceptance and scalar `Q4_0` GEMV.
  - `CPU_MOE=1` (AVX-VNNI `Q4_K x Q8_K`, **32.1 GB/s** standalone): **12.32 tok/s** lossless `k=8` w/ `DFlash2` (+69% vs `7.3` stock), **33.98 tok/s** w/ `COLD_CAP=4` (slower than async GPU overlap **42.05 tok/s** when `COLD_CAP=4`).
  - `COLD_CAP=3` + `DRAFT_N=3`: failed `tool/weather_paris` in `quality_check.py` (**8/10** `--no-thinking`; [`benchmarks/quality_cap3_draft3.json`](benchmarks/quality_cap3_draft3.json)) — rejected in favor of `COLD_CAP=4`.
  - `BYPASS_VERIFY=1` (`M > 1` verify bypass in `gpu_engine.cu`): **31.6 tok/s** (`68.5%` decode hit, `7,842` bypass) and **30.4 tok/s** (`MIN_FREQ=2`, `66.7%` hit) vs **32.1 tok/s** (`72.4%` hit) with `BYPASS_VERIFY=0` — bypassing cold misses prevented newly relevant experts from warming the VRAM cache.
