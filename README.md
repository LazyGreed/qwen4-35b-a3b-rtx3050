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
