<div align="center">

# Qwen4-35B-A3B on a 6 GB Laptop GPU

**56.48 tok/s sustained (74.35 tok/s peak) at 128K context and 30.85 tok/s at 256K context on a single 6 GB RTX 3050 Laptop.**

[![128K Decode](https://img.shields.io/badge/128K_Decode-56.48_%2F_74.35_tok%2Fs-16A34A?style=flat-square)](#benchmarks)
[![256K Decode](https://img.shields.io/badge/256K_Decode-30.85_tok%2Fs-2563EB?style=flat-square)](#benchmarks)
[![Architecture](https://img.shields.io/badge/VRAM-6_GB_SM86-76B900?style=flat-square&logo=nvidia&logoColor=white)](#architecture)
[![Quick Start](https://img.shields.io/badge/Quick_Start-3_Steps-0891B2?style=flat-square)](#quick-start)
[![Quality](https://img.shields.io/badge/BF16_Recovery-96.8%25–99.6%25-7C3AED?style=flat-square)](#quality)

[Benchmarks](#benchmarks) · [Quick Start](#quick-start) · [Architecture](#architecture) · [Profiles](#profiles) · [Quality](#quality) · [Docs](docs/README.md)

</div>

> Measured on one laptop: RTX 3050 Laptop 6 GB (`5,826 MiB` usable, `sm_86`), Core i5-12450HX, 20 GB DDR5, NVMe SSD, CachyOS. Committed output tokens only.

## Benchmarks

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/benchmarks-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="docs/assets/benchmarks-light.svg">
  <img alt="Qwen4-35B-A3B Wave 11 Benchmarks on RTX 3050 6 GB" src="docs/assets/benchmarks-light.svg">
</picture>

| Configuration | Context | Decode (`tg`) | Prefill (`pp`) | Speedup | Notes |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **`IQ2_S-Slim` + `DF2 Q4_0`** (`dio`, `mc2432`, `ECOSPEC_BUCKETS=1`) | **128K** | **`74.35 tok/s`** | `271+ tok/s` | **11.6×** | Code-edit peak (`n-max 7`) |
| **`IQ2_S-Slim` + `DF2 Q4_0`** (`dio`, `mc2432`, Centurion) | **128K** | **`56.48 tok/s`** | `422.7 tok/s` | **8.8×** | Sustained 2K Rust |
| **`IQ2_S-Slim` + `DF2 Q4_0`** (`DEV_MODE=1`, `mmap`, `mc2112`) | **128K** | **`48.25 tok/s`** | `383.0 tok/s` | **7.5×** | `RssAnon 1,256 MiB`, `13.38 GiB` sys avail |
| **`IQ3_XXS` + `DF2 Q8_0`** (`mmap`, `mc1280`, `ub512`) | **128K** | **`37.26 tok/s`** | `336.7 tok/s` | **5.8×** | `99.6%` BF16 recovery |
| **`IQ2_S` + `DF2 Q4_0`** (`mmap`, `mc512`, `ub128`) | **256K** | **`30.85 tok/s`** | `162.5 tok/s` | **4.8×** | Full 256K context |
| `Strata Compact` (`int4` KV, no drafter) | **256K** | `28.00 tok/s` | `424.7 tok/s` | `4.4×` | `89.3%` next-word match |
| `UD-IQ3_XXS` + `MTP` (original baseline) | **256K** | `6.42 tok/s` | — | `1.0×` | Initial 6 GB port |

## Quick Start

```bash
# 1. Build vendored llama.cpp (CUDA SM 8.6)
git clone https://github.com/LazyGreed/qwen4-35b-a3b-rtx3050.git qwen4 && cd qwen4
scripts/build.sh
```

```bash
# 2. Download GSQ-RCO weights + DFlash2 drafter (or requantize DFlash2 Q8_0 -> Q4_0)
mkdir -p "$HOME/qwen4/models/GSQ-RCO-IQ2_S" "$HOME/qwen4/models/DFlash2"
hf download ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF \
  Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00001-of-00002.gguf \
  ngram/Qwen4-35B-A3B-ngram-BF16.gguf --local-dir "$HOME/qwen4/models/GSQ-RCO-IQ2_S"
ln -sf ngram/Qwen4-35B-A3B-ngram-BF16.gguf "$HOME/qwen4/models/GSQ-RCO-IQ2_S/Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00002-of-00002.gguf"
hf download foobarbif/Qwen4-35B-A3B-DFlash2-GGUF dflash2-Qwen4-35B-A3B-Q8_0.gguf --local-dir "$HOME/qwen4/models/DFlash2"
```

```bash
# 3. Launch OpenAI-compatible server (http://127.0.0.1:8080/v1, model="qwen4")
DEV_MODE=1 ./scripts/launch.sh 128k-iq2s-dflash2   # 48.25 tok/s, 1.26 GiB locked RAM, 13.38 GiB sys avail
./scripts/launch.sh 128k-iq2s-dflash2              # 128K Centurion mmap (mc2112)
./scripts/launch.sh 256k-iq2s-dflash2              # 256K full context (30.85 tok/s)
```

<a id="architecture"></a>
## Memory Architecture

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/architecture-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="docs/assets/architecture-light.svg">
  <img alt="Qwen4-35B-A3B 3-Tier Memory Architecture" src="docs/assets/architecture-light.svg">
</picture>

- **Sparse MoE + Lazy Engram:** `256` experts/layer (`8` active, `3B` active of `35B` trunk) plus `20.5B` n-gram table streamed lazily from NVMe via `mmap`.
- **Dynamic KV (`Q4_0` + QSA):** `7.031 MiB/1K` tokens (`16K→128K`) via `LLAMA_KV_DYNAMIC=1`, returning unused KV VRAM to the expert cache.
- **DFlash2 `Q4_0` + EcoSpec:** `222.78 MiB` drafter (`1.63–1.79 ms/cyc`), `32K` truncated vocab (`LLAMA_DFLASH2_VOCAB=32768`), cost-aware `n-max 7` (`LLAMA_ECOSPEC=1`).
- **Centurion GPU Pipeline:** `2,112–2,432 MiB` dynamic hot-expert cache, `GGML_CUDA_GRAPH_MULTI_KEY=1`, `LLAMA_HYBRID_COPY=1`, GDN replay fusion, and 16-lane MMVQ.

<a id="profiles"></a>
## Launch Profiles

All profiles in `scripts/launch.sh` run `-t 8 -tb 12 --flash-attn on --load-mode mmap --lazy-mode on -np 1`:

| Profile | Model | Ctx | KV | Speculative | GPU MoE Cache | Extra Flags / Env |
| :--- | :---: | :---: | :---: | :--- | :---: | :--- |
| **`128k-iq2s-dflash2`** | `IQ2_S-Slim` / `IQ2_S` | `131072` | `q4_0` | `DFlash2 Q4_0` (`n-max 7`, `p_min 0.00`) | `2,112` / `1,792 MiB` | `ub 256`, `KV_DYNAMIC`, `ECOSPEC`, `DFLASH2_VOCAB=32768`, `HYBRID_COPY`, `MULTI_KEY` |
| **`128k-dflash2`** | `IQ3_XXS` | `131072` | `q4_0` | `DFlash2 Q8_0` (`p_min 0.80`) | `1,280 MiB` (`-ncmoe 40`) | `b 2048`, `ub 512`, draft `ub 128` |
| **`256k-iq2s-dflash2`** | `IQ2_S` | `262144` | `q4_0` | `DFlash2 Q4_0` (`p_min 0.80`) | `512 MiB` (`-ncmoe 40`) | `ub 128` |
| **`256k-dflash2`** | `IQ3_XXS` | `262144` | `q4_0` | `DFlash2 Q8_0` | `256 MiB` (`-ncmoe 41`) | `ub 128` |
| **`256k-mtp`** | `IQ3_XXS` | `262144` | `q4_0` | Built-in `MTP` (`n-max 2`) | `320 MiB` (`-ncmoe 41`) | `ub 128`, `-ctkd/-ctvd q4_0` |
| **`256k`** | Any | `262144` | `q4_0` | Off | 2 layers (`-ncmoe 38`) | `ub 128` |
| **`quality` / `balanced` / `fast`** | Any | `64K`/`32K`/`16K` | `q8_0` | Built-in `MTP` (`n-max 2`) | 2 / 4 / 6 layers | `ub 128`, `-ncmoe 38`/`36`/`34` |

<a id="quality"></a>
## Quality & Verification

Evaluated with official Qwen4 thinking sampling (`temperature=1.0`, `top_p=0.95`, `top_k=20`, `max_tokens=32768`):

| Benchmark | `llama.cpp` `GSQ-RCO` | `Strata Compact` | Official / BF16 Reference | Runner |
| :--- | :---: | :---: | :--- | :--- |
| **BFCL v4** | **100.0%** *(smoke)* | **100.0%** *(smoke)* | `82.1%` *(community F16 n-gram)* | `scripts/bench_suite.py` |
| **LiveCodeBench v6** | **100.0%** *(smoke)* | `50.0%` *(failed `min_ops`)* | `70.86%` BF16 · `71.24%` `IQ3_XXS` · `68.38%` `IQ2_S` | `scripts/eval_lcb_v6.py` |
| **ContextBench** *(256K NIAH)* | **100.0%** (`192 tok/s` pp) | **100.0%** (`424.7 tok/s` pp) | — | `scripts/bench_suite.py` |

## Engineering Notes

<details>
<summary>12 verified fixes and negative results on RTX 3050 6 GB + 20 GB RAM</summary>

| Finding | Impact / Fix |
| :--- | :--- |
| **Dynamic `--moe-cache-mib` vs `-ncmoe`** | Caching hot experts across all 40 layers beats static pinning by `+7.7 to +19 tok/s`. |
| **DFlash2 `Q8_0 → Q4_0` + `32K` vocab** | Shrinks drafter `412 → 222.78 MiB` (`1.63–1.79 ms/cyc`), freeing `188+ MiB` for expert cache. |
| **EcoSpec (`p_min 0.00`, `n-max 7`)** | Cost-aware drafting + bucket calibration (`LLAMA_ECOSPEC_BUCKETS=1`) hits `74.35 tok/s` on code edits. |
| **`IQ2_S` vs `IQ3_XXS` on 20 GB RAM** | `IQ2_S` (`~11.4 GB` CPU) avoids `NV_ERR_NO_MEMORY` DMA starvation; `IQ3_XXS` (`15.54 GB`) pushes `buff/cache` to `13.8 GiB`. |
| **`DEV_MODE=1` cgroup (`11G/12G`)** | `mmap` locks `1,256 MiB` `RssAnon`, leaving `13.38 GiB` for `cargo` at `48.25 tok/s`; `MemoryMax=8G` thrashes to `5.76 tok/s`. |
| **256K + MTP OOM fix** | Capping MTP `n_ubatch <= 8`, `-ncmoe 41`, and `-ctkd/-ctvd q4_0` in `common/speculative.cpp` fits in `5.31 GiB`. |
| **Looped `T=3` CUDA OOM fix** | Scoped `>= 16 MiB` host-weight scratch copies per graph split in `ggml-backend.cpp` (`7/7` exact match). |
| **Avoid `-ctk/-ctv iq4_nl`** | Saves `110 MiB` VRAM but drops decode `50.09 → 27.58 tok/s`; stick to `q4_0`. |
| **Avoid `-ub 512` at 256K** | Adds `+402 MiB` VRAM and OOMs at 256K; safe at 128K (`422.2 tok/s` pp). |
| **Avoid Strata + MTP on 6 GB** | `MTP.strata` (`358 MiB`) steals `282 MiB` from GPU cache and slows Strata `28.0 → 25.4 tok/s`. |
| **Avoid `prefetch-depth 2` / `cpu-share > 0`** | Either hung or regressed decode on this laptop; `ngram-map-k4v` stacking also hung. |
| **Skip Blackwell-only engines** | Basalt / qwengine require `sm_120` NVFP4 + `>= 16–32 GB` VRAM; incompatible with `sm_86` 6 GB. |

</details>

## Hardware, Documentation & References

| Component | Spec |
| :--- | :--- |
| **GPU / CPU** | RTX 3050 Laptop 6 GB (`5,826 MiB` usable, `sm_86`) · Intel i5-12450HX (`-t 8` / `-tb 12`) |
| **RAM / Storage / OS** | 20 GB DDR5 (`19.2 GB` ZRAM) · NVMe (`btrfs nodatacow`) · CachyOS, CUDA 13.x |

Full technical index: **[docs/README.md](docs/README.md)** (`scripts/`, `benchmarks/`, `engines/llama.cpp/`, `engines/kinetic/`, `docs/`).

- [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) · [ISTA-DASLab GSQ-RCO-GGUF](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF) · [RadixArk DFlash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) · [foobarbif DFlash2-GGUF](https://huggingface.co/foobarbif/Qwen4-35B-A3B-DFlash2-GGUF) · [Strata](https://modelscope.cn/models/strata-engine/Qwen4-35B-A3B-Strata) · [llama.cpp](https://github.com/ggml-org/llama.cpp)
