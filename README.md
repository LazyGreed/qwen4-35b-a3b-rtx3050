<div align="center">

# Qwen4-35B-A3B on a 6 GB Laptop GPU

**55B-parameter hybrid GDN + QSA + MoE + Engram inference on an RTX 3050 Laptop 6 GB: 70.37 mean / 71.43 peak tok/s (`rust_2k`), 91.48 tok/s code-edit peak, zero-cliff 32K continuous decode, and 192K deep-spill needle recall.**

[![128K Decode](./docs/assets/badges/decode-128k.svg)](#benchmarks)
[![256K Tiered](./docs/assets/badges/decode-256k.svg)](#benchmarks)
[![VRAM](./docs/assets/badges/vram.svg)](#architecture)
[![Quick Start](./docs/assets/badges/quick-start.svg)](#quick-start)
[![Quality](./docs/assets/badges/quality.svg)](#quality)

[Architecture & Mechanisms](docs/architecture.md) · [Benchmarking & Ledger](docs/benchmarking.md) · [Quick Start](#quick-start) · [Profiles](#profiles) · [Quality](#quality)

</div>

This repository packages a patched `engines/llama.cpp`, launch profiles, and verification harnesses for running `Qwen4-35B-A3B` (`35B` MoE / `3B` active across `256` experts × `40` layers, `30` Gated DeltaNet + `10` QSA layers, plus a `20.5B` lazy NVMe Engram table) inside `5,826 MiB` usable VRAM on Ampere `sm_86` (`PCIe Gen4 x8`, Core i5-12450HX, `20 GB` DDR5, NVMe `btrfs nodatacow`, CachyOS, CUDA 13.x). All throughput figures count **committed output tokens only**.

<a id="benchmarks"></a>
## Benchmarks

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/benchmarks-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="docs/assets/benchmarks-light.svg">
  <img alt="Qwen4-35B-A3B Benchmarks on RTX 3050 6 GB" src="docs/assets/benchmarks-light.svg">
</picture>

| Configuration | Context | Decode (`tg`) | Prefill (`pp`) | vs. Base | Notes |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **`IQ2_S-Slim2` + `DF2 Q4_0`** (`dio`, `mc3136`, `KV_RES=8192`, `32K+1024`) | **128K** | **`68.48 / 91.48`** | — | **14.3×** | `rust_1k` (`59.6%` acc) / **code-edit peak** (`80.4%` acc, `5,639 / 187 MiB` free) |
| **`IQ2_S-Slim2` + `DF2 Q4_0`** (`dio`, `mc2816`, `32K+1024` DynCtx) | **128K** | **`70.37 / 68.09`** *(peak `71.43 / 70.36`)* | — | **11.0×** | `rust_2k` (`dl=4.14`, `68.7%` acc, `5,357 MiB` VRAM) / `code_edit` (`dl=3.96`, `71.1%` acc) |
| **`IQ2_S-Slim2` + `DF2 Q4_0`** (`-bs`, async H2D ring, fast graph replay) | **128K** | **`68.49 / 67.55`** *(peak `70.56 / 71.69`)* | — | **10.7×** | `GGML_CUDA_MMF_DETERMINISTIC=1` hits `69.87 / 72.27` `code_edit`; `IQ4_NL` PLE adds `+4.40 tok/s` warm `rust_2k` |
| **`IQ2_S-Slim2` + `DF2 Q4_0`** (`dio`, `mc2528`, `VOCAB=32768`) | **128K** | **`85.18 tok/s`** | `422.5 tok/s` | **13.3×** | Code-edit peak (`n-max 7`) |
| **`Heretic-v2-GSQ-RCO-IQ2_S` + `DF2 Q4_0`** (`mc2816`, cal 41-wt) | **128K** | **`67.78 / 67.05`** *(peak `68.26 / 67.16`)* | — | **10.6×** | `6/6` quality PASS, `PPL 1.843`, `0/5` refusal |
| **`IQ2_S-Slim2` + Native MTP `shared-Q4_0`** (`mc2560`, `KV_RES=16K`, `L2-A`) | **128K** | **`63.64 / 63.83`** | — | **9.9×** | `59.89` warm 5-trial median; `5,535 / 291 MiB` free |
| **`IQ2_S-Slim2` + Native MTP `shared-Q2_K`** (`mc2816`, `MTP_N_CTX=8192`) | **128K** | **`59.96 / 58.48`** | — | **9.3×** | `-330 MiB` VRAM reclaimed (`401 MiB` headroom); GDN `n_r > 0` write guard |
| **`IQ2_S-Slim2` + `DEV_MODE=1` 32K Soak** (`32,768` continuous tok) | **128K** | **`49.495 tok/s`** | — | **7.7×** | Zero cliff at 16K spill (`49.45 → 49.79`), `0 MiB` VRAM drift, `RssAnon 1,429.8 MiB`, `83.6 °C` |
| **`IQ2_S-Slim2` + `DF2 Q4_0` Occupied Spill** (`16K / 32K / 64K / 128K / 192K`) | **256K** | **`44.76 / 45.64 / 39.70 / 37.63 / 30.23`** | `272.7 → 67.4` (`214.8` @ 192K) | **7.0×–4.7×** | Needle recall **PASS** at every depth through `201,873` occupied tokens (`5,561 MiB` VRAM) |
| **`IQ3_XXS` + `DF2 Q8_0`** (`mmap`, `mc1280`, `ub512`) | **128K** | **`37.26 tok/s`** | `336.7 tok/s` | **5.8×** | `99.6%` BF16 recovery |
| `Strata 0.1.75.1 Compact` + `MTP.strata` *(external control)* | **128K** | `16.60 / 23.80` | — | `2.6×` | `rust_2k` / `code_edit` |
| `UD-IQ3_XXS` + `MTP` *(initial 6 GB port)* | **256K** | `6.42 tok/s` | — | `1.0×` | Starting baseline |

<a id="architecture"></a>
## Architecture

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/architecture-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="docs/assets/architecture-light.svg">
  <img alt="Qwen4-35B-A3B 3-Tier Memory Architecture" src="docs/assets/architecture-light.svg">
</picture>

At `5,826 MiB` VRAM on `PCIe Gen4 x8`, `MoE sync_wait` (`21.7–32.5 ms/cyc`, ~65% of step time) dominates GPU compute. Four mechanisms drive the 11× speedup:

- **Speculative alignment (`attn_mix.cur` + dynamic draft vocab):** Tapping post-PLE `attn_mix.cur` instead of pre-PLE `hc_stream_mean` doubled DFlash2 mean accepted length (`2.21 → 4.14`, `+36.7%` TPS). Replacing static `32K` draft vocab truncation with `32K + 1,024` live context rows added `+4.0%` `rust_2k` and freed `16 MiB` VRAM.
- **PCIe synchronization & cache scheduling:** Stream-specific MoE sync, `cudaStreamQuery` DMA flush, mapped-memory doorbell + SpinWait, 41-layer weighted ClassLRU + S3-FIFO + cross-layer future-cone eviction (`L2-A`, `-6.4%` `mb/cyc`), and `40×256` heat-profile warm-start (`profiles/slim2_40x256_heat.prof`).
- **Ampere `sm_86` & lazy Engram reductions:** Backend sampling (`-bs`), 4 MiB pinned async H2D ring, fast-path multi-key CUDA graph replay, `LLAMA_MTP_N_CTX=8192` (`-330 MiB`), GDN `n_r > 0` write guard (`-30–60 MiB/step`), and `IQ4_NL` n-gram PLE quantization (`38.15 → 10.73 GiB`, cos `0.9973–0.9976`, `VmPin=0`).
- **Three-tier QSA KV spill:** `16K` QSA KV stays in VRAM (`LLAMA_KV_RESIDENT=16384`), freeing VRAM for `2,816 MiB` of MoE cache while cold pages spill cleanly to host RAM / `btrfs nodatacow` NVMe with Tier-0 overflow `-INFINITY` masking (`192K` needle recall PASS; full-attention logit parity at `>16K` spill not yet established).

- **Cache-aware MoE tail pruning (`LLAMA_MOE_TAIL_PRUNE`):** Keeps top-`K` experts plus VRAM-cached tail hits while zeroing cold tail misses into dedicated zero slots—reaching **`102.77 tok/s`** on `Slim2` (`10/10` `quality_check.py`, `PPL 1.813`), **`125.84 tok/s`** on `UD-IQ1_M` (`9/10`, `PPL 1.931`), and up to **`162.26 tok/s`** (`UD-IQ1_M` `k=4, tp=2`, aggressive quality tradeoff).

See **[docs/architecture.md](docs/architecture.md)** for full mechanistic analysis, negative results, and open directions.

<a id="quick-start"></a>
## Quick Start

```bash
# 1. Build vendored llama.cpp (Ampere SM 8.6)
git clone https://github.com/LazyGreed/qwen4-35b-a3b-rtx3050.git qwen4 && cd qwen4
scripts/build.sh

# 2. Download GSQ-RCO weights + DFlash2 drafter
mkdir -p "$HOME/qwen4/models/GSQ-RCO-IQ2_S" "$HOME/qwen4/models/DFlash2"
hf download ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF \
  Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00001-of-00002.gguf \
  ngram/Qwen4-35B-A3B-ngram-BF16.gguf --local-dir "$HOME/qwen4/models/GSQ-RCO-IQ2_S"
ln -sf ngram/Qwen4-35B-A3B-ngram-BF16.gguf \
  "$HOME/qwen4/models/GSQ-RCO-IQ2_S/Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00002-of-00002.gguf"
hf download foobarbif/Qwen4-35B-A3B-DFlash2-GGUF \
  dflash2-Qwen4-35B-A3B-Q8_0.gguf --local-dir "$HOME/qwen4/models/DFlash2"

# 3. Launch OpenAI-compatible server (http://127.0.0.1:8080/v1, model="qwen4")
DEV_MODE=1 ./scripts/launch.sh 128k-iq2s-dflash2   # ~51–55 tok/s, <=2 GiB RssAnon, 14.4 GiB RAM free
./scripts/launch.sh 128k-iq2s-dflash2              # 128K Slim2 + DFlash2 Q4_0
./scripts/launch.sh 256k-spill                     # 256K tiered 16K resident KV + NVMe spill
```

<a id="profiles"></a>
### Launch Profiles (`scripts/launch.sh`)

All profiles run `-t 8 -tb 12 --flash-attn on --load-mode mmap --lazy-mode on -np 1`:

| Profile | Model | Ctx | KV | Speculative | MoE Cache | Key Env / Flags |
| :--- | :---: | :---: | :---: | :--- | :---: | :--- |
| **`128k-iq2s-dflash2`** | `Slim2` / `Slim` / `IQ2_S` | `128K` | `q4_0` | `DF2 Q4_0` (`n-max 7`) | `2528 / 2432 / 1792 MiB` | `-bs`, `ub 256`, `KV_DYNAMIC`, `ECOSPEC`, `32K+1024`, `HYBRID_COPY`, `MULTI_KEY`, `FAST_REPLAY`, `MOE_DOORBELL`, `MOE_PROFILE_LOAD` |
| **`mtp-l2a`** | `Slim2` | `128K` | `q4_0` | `MTP 1207 shared-Q4_0` (`n-max 3`) | `3072 MiB` (`-ncmoe 41`) | `-bs`, `KV_RES=8K`, `MTP_N_CTX=8192`, `L2-A`, `FAST_REPLAY`, `MOE_DOORBELL`, `MOE_PROFILE_LOAD` |
| **`256k-spill`** | `Slim2` | `256K` | `q4_0` | `DF2 Q4_0` (`n-max 7`) | `2816 MiB` (`-ncmoe 41`) | `-bs`, `KV_RES=16K`, `KV_SPILL_DIR=/tmp/qsa_spill`, `L2-A`, `ECOSPEC`, `32K+1024`, `FAST_REPLAY` |
| **`heretic-l2a`** | `Heretic-v2` | `128K` | `q4_0` | `DF2 Q4_0` (`n-max 7`) | `2816 MiB` (`-ncmoe 41`) | `-bs`, `KV_RES=16K`, `L2-A`, `ECOSPEC`, `32K+1024`, calibrated 41-wt `HERETIC_V2_MOE_WEIGHTS` |
| **`128k-dflash2`** | `IQ3_XXS` | `128K` | `q4_0` | `DF2 Q8_0` (`p_min 0.80`) | `1280 MiB` (`-ncmoe 40`) | `b 2048`, `ub 512`, draft `ub 128` |
| **`256k-iq2s-dflash2`** | `IQ2_S` | `256K` | `q4_0` | `DF2 Q4_0` (`p_min 0.80`) | `512 MiB` (`-ncmoe 40`) | `ub 128` |
| **`256k-dflash2` / `256k-mtp` / `256k`** | `IQ3_XXS` / Any | `256K` | `q4_0` | `DF2` / `MTP` / Off | `256` / `320 MiB` / 2L | `ub 128` |
| **`quality` / `balanced` / `fast`** | Any | `64K/32K/16K` | `q8_0` | `MTP` (`n-max 2`) | 2 / 4 / 6 layers | `ub 128`, `-ncmoe 38 / 36 / 34` |

<a id="quality"></a>
## Quality & Verification

| Suite | `GSQ-RCO` (`Slim2`) | `Strata Compact` | Reference | Runner |
| :--- | :---: | :---: | :--- | :--- |
| **Quality Parity** | **10/10 PASS** (`quality_check.py`, post-cleanup clean build; `Slim2` `PPL 1.930`; `Heretic-v2` `1.843`, `0/5` refusal) | — | `16K` / `96K` / `192K` needle recall **PASS** *(recall only; full-attention parity at >16K unverified)* | `scripts/quality_check.py` |
| **BFCL v4** *(smoke)* | **100.0%** | **100.0%** | `82.1%` *(F16 n-gram)* | `scripts/bench_suite.py` |
| **LiveCodeBench v6** *(smoke)* | **100.0%** | `50.0%` | `70.86%` BF16 · `71.24%` `IQ3_XXS` · `68.38%` `IQ2_S` | `scripts/eval_lcb_v6.py` |
| **ContextBench** *(256K NIAH)* | **100.0%** | **100.0%** | — | `scripts/bench_suite.py` |

Full measurement protocol, occupied-context sweep (`16K`–`192K`), and SHA-256 checkpoint fingerprints live in **[docs/benchmarking.md](docs/benchmarking.md)**.

## References

[Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) · [ISTA-DASLab GSQ-RCO-GGUF](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF) · [RadixArk DFlash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) · [foobarbif DFlash2-GGUF](https://huggingface.co/foobarbif/Qwen4-35B-A3B-DFlash2-GGUF) · [Strata](https://modelscope.cn/models/strata-engine/Qwen4-35B-A3B-Strata) · [llama.cpp](https://github.com/ggml-org/llama.cpp)
