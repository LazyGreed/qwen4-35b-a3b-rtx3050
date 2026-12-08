<div align="center">

# Qwen4-35B-A3B on a 6 GB Laptop GPU

**63.64 tok/s sustained `rust_2k` (Native MTP `shared-Q4_0`, L2-A Lightcone-MoE), 85.18 tok/s peak on a single 6 GB RTX 3050 Laptop**<br>
**71.69 tok/s at 256K capacity (`45.64 → 34.22 tok/s` genuinely occupied 16K–192K NVMe spill)**

[![128K Decode](./docs/assets/badges/decode-128k.svg)](#benchmarks)
[![256K Tiered](./docs/assets/badges/decode-256k.svg)](#benchmarks)
[![VRAM](./docs/assets/badges/vram.svg)](#architecture)
[![Quick Start](./docs/assets/badges/quick-start.svg)](#quick-start)
[![Quality](./docs/assets/badges/quality.svg)](#quality)

[Benchmarks](#benchmarks) · [Quick Start](#quick-start) · [Architecture](#architecture) · [Profiles](#profiles) · [Quality](#quality) · [Docs](docs/README.md)

</div>

> Measured on one laptop: RTX 3050 Laptop 6 GB (`5,826 MiB` usable, `sm_86`), Core i5-12450HX, 20 GB DDR5, NVMe SSD, CachyOS. Committed output tokens only (`HEAD=050ce5f`, Phase 3A/3B).

## Benchmarks

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/benchmarks-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="docs/assets/benchmarks-light.svg">
  <img alt="Qwen4-35B-A3B Phase 3A/3B Benchmarks on RTX 3050 6 GB" src="docs/assets/benchmarks-light.svg">
</picture>

| Configuration | Context | Decode (`tg`) | Prefill (`pp`) | Speedup | Notes |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **`IQ2_S-Slim2` + `DF2 Q4_0`** (`dio`, `mc2528`, `VOCAB=32768`) | **128K** | **`85.18 tok/s`** | `422.5 tok/s` | **13.3×** | Code-edit peak (`n-max 7`) |
| **`IQ2_S-Slim2` + `DF2 Q4_0`** (`256K` Tiered 16K QSA KV, `mc2816`) | **256K** | **`71.69` / `53.54`** | `269.3 tok/s` (35K) | **11.2×** | `code_edit` (`73.44%` acc / `4.44` len) / `rust_2k`; `128K mc3072`: `55.87 / 62.98` (`90.93%` MoE hit, `270.63 GB/s`) |
| **`IQ2_S-Slim2` + Native MTP `shared-Q4_0`** (`mc2560`, `KV_RES=16K`, `dio`) | **128K** | **`62.65` / `63.83`** | — | **9.8×** | **New all-time `rust_2k` record** (`+5.06` vs Wave 14 `57.59`, `77.03%` acc / `2.54` len); `code_edit` `83.90%` / `2.68` len; `5,535 / 291 MiB` free |
| **`IQ2_S-Slim2` + Native MTP `shared-Q2_K`** (`mc2816`, `KV_RES=16K`, `dio`) | **128K** | **`60.92` / `61.39`** | — | **9.5×** | `rust_2k` (`75.99%` / `2.52` len) / `code_edit` (`82.96%` / `2.66` len); FlashHead (`4.95 MiB`, `C=1024, M=243`) shaves `~0.60 ms` sync (`+1.44 t/s` `code_edit` @ `mc2304`) |
| **`Heretic-v2-GSQ-RCO-IQ2_S`** (`DF2 Q4_0`, `mc2816`, `KV_RES=16K`, `dio`, cal 41L) | **128K** | **`56.37 / 70.54`** | `85.45 / 345.37` | **8.8× / 11.0×** | `rust_2k` (`52.87%` / `2.77` len) / `code_edit` (**`+5.35` / `+8.21%`** vs uncal `65.19`, `72.76%` / `4.22` len, `eff_bw 284.61 GB/s`, boot `5,557 / 269 MiB` free); **`6/6` PASS**, **`PPL 1.843`**, **`0/5` refusal**; MTP `Q2_K` (`mc2304`): `56.32 / 58.23` |
| **`IQ2_S-Slim2` + `DF2 Q4_0`** (`DEV_MODE=1`, `mmap`, `mc2528`) | **128K** | **`50.94 / 54.79`** | `383.0 tok/s` | **7.9× / 8.5×** | `RssAnon 1,152 MiB`, `14.4 GiB` avail (`32 MiB` pinned ring) |
| **`IQ2_S-Slim2` + `DF2 Q4_0` Spilled Long-Context** (`35K / 65K / 96K` occ) | **256K** | **`39.52 / 38.52 / 36.42`** | `269.28 / 173.85 / 132.25` | **6.2×–5.7×** | GPU `k_stage`/`v_stage` + zero dead trigger upload (`+51.5%` @ `35K` vs `26.09`); `96K` `1.5 GiB` NVMe spill, `5,561 / 265 MiB` free, needle `KEY_96K` **PASS** |
| **`IQ3_XXS` + `DF2 Q8_0`** (`mmap`, `mc1280`, `ub512`) | **128K** | **`37.26 tok/s`** | `336.7 tok/s` | **5.8×** | `99.6%` BF16 recovery |
| `Strata 0.1.75.1 Compact` + `MTP.strata` (`128K`, `q4_0`, external control) | **128K** | `16.60 / 23.80` | — | `2.6×` | `rust_2k` / `code_edit`; our `Slim2` MTP `62.65` / DF2 `71.69` is **3.77× / 3.01× faster** |
| `UD-IQ3_XXS` + `MTP` (original baseline) | **256K** | `6.42 tok/s` | — | `1.0×` | Initial 6 GB port |

### P0 Genuinely Occupied Context Sustained Throughput

**Configured capacity** (`-c 262144`) is kept strictly separate from **genuinely occupied context** (`tokens_cached + prompt_n`). Measured on `Slim2 + DFlash2 Q4_0`, `L2-A`, `KV_RES=16K`, `256K` NVMe spill, `mc2816`, `512` committed output tokens per depth ([`benchmarks/occupied_context_sweep.json`](benchmarks/occupied_context_sweep.json)):

| Target Depth | Occupied Context | Sustained `tg` | Prefill `pp` | DFlash2 Acc | Needle Recall | VRAM Used / Free | `RssAnon` | Notes |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **16K** | `16,947` tok | **`44.76 tok/s`** | `272.7 tok/s` | `51.6%` | **PASS** | `5579 / 247 MiB` | `2069.8 MiB` | `NVMe 1440 MiB`, `splits=52` |
| **32K** | `33,801` tok | **`45.64 tok/s`** | `167.3 tok/s` | `50.5%` | **PASS** | `5583 / 243 MiB` | `1541.6 MiB` | `NVMe 1440 MiB`, `splits=54` |
| **64K** | `67,419` tok | **`39.70 tok/s`** | `82.5 tok/s` | `54.5%` | **PASS** | `5595 / 231 MiB` | `691.1 MiB` | `NVMe 1440 MiB`, `splits=54` |
| **128K** | `132,865` tok | **`37.63 tok/s`** | `67.4 tok/s` | `52.3%` | **PASS** | `5557 / 269 MiB` | `761.4 MiB` | `MoE hit 83.11%`, `NVMe 1440 MiB`, `splits=52` |
| **192K** | `198,565` tok | **`34.22 tok/s`** | `34.8 tok/s` | `52.0%` | **FAIL** @100K spill | `5581 / 245 MiB` | `587.1 MiB` | `NVMe 1440 MiB`, `splits=52` |

## Quick Start

```bash
# 1. Build vendored llama.cpp (CUDA SM 8.6)
git clone https://github.com/LazyGreed/qwen4-35b-a3b-rtx3050.git qwen4 && cd qwen4
scripts/build.sh
```

```bash
# 2. Download GSQ-RCO weights + DFlash2 drafter (or requantize DFlash2 Q8_0 -> Q4_0)
mkdir -p "$HOME/qwen4/models/GSQ-RCO-IQ2_S" "$HOME/qwen4/models/DFlash2"
hf download ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF   Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00001-of-00002.gguf   ngram/Qwen4-35B-A3B-ngram-BF16.gguf --local-dir "$HOME/qwen4/models/GSQ-RCO-IQ2_S"
ln -sf ngram/Qwen4-35B-A3B-ngram-BF16.gguf "$HOME/qwen4/models/GSQ-RCO-IQ2_S/Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00002-of-00002.gguf"
hf download foobarbif/Qwen4-35B-A3B-DFlash2-GGUF dflash2-Qwen4-35B-A3B-Q8_0.gguf --local-dir "$HOME/qwen4/models/DFlash2"
```

```bash
# 3. Launch OpenAI-compatible server (http://127.0.0.1:8080/v1, model="qwen4")
DEV_MODE=1 ./scripts/launch.sh 128k-iq2s-dflash2   # 50.94/54.79 tok/s, 1,152 MiB RssAnon, 14.4 GiB avail
./scripts/launch.sh 128k-iq2s-dflash2              # 128K Slim2 + mc2528 + VOCAB=65536 + 40L weighted MoE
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
- **Phase 3A Tiered 16K QSA KV + 256K NVMe Spill (`050ce5f`):** `LLAMA_KV_RESIDENT=16384` + `LLAMA_KV_SPILL_DIR` unlocks `mc2816` (`71.69 tok/s` short-prompt `code_edit` @ 256K; `mc3072` `90.93%` MoE hit / `270.63 GB/s` @ 128K) and sustains **`39.52 / 38.52 / 36.42 tok/s`** at `35K / 65K / 96K` occupied via GPU `k_stage`/`v_stage` + zero dead trigger upload (`1.5 GiB` NVMe spill, `KEY_96K` needle **PASS**).
- **Phase 3B Native MTP & DFlash2:** Native MTP `shared-Q4_0` (`mc2560`, `n_max=2`) sets a **new all-time `rust_2k` record at `62.65 tok/s`** (`63.83` `code_edit`, `5,535 / 291 MiB` free); `shared-Q2_K` (`mc2816`) hits `60.92 / 61.39 tok/s` with optional FlashHead (`4.95 MiB`, `C=1024, M=243`, `+1.44 tok/s` `code_edit` @ `mc2304`). GPU-only DFlash2 `Q4_0` (`222.78 MiB`, `1.35 ms/cyc`, `LLAMA_ECOSPEC=1`, `n-max 7`) hits `71.69` @ 256K and `85.18 tok/s` peak (`VOCAB=32768`).
- **Centurion GPU Pipeline + Abliterated `Heretic-v2`:** 41-layer weighted ClassLRU + S3-FIFO + pinned ids D2H (`Slim2` + calibrated `Heretic-v2` 41-float weights in `launch.sh`), shrunk Multi-Key CUDA graphs, `LLAMA_HYBRID_COPY=1`, GDN replay fusion, 16-lane MMVQ. Calibrated `Heretic-v2-GSQ-RCO-IQ2_S` (`DF2 Q4_0`, `mc2816`, `KV_RES=16K`, `dio`) achieves **`56.37 / 70.54 tok/s`** (`rust_2k` / `code_edit`, **`+5.35 tok/s` / `+8.21%`** vs uncal `65.19`, `eff_bw 284.61 GB/s`, boot `5,557 / 269 MiB` free), **`6/6` PASS**, **`PPL 1.843`**, **`0/5` refusal**, and FlashHead `heretic-v2-c1024-m243.fh.gguf` (`4.95 MiB`, `mean_cos=0.5226`).

<a id="profiles"></a>
## Launch Profiles

All profiles in `scripts/launch.sh` run `-t 8 -tb 12 --flash-attn on --load-mode mmap --lazy-mode on -np 1`:

| Profile | Model | Ctx | KV | Speculative | GPU MoE Cache | Extra Flags / Env |
| :--- | :---: | :---: | :---: | :--- | :---: | :--- |
| **`128k-iq2s-dflash2`** | `Slim2` / `Slim` / `IQ2_S` | `131072` | `q4_0` | GPU-only `DF2 Q4_0` (`n-max 7`, `p_min 0.00`) | `2,528` / `2,432` / `1,792 MiB` | `ub 256`, `KV_DYNAMIC`, `ECOSPEC`, `VOCAB=65536`, 40L `MOE_CACHE_WEIGHTS`, `HYBRID_COPY`, `MULTI_KEY` |
| **`128k-dflash2`** | `IQ3_XXS` | `131072` | `q4_0` | `DFlash2 Q8_0` (`p_min 0.80`) | `1,280 MiB` (`-ncmoe 40`) | `b 2048`, `ub 512`, draft `ub 128` |
| **`256k-iq2s-dflash2`** | `IQ2_S` | `262144` | `q4_0` | `DFlash2 Q4_0` (`p_min 0.80`) | `512 MiB` (`-ncmoe 40`) | `ub 128` |
| **`256k-dflash2`** | `IQ3_XXS` | `262144` | `q4_0` | `DFlash2 Q8_0` | `256 MiB` (`-ncmoe 41`) | `ub 128` |
| **`256k-mtp`** | `IQ3_XXS` | `262144` | `q4_0` | Built-in `MTP` (`n-max 2`) | `320 MiB` (`-ncmoe 41`) | `ub 128`, `-ctkd/-ctvd q4_0` |
| **`256k`** | Any | `262144` | `q4_0` | Off | 2 layers (`-ncmoe 38`) | `ub 128` |
| **`quality` / `balanced` / `fast`** | Any | `64K`/`32K`/`16K` | `q8_0` | Built-in `MTP` (`n-max 2`) | 2 / 4 / 6 layers | `ub 128`, `-ncmoe 38`/`36`/`34` |

<a id="quality"></a>
## Quality & Verification

Evaluated on `Slim2` (`scripts/quality_check.py`) and official Qwen4 thinking sampling (`temp=1.0`, `top_p=0.95`, `top_k=20`, `max_tokens=32768`):

| Benchmark | `llama.cpp` `GSQ-RCO` (`Slim2`) | `Strata Compact` | Official / BF16 Reference | Runner |
| :--- | :---: | :---: | :--- | :--- |
| **Quality Parity** (`Slim2` / `Heretic-v2`) | **6/6 PASS** (`Slim2` `PPL 1.930`; **`Heretic-v2` `PPL 1.843`, `0/5` refusal**) | — | `needle@16K` (`--no-thinking`): `52.39 t/s`; `96K` spill needle `KEY_96K` (`CENTURION-96K-OK`) **PASS** | `scripts/quality_check.py` |
| **BFCL v4** | **100.0%** *(smoke)* | **100.0%** *(smoke)* | `82.1%` *(community F16 n-gram)* | `scripts/bench_suite.py` |
| **LiveCodeBench v6** | **100.0%** *(smoke)* | `50.0%` *(failed `min_ops`)* | `70.86%` BF16 · `71.24%` `IQ3_XXS` · `68.38%` `IQ2_S` | `scripts/eval_lcb_v6.py` |
| **ContextBench** *(256K NIAH)* | **100.0%** (`192 tok/s` pp) | **100.0%** (`424.7 tok/s` pp) | — | `scripts/bench_suite.py` |

## Engineering Notes

<details>
<summary>14 verified fixes and negative results on RTX 3050 6 GB + 20 GB RAM</summary>

| Finding | Impact / Fix |
| :--- | :--- |
| **40-layer `MOE_CACHE_WEIGHTS` + telemetry** | Per-layer miss weighting across `2,528 MiB` raises MoE hit rate to `90.33%` (`57.59 tok/s` 2K Rust median). |
| **ClassLRU + S3-FIFO + pinned ids D2H** | Verify-batch hit weighting, cold demotion, and pinned ids cut MoE PCIe traffic `-10.5%` (`62.17 MB/cyc`, `256.5 GB/s` eff BW). |
| **Shrunk CUDA graph `node_properties`** | Fixed false EcoSpec warmup resets on variable draft/verify shapes (`TGT 30.98 ms = 28.58 async + 2.40 sync`). |
| **GPU-only DFlash2 `Q4_0` (`1.35 ms/cyc`)** | `222.78 MiB` drafter with `1.0×` scale skip; `VOCAB=65536` hits `68.40 tok/s` median (`VOCAB=32768` peaks `85.18 tok/s`). |
| **`DEV_MODE=1` cgroup (`11G/12G`)** | `Slim2` `mmap` + `32 MiB` pinned ring locks `1,152 MiB` `RssAnon`, leaving `14.4 GiB` RAM + `235 MiB` VRAM free at `50.94 / 54.79 tok/s`. |
| **`IQ2_S` vs `IQ3_XXS` on 20 GB RAM** | `IQ2_S` (`~11.4 GB` CPU) avoids `NV_ERR_NO_MEMORY` DMA starvation; `IQ3_XXS` (`15.54 GB`) pushes `buff/cache` to `13.8 GiB`. |
| **256K + MTP OOM fix** | Capping MTP `n_ubatch <= 8`, `-ncmoe 41`, and `-ctkd/-ctvd q4_0` in `common/speculative.cpp` fits in `5.31 GiB`. |
| **Looped `T=3` CUDA OOM fix** | Scoped `>= 16 MiB` host-weight scratch copies per graph split in `ggml-backend.cpp` (`7/7` exact match). |
| **Avoid `-ctk/-ctv iq4_nl`** | Saves `110 MiB` VRAM but drops decode `50.09 → 27.58 tok/s`; stick to `q4_0`. |
| **Avoid `-ub 512` at 256K** | Adds `+402 MiB` VRAM and OOMs at 256K; safe at 128K (`422.2 tok/s` pp). |
| **Avoid Strata + MTP on 6 GB** | `MTP.strata` (`358 MiB`) steals `282 MiB` from GPU cache and slows Strata `28.0 → 25.4 tok/s`. |
| **Avoid `prefetch-depth 2` / `cpu-share > 0`** | Either hung or regressed decode on this laptop; `ngram-map-k4v` stacking also hung. |
| **Avoid `MemoryMax=8G` cgroup** | Thrashes `mmap` down to `5.76 tok/s`; `11G/12G` holds `50.94+ tok/s`. |
| **Skip Blackwell-only engines** | Basalt / qwengine require `sm_120` NVFP4 + `>= 16–32 GB` VRAM; incompatible with `sm_86` 6 GB. |

</details>

## Hardware, Documentation & References

| Component | Spec |
| :--- | :--- |
| **GPU / CPU** | RTX 3050 Laptop 6 GB (`5,826 MiB` usable, `sm_86`, `79.7–86.6 °C @ 74.7–86.7 W`) · Intel i5-12450HX (`-t 8` / `-tb 12`) |
| **RAM / Storage / OS** | 20 GB DDR5 (`19.2 GB` ZRAM) · NVMe (`btrfs nodatacow`) · CachyOS, CUDA 13.x |

Full technical index: **[docs/README.md](docs/README.md)** (`scripts/`, `benchmarks/`, `engines/llama.cpp/`, `engines/kinetic/`, `docs/`).

- [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) · [ISTA-DASLab GSQ-RCO-GGUF](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF) · [RadixArk DFlash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) · [foobarbif DFlash2-GGUF](https://huggingface.co/foobarbif/Qwen4-35B-A3B-DFlash2-GGUF) · [Strata](https://modelscope.cn/models/strata-engine/Qwen4-35B-A3B-Strata) · [llama.cpp](https://github.com/ggml-org/llama.cpp)
