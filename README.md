<div align="center">

# Qwen4-35B-A3B on a 6 GB Laptop GPU

**Run a 57-billion-parameter frontier AI model at up to `50.85 tok/s` decode and `422.2 tok/s` prefill at `128K` context — or `30.85 tok/s` at full `256K` context — on a single 6 GB RTX 3050 laptop.**

[![GPU](https://img.shields.io/badge/GPU-RTX_3050_Laptop_6GB-76B900?style=flat-square&logo=nvidia&logoColor=white)](#hardware)
[![128K Decode](https://img.shields.io/badge/128K_Decode-50.85_tok%2Fs-16A34A?style=flat-square)](#speed-leaderboard-128k--256k)
[![128K Prefill](https://img.shields.io/badge/128K_Prefill-422.2_tok%2Fs-0891B2?style=flat-square)](#speed-leaderboard-128k--256k)
[![256K Decode](https://img.shields.io/badge/256K_Decode-30.85_tok%2Fs-2563EB?style=flat-square)](#speed-leaderboard-128k--256k)
[![BF16 Recovery](https://img.shields.io/badge/BF16_Recovery-96.8%25–99.6%25-7C3AED?style=flat-square)](#verified-benchmarks)
[![License](https://img.shields.io/badge/Model_License-Apache_2.0-F59E0B?style=flat-square)](https://huggingface.co/Qwen/Qwen4-35B-A3B)

[How It Works](#-how-does-a-57b-ai-fit-in-6-gb-vram) • [Quick Start](#-quick-start-3-steps) • [Speed Leaderboard](#-speed-leaderboard-128k--256k) • [Profiles](#-launch-profiles) • [Benchmarks](#-verified-benchmarks) • [Docs Index](docs/README.md)

</div>

> **Scope & Honesty:** Every number in this repository is measured directly on **one real laptop** (RTX 3050 Laptop 6 GB, Intel i5-12450HX, 20 GB DDR5 RAM, NVMe SSD, CachyOS). Nothing is extrapolated from server GPUs or marketing charts.

---

## 🧠 How Does a 57B AI Fit in 6 GB VRAM?

If you are completely new to local AI, a normal 57-billion-parameter model takes **~114 GB of GPU memory** (two $30,000 datacenter GPUs). **Qwen4-35B-A3B** + this repo's tuning splits the model cleanly across the three tiers of memory your laptop already has:

![How a 57B Frontier Model Fits on a 6 GB Laptop GPU](docs/assets/architecture-6gb.svg)

**In plain English — the 5 tricks that push this to `48 tok/s`:**
1. **Only 3B parameters wake up per word:** Qwen4 has 256 specialist sub-networks ("experts") per layer, but each token only activates **8 experts** — so CPU RAM reads a fraction of the weights per word.
2. **128K "Smart Zone" Context (`-c 131072 -ctk q4_0 -ctv q4_0`):** Shrinking context from 256K to 128K halves the 4-bit KV cache (`1.41 → ~0.70 GiB`), freeing **~720 MiB of pure VRAM** without hurting real-world agent workflows.
3. **1.4–1.66 GiB Dynamic Hot-Expert GPU Cache (`--moe-cache-mib 1408..1664`):** Feeds that freed VRAM straight into `llama.cpp`'s dynamic expert cache—beating static layer pinning (`-ncmoe`) by **+7.7 to +19 tok/s** for less VRAM.
4. **DFlash2 Speculative Drafting + Confidence Cutoff (`--spec-draft-p-min 0.80`):** A tiny 412 MiB helper model guesses 3 tokens in parallel on the GPU and trims low-confidence tail guesses so CPU MoE stops wasting cycles on rejected tokens (**88–91% acceptance**, zero quality loss).
5. **`-ub 512 -tb 12` Prefill Unlock:** Fits cleanly at 128K (`407 MiB` VRAM free) and boosts long-prompt prefill **7.3×** (`57.6 → 422.2 tok/s`).

---

## ⚡ Quick Start (3 Steps)

### 1. Clone & build the patched `llama.cpp` engine (CUDA SM 8.6)
```bash
git clone https://github.com/LazyGreed/qwen4-35b-a3b-rtx3050.git qwen4
cd qwen4
scripts/build.sh
```

### 2. Download weights (`GSQ-RCO-IQ2_S` for 48 tok/s, or `GSQ-RCO-IQ3_XXS` for 99.6% BF16 recovery) + `DFlash2 Q8_0`
```bash
# Option A (Recommended for 20 GB RAM): GSQ-RCO-IQ2_S (13.39 GB, 96.8% BF16 recovery, 45.9–48.0 tok/s @ 128K)
mkdir -p "$HOME/qwen4/models/GSQ-RCO-IQ2_S" "$HOME/qwen4/models/DFlash2"
hf download ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF   Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00001-of-00002.gguf   ngram/Qwen4-35B-A3B-ngram-BF16.gguf   --local-dir "$HOME/qwen4/models/GSQ-RCO-IQ2_S"
ln -sf ngram/Qwen4-35B-A3B-ngram-BF16.gguf   "$HOME/qwen4/models/GSQ-RCO-IQ2_S/Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00002-of-00002.gguf"

# Option B (Near-lossless coding): GSQ-RCO-IQ3_XXS (15.54 GB, 99.6% BF16 recovery, 37.3 tok/s @ 128K)
# Replace IQ2_S with IQ3_XXS above (shares the exact same n-gram shard).

# DFlash2 Q8_0 drafter (412 MiB)
hf download foobarbif/Qwen4-35B-A3B-DFlash2-GGUF   dflash2-Qwen4-35B-A3B-Q8_0.gguf   --local-dir "$HOME/qwen4/models/DFlash2"
```

### 3. Launch the OpenAI-compatible API server
```bash
# Rust-dev / multitasking mode (128K ctx, 1.26 GiB locked RAM, ~13.4 GiB avail for cargo, 48.3 tok/s):
DEV_MODE=1 ./scripts/launch.sh 128k-iq2s-dflash2

# Default 128K mmap (50.09 tok/s warm, 379 MiB VRAM free, ~13.6 GiB avail RAM):
./scripts/launch.sh 128k-iq2s-dflash2

# Peak benchmark / chat-only mode (50.85 tok/s warm, 319 tok/s pp — pins 12 GiB RAM):
./scripts/launch.sh 128k-iq2s-dflash2 --load-mode dio

# Near-lossless coding (128K ctx, IQ3_XXS 99.6% BF16 recovery, 37.3 tok/s decode, 337 tok/s prefill):
QUANT=GSQ-RCO-IQ3_XXS ./scripts/launch.sh 128k-dflash2
```
Open `http://127.0.0.1:8080` for the built-in chat UI, or point any OpenAI-compatible client (Cursor, Cline, OpenClaw, Python `openai`) at `http://127.0.0.1:8080/v1` with `model="qwen4"`.

---

## 📈 Speed Leaderboard (128K & 256K)

All measurements below are taken directly on the exact same **RTX 3050 Laptop 6 GB** (`i5-12450HX`, `20 GB DDR5`, `q4_0`/`int4` KV cache):

![Warm Decode Speed Progression on RTX 3050 6 GB](docs/assets/speed-256k.svg)

| Stack & Context | BF16 Recovery | VRAM Used (Free) | Cold → Warm `tg` | Long-Code `pp` | Accept Rate | Speedup |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`GSQ-RCO-IQ2_S` + `DF2 Q4_0` (`128K`, `mc1792`, `dio`)** | `96.8%` | `5,447 MiB` (`379`) | `48.8 →` **`50.85 tok/s`** | `318.9 tok/s` | `87.0%` | **7.92×** |
| **`GSQ-RCO-IQ2_S` + `DF2 Q4_0` (`128K`, `mc1792`, `mmap`)** | `96.8%` | `5,447 MiB` (`379`) | `45.6 →` **`50.09 tok/s`** | `250.5 tok/s` | `85–87%` | **7.80×** |
| **`GSQ-RCO-IQ2_S` + `DF2 Q4_0` (`128K`, `DEV_MODE=1`)** | `96.8%` | `5,447 MiB` (`379`) | `45.9 →` **`48.34 tok/s`** | `285.5 tok/s` | `87.0%` | **7.53×** |
| **`GSQ-RCO-IQ2_S` + `DFlash2` (`128K`, `mc1408`, `ub512`)** | `96.8%` | `5,419 MiB` (`407`) | `43.8 →` **`45.91 tok/s`** | **`422.2 tok/s`** | `84–88%` | **7.15×** |
| **`GSQ-RCO-IQ3_XXS` + `DFlash2` (`128K`, `mc1280`, `ub512`)** | **`99.6%`** | `5,419 MiB` (`407`) | `33.9 →` **`37.26 tok/s`** | `336.7 tok/s` | **`85–90%`** | **5.80×** |
| **`GSQ-RCO-IQ2_S` + `DF2 Q4_0` (`256K`, `mc512`, `ub128`)** | `96.8%` | `5,349 MiB` (`477`) | `30.2 →` **`30.85 tok/s`** | `162.5 tok/s` | **`84–94%`** | **4.81×** |
| `Strata Compact` (`256K`, `int4` KV, no drafter) | `89.3%*` | `5,201 MiB` (`625`) | `27.9 → 28.00 tok/s` | `352–425 tok/s` | — | `4.36×` |
| `GSQ-RCO-IQ3_XXS` + `DFlash2` (`256K`, `mc512`) | **`99.6%`** | `5,631 MiB` (`195`) | `18.6 → 25.07 tok/s` | `192.0 tok/s` | `69.1%` | `3.90×` |
| `GSQ-RCO-IQ3_XXS` + `MTP` (`256K`, `mc320`) | **`99.6%`** | `5,581 MiB` (`245`) | `12.0 → 21.64 tok/s` | `151.7 tok/s` | `87.4%` | `3.37×` |
| `UD-IQ3_XXS` + `MTP` (`256K` baseline) | — | `5,677 MiB` (`149`) | `3.0 → 6.42 tok/s` | — | `85.0%` | `1.00×` |

*\*Strata Compact's published metric is next-word agreement (`89.3%`, `3.69%` sure-answer flip, `2.13 bpw` avg) vs ISTA-DASLab's benchmark task recovery (`96.8%` `IQ2_S` / `99.6%` `IQ3_XXS`). On our local `--thinking` mini-LCB, Strata Compact scored `50%` vs `100%` on `GSQ-RCO`.*

---

## 🎛️ Launch Profiles

Run `./scripts/launch.sh <profile>` (all profiles use `-t 8 -tb 12`, `--flash-attn on`, `--load-mode mmap --lazy-mode on`):

| Profile | Model | Context | KV | Speculative | GPU MoE Cache | VRAM | Best For |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`128k-iq2s-dflash2`** *(recommended)* | `IQ2_S` | **128K** (`131072`) | `q4_0` | **DFlash2** (`p_min 0.80`) | `1,408 MiB` (`ub 512`) | `5.42 GiB` | **Fastest daily driver (`45.9 tok/s`, `422 pp`)** — add `--moe-cache-mib 1664 -ub 256` for **`48.0 tok/s`** |
| **`128k-dflash2`** | `IQ3_XXS` | **128K** (`131072`) | `q4_0` | **DFlash2** (`p_min 0.80`) | `1,280 MiB` (`ub 512`) | `5.42 GiB` | **Near-lossless coding (`99.6%` BF16, `37.3 tok/s`, `337 pp`)** |
| **`256k-iq2s-dflash2`** | `IQ2_S` | **256K** (`262144`) | `q4_0` | **DFlash2** (`p_min 0.80`) | `256 MiB` (`-ncmoe 39`) | `5.57 GiB` | **Fastest full 256K (`29.18 tok/s`)** — beats Strata Compact |
| **`256k-dflash2`** | `IQ3_XXS` | **256K** (`262144`) | `q4_0` | **DFlash2 Q8_0** | `256 MiB` (`-ncmoe 41`) | `5.35 GiB` | Full 256K with `99.6%` BF16 recovery (`479 MiB` VRAM free) |
| **`256k-mtp`** | `IQ3_XXS` | **256K** (`262144`) | `q4_0` | Built-in **MTP** | `320 MiB` (`-ncmoe 41`) | `5.58 GiB` | 256K (`21.64 tok/s`) without extra DFlash2 file |
| **`256k`** | Any | **256K** (`262144`) | `q4_0` | Off | 2 layers on GPU | `5.58 GiB` | Debugging / no speculation |
| **`quality` / `balanced` / `fast`** | Any | `64K` / `32K` / `16K` | `q8_0` | Built-in MTP | 2 / 4 / 6 layers | `~5.4 GiB` | 8-bit KV cache for short-to-mid sessions |

---

## 🏆 Verified Benchmarks

Evaluated with official Qwen4 thinking parameters (`temperature=1.0`, `top_p=0.95`, `top_k=20`, `max_tokens=32768`) against published [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) & [ISTA-DASLab GSQ-RCO](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF) references (`benchmarks/official-baselines.json`):

| Benchmark | `llama.cpp` `GSQ-RCO` (`--thinking`) | `Strata Compact` (`--thinking`) | Official / BF16 Ref | Source / Runner |
| :--- | :---: | :---: | :---: | :--- |
| **BFCL v4** *(tool calling)* | **100.0%** *(smoke)* | **100.0%** *(smoke)* | `82.1%` *(community F16 n-gram)* | `scripts/bench_suite.py` |
| **LiveCodeBench v6** | **100.0%** *(smoke)* | `50.0%` *(failed `min_ops`)* | `70.86%` BF16 · `71.24%` `IQ3_XXS` · `68.38%` `IQ2_S` | `scripts/eval_lcb_v6.py` |
| **HumanBench** *(Python synth)* | **100.0%** *(smoke)* | **100.0%** *(smoke)* | *Unpublished* | `scripts/bench_suite.py` |
| **ReviewBench** *(bug localization)* | **100.0%** *(smoke)* | **100.0%** *(smoke)* | *Unpublished* | `scripts/bench_suite.py` |
| **ContextBench** *(NIAH @ 256K)* | **100.0%** (`192 tok/s` pp) | **100.0%** (`424.7 tok/s` pp) | *Unpublished* | `scripts/bench_suite.py` |
| **Terminal-Bench 4.1** | *Private AA suite (`harbor 0.28` wired for TB 2.1)* | — | `21.2%` *(Artificial Analysis)* | [Qwen4 HF Card](https://huggingface.co/Qwen/Qwen4-35B-A3B) |
| **DeepSWE v1.1** | *Docker launcher wired* | — | `61.8%` | [Qwen4 HF Card](https://huggingface.co/Qwen/Qwen4-35B-A3B) |

---

## 🛠️ Engineering Fixes & What Did NOT Work

Real lessons learned so you don't waste hours hitting the same walls:

- **Dynamic `--moe-cache-mib` beats static `-ncmoe` by +7.7 to +19 tok/s:** Pinning 3 whole MoE layers (`-ncmoe 37 + mc256`, `4,951 MiB`) only hit `29.0 tok/s`, while putting that same VRAM into `--moe-cache-mib 1024..1664` (`-ncmoe 40`) hit **`36.7–48.0 tok/s`** by caching the hottest experts across all 40 layers.
- **Set `--spec-draft-p-min 0.80` on low-VRAM CPU-offloaded MoE:** Truncates low-confidence DFlash2 tail guesses before verification, lifting acceptance from `69% → 88–91%` and decode speed by `+2.6 tok/s` with zero quality loss.
- **Why `IQ2_S` (`13.39 GB`) stops intermittent `NV_ERR_NO_MEMORY` hangs on 20 GB RAM:** `IQ3_XXS` (`15.54 GB`) exceeds the ~13–14 GiB available system RAM once all 40 layers fault in, pushing `buff/cache` to `13.8 GiB` and starving NVIDIA's `NV01_MEMORY_SYSTEM` DMA allocator (`system_mem.c:555`). `IQ2_S` fits cleanly in RAM (~11.4 GB CPU side) with zero ZRAM thrash.
- **Fixed: 256K + MTP OOM on 6 GB VRAM (`engines/llama.cpp/common/speculative.cpp`):** Capping MTP `n_ubatch <= 8` + `-ncmoe 41` (Qwen4 has 41 MoE layers including `blk.40`) + `-ctkd q4_0 -ctvd q4_0` unlocked 256K + MTP in `5.31 GiB` VRAM.
- **Fixed: T=3 Looped Qwen4 5.3 GiB CUDA OOM (`engines/llama.cpp/ggml/src/ggml-backend.cpp`):** Scoped large (`>= 16 MiB`) host-weight scratch copies per graph split (`7/7` exact token match on RTX 3050).
- **Quantize `DFlash2` `Q8_0 → Q4_0` (`-188 MiB` VRAM, +2.1 tok/s):** `llama-quantize --allow-requantize` shrinks DFlash2 from `412 → 223 MiB` with `87–94%` acceptance, freeing 188 MiB straight into `--moe-cache-mib` (`50.09 tok/s` @ 128K, `30.85 tok/s` @ 256K).
- **Use `DEV_MODE=1` when compiling Rust (`cargo build`):** Under `mmap`, `128k-iq2s-dflash2` locks only **`1.26 GiB` private RAM (`RssAnon`)** and leaves **`13.4 GiB` available** for `rustc` (`48.34 tok/s`). Avoid `--load-mode dio` during builds (pins `12.1 GiB`, leaving only `2.7 GiB`), and never cap cgroups below `11.5 GiB` (`MemoryMax=8G` thrashes NVMe to `5.76 tok/s`).
- **Avoid `-ctk iq4_nl -ctv iq4_nl`:** Saves 110 MiB VRAM but drops decode `50.09 → 27.58 tok/s` (slow CUDA FA path). Stick to `q4_0`.
- **Avoid `-ub 512` at 256K (works great at 128K!):** At 256K, `-ub 512` adds `+402 MiB` VRAM and OOMs (`77 MiB` free). At 128K, `-ub 512` leaves `407 MiB` free and pushes prefill to **`422.2 tok/s`**.
- **Avoid Strata Compact + MTP on 6 GB VRAM:** Adding `Qwen4-35B-A3B-MTP.strata` (`358 MiB`) *slowed* Strata from `28.0 → 25.4 tok/s` by stealing `282 MiB` from Strata's GPU expert cache.
- **Avoid `--moe-prefetch-depth 2`, `--moe-cache-cpu-share > 0`, `ngram-map-k4v` stacking, and `n_max >= 5` on 6 GB:** Either hung or slowed decode on this laptop.
- **Skip Blackwell-only engines ([Basalt](https://huggingface.co/jesdga/Qwen4-35B-A3B-Basalt), [qwengine](https://github.com/satellitedown/qwengine)):** Require `sm_120` NVFP4 + `>= 16–32 GB` VRAM; cannot run on Ampere `sm_86` 6 GB.

---

## 💻 Hardware

| Component | Exact Spec |
| :--- | :--- |
| **GPU** | NVIDIA GeForce RTX 3050 Laptop — 6 GB VRAM (5,826 MiB usable), Ampere `sm_86` |
| **CPU** | Intel Core i5-12450HX (4 P-cores + 4 E-cores; `-t 8` decode / `-tb 12` prefill) |
| **RAM** | 20 GB DDR5 (~13.5–14.1 GiB available; 19.2 GB ZRAM, NVMe swap flat at ~20 MB) |
| **Storage** | NVMe SSD (`btrfs nodatacow`, lazy engram streaming — zero swap thrashing) |
| **OS** | CachyOS (Arch Linux), CUDA 13.x, Docker 29.10 |

---

## 📚 Documentation & Repository Map

See **[docs/README.md](docs/README.md)** for the full visual guide to every technical doc, benchmark runner, and engine patch.

| Directory | What's Inside |
| :--- | :--- |
| `scripts/` | `launch.sh` (128K/256K profiles), `build.sh` (SM 8.6 build), `bench_128k_tps.py`, `bench_128k_max.py`, `bench_iq2s_256k.py`, `bench_iq2s_combo.py`, `bench_strata_256k.py`, `bench_suite.py`, `eval_lcb_v6.py` |
| `benchmarks/` | Raw JSON/JSONL measurements (`tps_128k_max_rtx3050.json`, `iq2s_combo_256k_rtx3050.json`, `strata_256k_rtx3050.json`, `official-baselines.json`) |
| `engines/llama.cpp/` | Vendored `llama.cpp` with our 256K+MTP (`speculative.cpp`) and T=3 (`ggml-backend.cpp`) patches |
| `engines/kinetic/` | Experimental Rust/CUDA engine (`q4_0` KV cache + `O_DIRECT` engram reader implemented) |
| `docs/` | Deep-dive engineering notes, memory pressure analysis, and benchmark methodology |

---

## 🔗 References

- [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) — Official model card, architecture & sampling parameters
- [ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF) — Non-uniform GSQ-RCO quants (`IQ2_S` 96.8%, `Q2_K_XL` 97.7%, `IQ3_XXS` 99.6%) + BF16/Q8_0 n-gram tables
- [RadixArk/Qwen4-35B-A3B-Dflash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) & [foobarbif/Qwen4-35B-A3B-DFlash2-GGUF](https://huggingface.co/foobarbif/Qwen4-35B-A3B-DFlash2-GGUF) — DFlash2 block-diffusion drafter (`Q8_0` GGUF)
- [strata-engine/Qwen4-35B-A3B-Strata](https://modelscope.cn/models/strata-engine/Qwen4-35B-A3B-Strata) — Strata Compact/Balanced packs benchmarked head-to-head
- [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp) — Inference engine & [speculative decoding docs](https://github.com/ggml-org/llama.cpp/blob/master/docs/speculative.md)
- [Unsloth Qwen4 Local Guide](https://unsloth.ai/docs/models/qwen4) — Hybrid thinking & hardware sizing reference
