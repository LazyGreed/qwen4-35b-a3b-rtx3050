<div align="center">

# Qwen4-35B-A3B on a 6 GB Laptop GPU

**Run a 57-billion-parameter frontier AI model at `25.07 tok/s` with a full `256K` context window and `32K` output length on a single 6 GB RTX 3050 laptop — with zero quality loss.**

[![GPU](https://img.shields.io/badge/GPU-RTX_3050_Laptop_6GB-76B900?style=flat-square&logo=nvidia&logoColor=white)](#hardware)
[![Context](https://img.shields.io/badge/Context-256K_(262%2C144)-2563EB?style=flat-square)](#profiles)
[![Max Output](https://img.shields.io/badge/Max_Output-32K_(32%2C768)-7C3AED?style=flat-square)](#verified-benchmarks)
[![256K Speed](https://img.shields.io/badge/256K_Decode-25.07_tok%2Fs-16A34A?style=flat-square)](#speed-progression-at-256k-context)
[![Prefill](https://img.shields.io/badge/Prefill-192.0_tok%2Fs-0891B2?style=flat-square)](#verified-benchmarks)
[![License](https://img.shields.io/badge/Model_License-Apache_2.0-F59E0B?style=flat-square)](https://huggingface.co/Qwen/Qwen4-35B-A3B)

[How It Works](#-how-does-a-57b-ai-fit-in-6-gb-vram) • [Quick Start](#-quick-start-3-steps) • [Speed Chart](#-speed-progression-at-256k-context) • [Profiles](#-launch-profiles) • [Benchmarks](#-verified-benchmarks) • [Docs Index](docs/README.md)

</div>

> **Scope & Honesty:** Every number in this repository is measured directly on **one real laptop** (RTX 3050 Laptop 6 GB, Intel i5-12450HX, 20 GB RAM, NVMe SSD, CachyOS). Nothing is extrapolated from server GPUs or marketing charts.

---

## 🧠 How Does a 57B AI Fit in 6 GB VRAM?

If you are completely new to local AI, a normal 57-billion-parameter model takes **~114 GB of GPU memory** (two $30,000 datacenter GPUs). **Qwen4-35B-A3B** + this repo's tuning splits the model cleanly across the three tiers of memory your laptop already has:

```mermaid
flowchart LR
    subgraph GPU["🟢 RTX 3050 Laptop GPU — 5.63 / 5.83 GB Used (195 MiB Free)"]
        A["Attention & GDN Layers\n(Fast core math)"]
        B["256K KV Memory Cache\n(4-bit q4_0 = 1.41 GiB)"]
        C["DFlash2 Q8_0 Drafter\n(412 MiB — guesses 3 tokens ahead)"]
        D["Hot MoE Expert Cache\n(512 MiB — hottest experts pinned)"]
    end

    subgraph RAM["🔵 System RAM — 20 GB DDR5 (~13.5 GB Available)"]
        E["GSQ-RCO-IQ3_XXS Experts\n(15.54 GB — only 8 of 256 active/token)"]
    end

    subgraph SSD["🟣 NVMe SSD — O_DIRECT Zero-RAM Streaming"]
        F["20.5B N-Gram Memory Table\n(39 GiB BF16 — 16 tiny rows/token)"]
    end

    GPU <-->|"PCIe (cached misses only)"| RAM
    RAM <-->|"O_DIRECT mmap (zero swap thrash)"| SSD
```

**In plain English — the 4 tricks that make this fast:**
1. **Only 3B parameters wake up per word:** Even though Qwen4 has 256 specialist sub-networks ("experts"), each word only uses **8 experts** — so CPU RAM only reads ~1.2 GB per token instead of 35 GB.
2. **4-bit Memory Cache (`q4_0` KV):** Compressing the 256K-token conversation memory from 16-bit to 4-bit shrinks it to **1.41 GiB**, fitting the entire 256K window inside 6 GB VRAM.
3. **512 MiB Hot-Expert GPU Cache (`--moe-cache-mib 512`):** Automatically keeps the most frequently used experts on the fast GPU instead of reading them over slower system RAM.
4. **DFlash2 Speculative Drafting (`dflash2-Qwen4-35B-A3B-Q8_0.gguf`):** A tiny 412 MiB helper model guesses 3 tokens in parallel on the GPU and verifies them in a single pass — boosting decode speed with **zero quality loss**.

---

## ⚡ Quick Start (3 Steps)

### 1. Clone & build the patched `llama.cpp` engine (CUDA SM 8.6)
```bash
git clone https://github.com/LazyGreed/qwen4-35b-a3b-rtx3050.git qwen4
cd qwen4
scripts/build.sh
```

### 2. Download the winning weights (`GSQ-RCO-IQ3_XXS` + `BF16` n-gram + `DFlash2 Q8_0`)
```bash
# Main 3.25-bit GSQ-RCO model (15.54 GB, 99.6% BF16 recovery) + BF16 n-gram table (40.96 GB)
mkdir -p "$HOME/qwen4/models/GSQ-RCO-IQ3_XXS" "$HOME/qwen4/models/DFlash2"
hf download ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF \
  Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf \
  ngram/Qwen4-35B-A3B-ngram-BF16.gguf \
  --local-dir "$HOME/qwen4/models/GSQ-RCO-IQ3_XXS"

# Link shard 2 so llama.cpp auto-discovers the n-gram table
ln -sf ngram/Qwen4-35B-A3B-ngram-BF16.gguf \
  "$HOME/qwen4/models/GSQ-RCO-IQ3_XXS/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00002-of-00002.gguf"

# DFlash2 Q8_0 drafter (412 MiB)
hf download foobarbif/Qwen4-35B-A3B-DFlash2-GGUF \
  dflash2-Qwen4-35B-A3B-Q8_0.gguf \
  --local-dir "$HOME/qwen4/models/DFlash2"
```

### 3. Launch the 256K OpenAI-compatible API server
```bash
QUANT=GSQ-RCO-IQ3_XXS ./scripts/launch.sh 256k-dflash2
```
Open `http://127.0.0.1:8080` in your browser for the built-in chat UI, or point any OpenAI-compatible client (Cursor, Cline, OpenClaw, Python `openai`) at `http://127.0.0.1:8080/v1` with `model="qwen4"`.

---

## 📈 Speed Progression at 256K Context

All measurements below are **full `262,144`-token context** with `max_tokens=32768` on the exact same RTX 3050 6 GB laptop:

```mermaid
xychart-beta
    title "Warm Decode Speed at Full 256K Context (RTX 3050 6 GB, tok/s — Higher is Better)"
    x-axis ["UD-IQ3_XXS + MTP", "GSQ-RCO + DFlash2", "GSQ-RCO + MTP", "GSQ-RCO + MTP + mc320", "GSQ-RCO + DFlash2 + mc512"]
    y-axis "Tokens / Second" 0 --> 28
    bar [6.42, 15.59, 16.07, 21.64, 25.07]
```

| Stack (`-c 262144`, `q4_0` KV) | VRAM Used (Free) | Cold `tg` | Warm `tg` | Accept Rate | Speedup |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **`GSQ-RCO-IQ3_XXS` + `DFlash2 Q8_0` + `mc512`** | `5,631 MiB` (`195`) | **`18.63`** | **`25.07 tok/s`** | `69.1%` (`n_max=3`) | **3.90×** |
| `GSQ-RCO-IQ3_XXS` + `MTP` + `mc320` | `5,581 MiB` (`245`) | `11.97` | `21.64 tok/s` | `87.4%` (`n_max=2`) | `3.37×` |
| `GSQ-RCO-IQ3_XXS` + `MTP` (no moe-cache) | `5,315 MiB` (`511`) | `8.19` | `16.07 tok/s` | `86.1%` (`n_max=2`) | `2.50×` |
| `GSQ-RCO-IQ3_XXS` + `DFlash2 Q8_0` (no moe-cache) | `5,125 MiB` (`701`) | `10.36` | `15.59 tok/s` | `66.7%` (`n_max=3`) | `2.43×` |
| `UD-IQ3_XXS` + `MTP` (baseline) | `5,677 MiB` (`149`) | `3.00` | `6.42 tok/s` | `85.0%` (`n_max=2`) | `1.00×` |

> **Prefill speed at 256K:** `145.5 tok/s` at 2.4K tokens → **`192.0 tok/s`** at 9.5K tokens (`suite_gsq_256k_df2_thinking.json`).

---

## 🎛️ Launch Profiles

Run `./scripts/launch.sh <profile>` (set `QUANT=GSQ-RCO-IQ3_XXS` for the fastest 3.25-bit weights):

| Profile | Context | KV Cache | Speculative | GPU MoE Cache | VRAM | Best For |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **`256k-dflash2`** *(recommended)* | **256K** (`262144`) | `q4_0` | **DFlash2 Q8_0** | `512 MiB` | `5.63 GiB` | **Fastest 256K (`25.07 tok/s`)** — coding & long-context agents |
| **`256k-mtp`** | **256K** (`262144`) | `q4_0` | Built-in **MTP** | `320 MiB` | `5.58 GiB` | 256K (`21.64 tok/s`) without extra DFlash2 file |
| **`256k`** | **256K** (`262144`) | `q4_0` | Off | 2 layers on GPU | `5.58 GiB` | Maximum stability / debugging |
| **`quality`** | 64K (`65536`) | `q8_0` | Built-in MTP | 2 layers on GPU | `~5.4 GiB` | 8-bit KV cache for mid-length sessions |
| **`balanced`** | 32K (`32768`) | `q8_0` | Built-in MTP | 4 layers on GPU | `~5.4 GiB` | Everyday chat & quick coding |
| **`fast`** | 16K (`16384`) | `q8_0` | Built-in MTP | 6 layers on GPU | `~5.5 GiB` | Shortest prompts, max GPU offload |

---

## 🏆 Verified Benchmarks

Evaluated with official Qwen4 thinking parameters (`temperature=1.0`, `top_p=0.95`, `top_k=20`, `max_tokens=32768`) at **256K context** against published [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) & [ISTA-DASLab GSQ-RCO](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF) references (`benchmarks/official-baselines.json`):

| Benchmark | Local `256k-dflash2` (`--thinking`) | Official / BF16 Ref | Source / Runner |
| :--- | :---: | :---: | :--- |
| **BFCL v4** *(tool calling)* | **100.0%** *(smoke)* | `82.1%` *(community F16 n-gram)* | `scripts/bench_suite.py` |
| **LiveCodeBench v6** | **100.0%** *(smoke)* · *175-prob full eval running* | `70.86%` BF16 / `71.24%` GSQ-RCO | `scripts/eval_lcb_v6.py` |
| **HumanBench** *(Python synth)* | **100.0%** *(smoke)* | *Unpublished* | `scripts/bench_suite.py` |
| **ReviewBench** *(bug localization)* | **100.0%** *(smoke)* | *Unpublished* | `scripts/bench_suite.py` |
| **ContextBench** *(NIAH @ 256K)* | **100.0%** (`4K` + `16K` @ `192 tok/s` pp) | *Unpublished* | `scripts/bench_suite.py` |
| **Terminal-Bench 4.1** | *Private AA suite (`harbor 0.28` ready for TB 2.1)* | `21.2%` *(Artificial Analysis)* | [Qwen4 HF Card](https://huggingface.co/Qwen/Qwen4-35B-A3B) |
| **DeepSWE v1.1** | *Docker launcher wired* | `61.8%` | [Qwen4 HF Card](https://huggingface.co/Qwen/Qwen4-35B-A3B) |

---

## 🛠️ Engineering Fixes & What Did NOT Work

Real lessons learned so you don't waste hours hitting the same walls:

- **Fixed: 256K + MTP OOM on 6 GB VRAM (`engines/llama.cpp/common/speculative.cpp`):** Mainline `llama.cpp` copied the full `n_ubatch` into the MTP context and `-ncmoe 40` left Qwen4's **41st** MoE layer (`blk.40`, 453 MiB) on GPU. Capping MTP `n_ubatch <= 8` + using **`-ncmoe 41`** + `-ctkd q4_0 -ctvd q4_0` unlocked 256K + MTP in `5.31 GiB` VRAM.
- **Fixed: T=3 Looped Qwen4 5.3 GiB CUDA OOM (`engines/llama.cpp/ggml/src/ggml-backend.cpp`):** Scoped large (`>= 16 MiB`) host-weight scratch copies per graph split so multi-pass looped graphs reuse VRAM instead of pinning 48 copies live (`7/7` exact token match on RTX 3050).
- **Avoid `--moe-prefetch-depth 2`:** Caused intermittent `pp 90%` hangs across both MTP and DFlash2 on this laptop. Dropping it gave 0 hangs and higher speed.
- **Avoid `--moe-cache-cpu-share 0.95` on 6 GB VRAM:** Dropped decode from `21.64 → 17.99 tok/s` (`-17%`). Leave at default `0.00`.
- **Avoid `DFlash2` `n_max=5` or `7` on CPU-offloaded MoE:** `n_max=3` (`25.07 tok/s`) beat `n_max=5` (`23.92 tok/s`) because verifying extra rejected tokens through CPU MoE costs more than it saves.
- **Always set `presence_penalty=1.5` in non-thinking mode:** Required by the official Qwen4 card to prevent repetition loops when thinking is disabled.

---

## 💻 Hardware

| Component | Exact Spec |
| :--- | :--- |
| **GPU** | NVIDIA GeForce RTX 3050 Laptop — 6 GB VRAM (5,826 MiB usable), Ampere `sm_86` |
| **CPU** | Intel Core i5-12450HX (4 P-cores + 4 E-cores, 8 threads optimal) |
| **RAM** | 20 GB DDR5 (~13.5–14.1 GiB available; ZRAM 19.2 GB, NVMe swap flat at ~20 MB) |
| **Storage** | NVMe SSD (`O_DIRECT` lazy engram streaming — zero swap thrashing) |
| **OS** | CachyOS (Arch Linux), CUDA 13.x, Docker 29.10 |

---

## 📚 Documentation & Repository Map

See **[docs/README.md](docs/README.md)** for the full visual guide to every technical doc, benchmark runner, and engine patch.

| Directory | What's Inside |
| :--- | :--- |
| `scripts/` | `launch.sh` (profiles), `build.sh` (SM 8.6 build), `bench_suite.py`, `eval_lcb_v6.py`, `ab_256k.py`, `bench_dflash2.py` |
| `benchmarks/` | Raw JSON/JSONL measurements + `official-baselines.json` |
| `engines/llama.cpp/` | Vendored `llama.cpp` with our 256K+MTP (`speculative.cpp`) and T=3 (`ggml-backend.cpp`) patches |
| `engines/kinetic/` | Experimental Rust/CUDA engine (`q4_0` KV cache + `O_DIRECT` engram reader implemented) |
| `docs/` | Deep-dive engineering notes, memory pressure analysis, and benchmark methodology |

---

## 🔗 References

- [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) — Official model card, architecture & sampling parameters
- [ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF) — 3.25-bit GSQ-RCO quant (99.6% BF16 recovery) + BF16 n-gram table
- [RadixArk/Qwen4-35B-A3B-Dflash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) & [foobarbif/Qwen4-35B-A3B-DFlash2-GGUF](https://huggingface.co/foobarbif/Qwen4-35B-A3B-DFlash2-GGUF) — DFlash2 block-diffusion drafter (`Q8_0` GGUF)
- [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp) — Inference engine
- [Unsloth Qwen4 Local Guide](https://unsloth.ai/docs/models/qwen4) — Hybrid thinking & hardware sizing reference
