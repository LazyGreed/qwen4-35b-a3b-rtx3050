# Qwen4-35B-A3B on a 6 GB Laptop GPU

<p>
Local inference setup for <strong>Qwen4-35B-A3B</strong> (hybrid Gated DeltaNet + QSA, sparse MoE with
256 experts, 8 active, plus an engram memory table) on an RTX 3050 Laptop with 6 GB of VRAM,
an i5-12450HX and 20 GB of RAM, using <a href="https://github.com/ggml-org/llama.cpp">llama.cpp</a>.
</p>

| | |
|---|---|
| **Best measured decode** | `26.7 tok/s` (16K context, MTP spec decoding, warm KV cache) |
| **Cold baseline** | `0.98 tok/s` |
| **Measured speed-up** | `~27x` |
| **Context verified** | `32K` end to end, `256K` capacity only |
| **Quality check** | coding PASS, fact PASS, arithmetic FAIL |

> These are real measurements on a shared laptop, not marketing numbers.
> Decode swings between ~1 and ~27 tok/s depending on whether the expert
> weights are still in the page cache. The benchmark reports
> `nvme_read_mib` so you can tell which regime you are in.

## Contents

- [Hardware](#hardware)
- [Quick start](#quick-start)
- [Model layout](#model-layout)
- [Profiles](#profiles)
- [Results](#results)
- [What did not work](#what-did-not-work)
- [Context length](#context-length)
- [Quality](#quality)
- [Memory, SSD and swap](#memory-ssd-and-swap)
- [Repository layout](#repository-layout)
- [References](#references)

## Hardware

| Component | Spec |
|---|---|
| GPU | NVIDIA RTX 3050 Laptop, 6 GB VRAM, Ampere SM 8.6 |
| CPU | Intel i5-12450HX, 12 threads max (4 P-cores + 4 E-cores) |
| RAM | 20 GB (19 GiB usable) |
| Storage | NVMe |
| OS | CachyOS (Arch-based), CUDA 13.5 |

## Quick start

### On a machine with the same configuration (recommended)

```bash
git clone https://github.com/LazyGreed/qwen4-35b-a3b-rtx3050.git qwen4
cd qwen4
scripts/install.sh          # checks the machine, builds, downloads, smoke-tests
scripts/launch.sh balanced  # serve the API on 127.0.0.1:8080
```

`install.sh` is idempotent: it skips the build and the download when they
already exist, and it fails loudly when a tool is missing or disk is low.

### Manual steps

```bash
scripts/build.sh                          # llama.cpp with CUDA for SM 8.6 (pinned commit)
scripts/download.sh                       # model + engram shard, ~27 GB (needs `hf`)
scripts/launch.sh balanced                # OpenAI-compatible API on 127.0.0.1:8080
python3 scripts/bench_api.py --context 16384 --max-tokens 128
python3 scripts/quality_check.py --context 16384
```

### Where things live

Everything is rooted at `$QWEN4_ROOT` (default `$HOME/qwen4`):

| Path | Contents |
|---|---|
| `$QWEN4_ROOT/llama.cpp` | llama.cpp checkout and build |
| `$QWEN4_ROOT/models` | GGUF weights |
| `$QWEN4_ROOT/logs` | server logs and pid files |

```bash
QWEN4_ROOT=/mnt/data/qwen4 scripts/install.sh  # install somewhere else
# or put QWEN4_ROOT=... in scripts/local.sh (gitignored, per machine)
MODELS=/mnt/big/qwen4-models scripts/launch.sh fast
```

### Prerequisites

CachyOS/Arch: `pacman -S --needed base-devel cmake ninja cuda curl git python-huggingface-hub`,
a recent NVIDIA driver, and ~40 GiB free on the target disk.

## Model layout

`UD-IQ3_XXS` from [unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF):

| Shard | Contents | Size |
|---|---|---|
| `...-00001-of-00002.gguf` | 41 layers, 256 experts, 8 used | 16.02 GiB (13.62 experts + 2.40 non-expert) |
| `...-00002-of-00002.gguf` | `per_layer_token_embd`, 160M rows x 128, IQ4_NL | 10.73 GiB |

The engram shard is **not loaded into memory as a whole**. Rows are read on demand
from the read-only mmap on the SSD (`--lazy-mode on`), so it costs address space,
not RAM.

Architecture notes: 30 Gated DeltaNet + 10 QSA layers (3:1), 4 hyper-connection
streams, 2048-wide trunk, 1M native context.

## Profiles

`scripts/launch.sh <profile>`:

| Profile | Expert layers in VRAM | Context | KV cache | Spec decoding |
|---|---|---|---|---|
| `fast` | 7 (`-ncmoe 34`) | 16K | q8_0 | MTP, `n-max 2` |
| `balanced` | 5 (`-ncmoe 36`) | 32K | q8_0 | MTP, `n-max 2` |
| `quality` | 3 (`-ncmoe 38`) | 64K | q8_0 | MTP, `n-max 2` |

Constant across profiles: `-ngl 99 -t 8 -tb 8 -ub 128 -np 1 --load-mode mmap
--lazy-mode on --flash-attn on -ctk q8_0 -ctv q8_0 --jinja`.

More context or more VRAM for the KV cache means fewer expert layers fit on the
GPU, which is the central trade-off on this machine.

## Results

### Placement sweep (`llama-bench`, raw logs in `benchmarks/sweeps/`)

| Config | Prefill pp512 | Decode tg256 |
|---|---|---|
| all experts on CPU (cold baseline) | 14.2 (pp128) | **0.98** (tg32) |
| `-ncmoe 32 -ub 128 -t 8` | 76.0 | **22.6** |
| `-ncmoe 34 -ub 128 -t 8` | 64.9 | 21.1 |
| `-ncmoe 40 -ub 128 -t 8` | 89.1 | 6.1 |
| `-ncmoe 32 -ub 256 -t 8` | 134.3 | 6.3 |
| `-ncmoe 32 -ub 128 -t 6` | 173.1 | 7.1 |
| `-ncmoe 32 -ub 128 -t 8 -ctk/-ctv q4_0` | 160.9 | 23.6 |

### API server (`bench_api.py`, 64-128 tokens generated)

Every row comes from a committed JSON in `benchmarks/`. Prefill is the server's
own `timings.prompt_per_second`, which excludes KV prefix cache hits; decode is
`timings.predicted_per_second`.

| Run | Prompt tok | Cached | Prefill tok/s | Decode tok/s |
|---|---|---|---|---|
| `base16k_r1` (16K, no MTP) | 13288 | 0 | 174.8 | 7.98 |
| `base16k_r2` (16K, no MTP, warm KV) | 13284 | 13284 | (all cached) | 16.97 |
| `mtp2_16k_r1` (16K, MTP n-max 2) | 13242 | 0 | 155.4 | 9.75 |
| `mtp2_16k_r2` (16K, MTP n-max 2, warm KV) | 13238 | 13238 | (all cached) | **26.70** |
| `final36_ctx32768` (32K, `-ncmoe 36`, MTP) | 13472 | 13133 | 214.1 | 4.55 |
| `base_ctx8192` (8K, no MTP) | 9424 | 0 | 149.2 | 6.50 |

Warm-KV rows reuse the previous run's prompt cache, so their prefill is not a
measurement. Decode is unaffected by that reuse and improves because the expert
weights are resident by then. The cold first run of the day was 0.98 tok/s.

Peak VRAM: **5.2-5.6 GiB of 5.7 GiB**. Peak RSS: **10.5-13.2 GiB**.
MTP acceptance rate 0.83, mean accepted length 2.65 tokens.

Methodology notes: prefill throughput is only reported when the run actually
processed tokens (`cache_n < prompt_n`); decode comes from the server timings,
not from wall-clock arithmetic. The JSON files now also record the label,
`max_tokens`, thinking on/off and the server command line.

## What did not work

| Attempt | Outcome |
|---|---|
| `-cmoe --moe-cache-mib 2000` (adaptive expert cache) | 6.4 tok/s vs 12.1 for the static split, worse than plain `-ncmoe` |
| engram page-cache governor (drop engram pages under pressure) | 0.9 tok/s, evicting the engram costs more than it saves |
| `--spec-draft-n-max 3` | hung during prefill, not usable on this build |
| `-ub 512` at 32K context | does not fit in VRAM |
| `-t 6` | better prefill, worse decode, kept `-t 8` |
| 64K context at `-ncmoe 34` | compute buffers do not fit, CUDA OOM |

## Context length

- **32K**: verified end to end (prefill, generation, long prompts).
- **64K**: configured in the `quality` profile, not verified end to end.
- **256K**: capacity verified. The server starts and serves with
  `-c 262144 -nkvo -ub 32 -ncmoe 40`. A full 256K prefill was not run: at the
  measured prefill rates it takes tens of minutes to hours.

KV math for the QSA layers (corrected): the 4-token block compression applies
only to the lightweight MQA indexer, the 10 QSA layers store full K/V for every
token: 10 layers x 2 KV heads x 256 dim x 2 (K+V) x 2 B = 20 KiB per token at
f16, ~10.6 KiB at q8_0 and ~5.6 KiB at q4_0. The indexer cache adds ~5 KiB per
token at f16 (measured: 160 MiB at 32K, a quarter of the K/V as its keys are
pooled), so a 256K context costs 6.25 GiB at f16, 3.3 GiB at q8_0 or 1.75 GiB at
q4_0 - which is why it needs `-nkvo` on 6 GB of VRAM. Context is not cheap; the
GDN layers' recurrent state is the cheap part (~60 MiB, constant).

### KV cache format (`scripts/kv_sweep.sh`, 32K context, balanced placement)

One variable changed, everything else fixed: same model, `-ngl 99 -ncmoe 36
-ub 128 -t 8`, flash attention on, warm page cache, `-p 4096 -n 64 -r 3` in
llama-bench. Allocations are the server's own report; VRAM is `nvidia-smi`
while loaded.

| k/v | attention KV | indexer | VRAM loaded | prefill 4096 | decode 64 |
|---|---|---|---|---|---|
| f16 | 640 MiB | 160 MiB | 5037 MiB | 221.6 tok/s | 23.63 tok/s |
| q8_0 | 340 MiB | 85 MiB | 4671 MiB | 220.5 tok/s | 23.60 tok/s |
| q4_0 | 180 MiB | 45 MiB | 4471 MiB | 220.8 tok/s | 23.55 tok/s |

Quantizing the cache is a memory trade, not a speed one: both prefill and
decode land within noise across the three formats, while the 32K cache drops
from 800 MiB to 225 MiB. That 575 MiB is VRAM the expert pool can use, and it
scales: roughly 4.5 GiB at 256K. Raw logs in `benchmarks/sweeps/sweep-kv-*.log`.

## Quality

`scripts/quality_check.py` on UD-IQ3_XXS:

| Check | Result |
|---|---|
| Coding (`merge_sorted`, executed against tests) | **PASS** |
| Fact (capital of France) | **PASS** |
| Arithmetic word problem (expected 84) | **FAIL**, answered 42 |

Sampling at `temperature 0`, thinking disabled. The 16K needle-in-a-haystack
test did not complete while the machine was under heavy memory pressure.

## Memory, SSD and swap

The model is always opened read-only and memory-mapped, so llama.cpp never
writes to the model files. SSD wear comes from swap, not from inference.

This machine runs 19 GiB of zram plus a 20 GiB NVMe swapfile with
`vm.swappiness=150`, which pushes anonymous pages to the SSD while the model's
page cache is trying to grow. Recommended (needs root, not applied here):

```bash
sudo sysctl -w vm.swappiness=10
sudo sysctl -w vm.vfs_cache_pressure=50
sudo systemctl disable --now swapfile.swap   # only if you don't need the swapfile
```

Keep zram (compressed RAM, no NVMe writes).

## Repository layout

```
scripts/
  install.sh        one-shot setup for a matching machine (check, build, fetch, smoke test)
  common.sh         shared paths, everything under $QWEN4_ROOT
  build.sh          compile llama.cpp with CUDA for SM 8.6 (pinned commit)
  download.sh       fetch the GGUF model and engram shard
  launch.sh         serve the API with a profile (fast/balanced/quality)
  serve.sh          serve with explicit flags and log/pid management
  bench_api.py      streaming benchmark: TTFT, prefill, decode, VRAM, RSS, NVMe, swap
  sweep.sh          llama-bench placement sweeps
  quality_check.py  coding / reasoning / fact / needle checks
  manifest.py       record the machine, OS, toolchain and model hashes (G00)
  cache-governor.py experiment: drop engram pages from the page cache
benchmarks/         raw JSON output of every measured run
benchmarks/sweeps/  raw llama-bench logs behind the placement table
README.md
```

The ~30 GB in `$QWEN4_ROOT` (model weights, llama.cpp checkout,
build tree, download cache, server logs) is deliberately not in this repo:
weights are fetched by `scripts/download.sh`, the checkout is pinned by
`scripts/build.sh`, and the logs are machine-local noise. Only the small,
reproducible evidence (benchmark JSON) is committed here.

## References

- [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp), the engine used here; Qwen4 support landed in [PR #33626](https://github.com/ggml-org/llama.cpp/pull/33626)
- [unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF), the quantized weights
- [Qwen4-35B-A3B](https://huggingface.co/Qwen), the model family
- [Compact weight formats](docs/research-compact-formats.md), where to spend the bit budget across experts, PLE and KV
- llama.cpp docs: [server](https://github.com/ggml-org/llama.cpp/tree/master/tools/server), [CUDA build](https://github.com/ggml-org/llama.cpp/blob/master/docs/build.md#cuda)
