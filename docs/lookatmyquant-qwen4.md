# LookAtMyQuant Qwen4 checkpoints: what is in them

Notes from LookAtMyQuant v0.5.1 (`ShinMegamiBoson/lookatmyquant`, MIT, commit
`201f759`), its Qwen4 runtime and the published checkpoint metadata. This is
the spec the llama.cpp support is written against; sizes below were read from
the Hugging Face file trees with `tools/lamq_inventory.py`, not from the README.

## Checkpoint layout

One directory per build: `config.json`, `embed_packed.safetensors`,
`ple_ngram.bin`, `head_packed.safetensors`, `layer_XX_packed.safetensors` and
`layer_XX_meta.json` per layer, plus tokenizer files. The meta JSON is the key:
per tensor it records `fmt`, `shape` and `out_rot`, and for experts the split
between `gu_formats` (gate/up) and `dn_formats` (down) with a count per format.

| Build | Total | Layers | Engram/PLE | Head | Weights+meta |
|---|---:|---:|---:|---:|---:|
| `...-11.4GB` | 18.45 GB | 11.04 | 7.07 | 0.19 | 0.12 |
| `...-14.7GB` | 21.69 GB | 14.31 | 7.07 | 0.20 | 0.09 |
| `...-19.1GB` | 26.13 GB | 18.70 | 7.07 | 0.25 | 0.09 |

The engram is 7.07 GB in every build (`ple_ngram.bin` alone is 6.71 GB), against
10.73 GiB in our `UD-IQ3_XXS` engram shard. The advertised size names only the
layer shards; the download is 3-7 GB larger. The 51.9 MB drafter is a separate
repo (`...-drafter`, `drafter_4bit.safetensors`).

## Weight formats

All formats are "code per weight, one scale per row group". From
`runtime_cuda/format_metadata.py` and `runtime_cuda/inkling/formats.py`:

| id | name | bits/weight | layout |
|---|---|---:|---|
| 0-2 | `ht1`-`ht3` | 1-3 | trellis, `g` weights per 12-bit state, hashed table (`state * 0x9E3779B1 >> ...`) |
| 3-6 | `rtr1`-`rtr4` | 1-4 | trellis, 1 weight per state, direct table index |
| 7 | `nvfp4` | 4 (+scale) | E2M1 nibbles, one E4M3 scale per 16 weights, one f32 outer scale per expert |
| 8 | `nvfp4r` | 4 (+scale) | the same, rotated |
| 4-7 (LM set) | `lm4`-`lm8` | 4-8 | one index per weight into a Lloyd-Max level table |

Trellis rows are little-endian uint32 streams: the state for the group at column
`j` is the 12-bit window starting at bit `(n - 1 - last) * k`, and the group's
values are `lut[state]` (or `lut[hash(state)]`) times the row scale. Lloyd-Max
rows are index streams (`lm6` packs four indices in three bytes) times the row
scale.

**Rotations.** A rotated linear computes `y = rht_out(rht_in(x, signs_in) @ W.T,
signs_out)`, where `rht` is a normalized Hadamard matrix built from Sylvester and
Paley factors and the signs are bit-packed +/-1 vectors. Experts and the LM head
use only the input rotation (`out_rot: false`).

**Example**, `layer_00_meta.json` of the 14.7 GB build: dense linears are `lm8`
(QKV, out), `lm5` (`in_proj_z`), `nvfp4r` (`input_mix_weight_up`); experts are
`rtr3` for gate/up (256 experts) and `rtr3` (160) / `rtr4` (96) for down, all with
`out_rot: true`.

## Qwen4 shape facts (from `Qwen4Config` and `config.json`)

40 layers, hidden 2048, 16 heads / 2 KV heads, head dim 256, hc 4 streams with a
256-wide mixer, GDN 16 key heads / 32 value heads at 128, 256 experts with 8
active and 512-wide experts, indexer budget 2048 tokens with a 4-token pool and
128-wide keys, one PLE layer (id 2), n-gram size 3 with 8 heads per n-gram,
pe_embed 2048, PLE conv kernel 4, max positions 1M.

## What llama.cpp needs for native support

1. **ggml types** for the code streams, keeping the codes packed: block struct
   with the row scale plus the LUT row index, and the LUTs as ordinary GGUF
   tensors. Decode is a table lookup, so a dequantize kernel is trivial and a
   GEMV/MMQ kernel can look up directly in shared memory.
2. **An RHT op** (`ggml_rht`) with packed signs, applied around rotated
   linears - llama.cpp has no Hadamard transform today.
3. **A PLE reader** for `ple_ngram.bin` (4096-row blocks, n-gram hashing into
   `heads_per_ngram` rows) with lazy reads, the same shape as our engram.
4. **The expert split loader**: per-expert format mixes (`rtr3`/`rtr4`) rather
   than one type per tensor.
5. **The drafter** as a separate small graph.

## Verification

The only honest check is against the same checkpoint: greedy token parity and
KL divergence of our implementation against LookAtMyQuant's own runtime. Its
reference decoders are PyTorch (`runtime_cuda/inkling/formats.py`), so
differential tests need torch installed; the codec and PLE readers are
NumPy-only and can be imported as they are.
