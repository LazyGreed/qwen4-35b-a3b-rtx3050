# Qwen4 port to Kinetic

Target: Qwen4-35B-A3B on an RTX 3050 Laptop (6 GB, SM 8.6), 20 GB RAM, NVMe.

The engine is vendored in this repo at `engines/kinetic/` (Veloresearch/kinetic
v0.1.1, Apache-2.0, `LICENSE` and `NOTICE` kept). All port work happens there.

Status: the layer stack, QSA attention and hyper-connections are wired and the
`qwen4exp` family is registered. The engram input, the prediction block and KV
quantization are not ported yet.

## What Qwen4 needs, and where it goes

| Qwen4 feature | Kinetic home | Status |
|---|---|---|
| 3 x Gated DeltaNet + 1 x QSA per stage | `arch/qwen4.rs` reusing `blocks::DeltaNet` | done |
| QSA block indexer (pool = 4 tokens, top-k budget, tail visible) | `blocks/qsa.rs`, block mask in `blocks::attention` | done |
| Hyper-connections (4 residual streams, low-rank mixer) | `blocks::Hyper`, `model::Layer`, final mixer in `model::Model` | done |
| Engram input (`per_layer_token_embd`, n-gram hash, per-layer conv) | new `blocks/engram.rs`, `per_layer.rs` is Gemma-style PLE and does not fit | todo |
| MoE feed-forward (256 experts, 8 used) | `blocks::moe`, `arch::moe` | reuse |
| MTP prediction block | `model::Mtp`, as in `qwen35.rs` | not ported (load fails clearly) |
| 4-bit KV storage | `kinetic-cuda/src/attention.rs` | todo |

## Slice 1

`engines/kinetic/crates/kinetic-models/src/arch/qwen4.rs`:

- `Hparams::read`: the Qwen4 header keys (`hyper_connection.count`,
  `hyper_connection.low_rank`, `attention.compress_ratios`,
  `attention.indexer.*`, `ple.*`, `embedding_length_per_layer`).
- The hyper-connection math, now `blocks::Hyper`, matching `build_hc_mix` /
  `build_hc_combine` in `llama.cpp/src/models/qwen4exp.cpp` (grouped RMSNorm,
  one matmul for the down and inject rows, `1/hc` scaling,
  `2 * sigmoid(inject)` scatter).
- The top-k pooled block selection with the incomplete tail always visible,
  matching `llama-memory-hybrid-idx.cpp`.

## Slice 2

`engines/kinetic/crates/kinetic-models/src/`:

- `blocks/hyper.rs`: `Hyper` holds the grouped norm, the merged
  down/inject matrix and the up matrix. `mix` and `combine` run over a batch;
  the final mixer sets `inject: false` because it only reads a stream.
- `model.rs`: `Layer` gained `hyper_mixer` and `hyper_ffn`; when set, the
  residual is `hc` streams and each block mixes before it runs and scatters
  after. `Model` gained `streams` and `head_hyper`, the final mixer that
  replaces the output norm (Qwen4 has no `output_norm` tensor).
- `blocks/qsa.rs`: `Indexer` holds the `indexer.q_proj` and `indexer.k_proj`
  projections, normalizes with `indexer.q_norm` / `indexer.k_norm`, and keeps an
  `IndexerCache` of raw keys plus one pooled key per complete block. A block
  is pooled as the mean of its raw keys, then normed and rotated to its first
  position. `Qsa` combines the indexer with `Attention`.
- `blocks/attention.rs`: `Attention::mix` takes an optional per-token `Keep`
  (block, complete-block count, selected blocks) and masks scores before the
  softmax. `QsaState` is a `KvCache` plus an `IndexerCache`, with checkpoint,
  rollback, truncation and snapshot buffers.
- `arch/qwen4.rs`: mirrors `qwen35.rs`. Every layer has two HC mixers and
  either `Mixer::Qsa` or `Mixer::DeltaNet`; `layer_ffn` is the routed MoE with
  its shared expert. The family is registered in `FAMILIES`.

Choices worth knowing:

- A token's own block is always part of the tail: `n_full = pos / pool`, not
  `(pos + 1) / pool`, so the current token is never masked out.
- QSA rejects tree batches and grid positions (`tree` / `grid` are asserted
  absent); speculative decoding needs a later slice.
- Qwen4's GDN gates its output with sigmoid; `blocks::DeltaNet` uses its own
  silu gate. The layer is wired, but that gate is a known semantic gap.
- A file with `nextn_predict_layers` fails with "prediction blocks are not
  ported yet" instead of loading the MTP block as an ordinary layer.

## Tests

`cd engines/kinetic && cargo test -p kinetic-models --lib qwen4`: 10 pass
(block selection and mask, layer ordering, HC mix/combine/stream mean, pooled
indexer cache). (6 other tests in that crate fail on the pristine upstream
checkout too, in `blocks::attention` and `blocks::tree`; they are not caused by
this work.) `cargo clippy -p kinetic-models --all-targets -- -D warnings` is
clean.

## Next slices

1. **Engram**: token n-grams hashed into `per_layer_token_embd`, one conv per
   layer, added into the streams.
2. **MTP**: the prediction block with its own HC mixers and head.
3. **KV quantization** in `kinetic-cuda/src/attention.rs` (q8_0 first, then
   4-bit), and the O_DIRECT engram reader.

## Notes

- The QSA layers keep full K/V (20 KiB/token at f16): the 4-token pool applies
  to the indexer keys only. A 256K context is 2.66 GiB in q8_0, so KV
  quantization is not optional on 6 GB of VRAM.
- Hyper-connections replace the layer norms, so a Qwen4 port that ignores them
  loads but computes the wrong model.
