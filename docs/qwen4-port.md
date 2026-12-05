# Qwen4 port to Kinetic

Target: Qwen4-35B-A3B on an RTX 3050 Laptop (6 GB, SM 8.6), 20 GB RAM, NVMe.

The engine is vendored in this repo at `engines/kinetic/` (Veloresearch/kinetic
v0.1.1, Apache-2.0, `LICENSE` and `NOTICE` kept). All port work happens there.

Status: first slice landed
(`engines/kinetic/crates/kinetic-models/src/arch/qwen4.rs`), the family is not
registered yet.

## What Qwen4 needs, and where it goes

| Qwen4 feature | Kinetic home | Status |
|---|---|---|
| 3 x Gated DeltaNet + 1 x QSA per stage | `arch/qwen4.rs` reusing `blocks::DeltaNet` | todo |
| QSA block indexer (pool = 4 tokens, top-k budget, tail visible) | `arch/qwen4.rs` + `blocks::attention` mask | selection done, mask wiring todo |
| Hyper-connections (4 residual streams, low-rank mixer) | `arch/qwen4.rs::hc` | math done, layer plumbing todo |
| Engram input (`per_layer_token_embd`, n-gram hash, per-layer conv) | new `blocks/engram.rs`, `per_layer.rs` is Gemma-style PLE and does not fit | todo |
| MoE feed-forward (256 experts, 8 used) | `blocks::moe`, `arch::moe` | reuse |
| MTP prediction block | `model::Mtp`, as in `qwen35.rs` | reuse |
| 4-bit KV storage | `kinetic-cuda/src/attention.rs` | todo |

## Slice 1 (this branch)

`engines/kinetic/crates/kinetic-models/src/arch/qwen4.rs`:

- `Hparams::read`: the Qwen4 header keys (`hyper_connection.count`,
  `hyper_connection.low_rank`, `attention.compress_ratios`,
  `attention.indexer.*`, `ple.*`, `embedding_length_per_layer`).
- `hc::mix` / `hc::combine` / `hc::stream_mean`: the hyper-connection stream
  mixer, matching `build_hc_mix` / `build_hc_combine` in
  `llama.cpp/src/models/qwen4exp.cpp` (grouped RMSNorm, one matmul for the down
  and inject rows, `1/hc` scaling, `2 * sigmoid(inject)` scatter).
- `qsa::select_blocks` / `qsa::Mask`: the top-k pooled block selection with the
  incomplete tail always visible, matching `llama-memory-hybrid-idx.cpp`.

8 unit tests: `cd engines/kinetic && cargo test -p kinetic-models --lib qwen4`.
(6 other tests in that crate fail on the pristine upstream checkout too, in
`blocks::attention`; they are not caused by this work.)

## Next slices

1. **Layer stack** (`arch/qwen4.rs`): mirror `qwen35.rs`, but every layer needs
   the two hyper-connection mixers (attention, feed-forward) instead of norms,
   and the residual is `hc` streams. This needs `model::Layer` to express the
   HC mixer; that is the first change outside `arch/`.
2. **QSA attention**: `indexer.q_proj/k_proj/q_norm/k_norm` plus a pooled key
   cache and the block mask from `qsa::Mask`.
3. **Engram**: token n-grams hashed into `per_layer_token_embd`, one conv per
   layer, added into the streams.
4. **KV quantization** in `kinetic-cuda/src/attention.rs` (q8_0 first, then
   4-bit), and the O_DIRECT engram reader.

## Notes

- The QSA layers keep full K/V (20 KiB/token at f16): the 4-token pool applies
  to the indexer keys only. A 256K context is 2.66 GiB in q8_0, so KV
  quantization is not optional on 6 GB of VRAM.
- Hyper-connections replace the layer norms, so a Qwen4 port that ignores them
  loads but computes the wrong model. The math is tested here before wiring.
