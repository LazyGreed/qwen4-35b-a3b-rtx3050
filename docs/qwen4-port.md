# Qwen4 port to Kinetic

Target: Qwen4-35B-A3B on an RTX 3050 Laptop (6 GB, SM 8.6), 20 GB RAM, NVMe.

The engine is vendored in this repo at `engines/kinetic/` (Veloresearch/kinetic
v0.1.1, Apache-2.0, `LICENSE` and `NOTICE` kept). All port work happens there.

Status: the layer stack, QSA attention, hyper-connections, the engram input
and the CPU prediction block are wired, the `qwen4exp` family is registered,
and the real Qwen4 GGUF runs on the CPU. The CPU KV cache now stores f16,
q8_0 or q4_0; the GPU backends keep f16 or q8_0.

## What Qwen4 needs, and where it goes

| Qwen4 feature | Kinetic home | Status |
|---|---|---|
| 3 x Gated DeltaNet + 1 x QSA per stage | `arch/qwen4.rs` reusing `blocks::DeltaNet` | done |
| QSA block indexer (pool = 4 tokens, top-k budget, tail visible) | `blocks/qsa.rs`, block mask in `blocks::attention` | done |
| Hyper-connections (4 residual streams, low-rank mixer) | `blocks::Hyper`, `model::Layer`, final mixer in `model::Model` | done |
| Engram input (`per_layer_token_embd`, n-gram hash, per-layer conv) | `blocks/engram.rs` (`per_layer.rs` is Gemma-style PLE and does not fit) | done |
| MoE feed-forward (256 experts, 8 used) | `blocks::moe`, `arch::moe` | reuse |
| MTP prediction block | `model::Mtp`, as in `qwen35.rs` | done on the CPU (GPU backends reject it) |
| Gated DeltaNet output gate (sigmoid) | `blocks::DeltaNetConfig::output_gate` | done |
| Quantized KV storage | CPU `KvCache` (`f16`, `q8_0`, `q4_0`); CUDA attention (`f16`, `q8_0`) | CPU done, GPU 4-bit todo |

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
- QSA rejects tree batches and grid positions with a `Shape` error (and a
  test documents it), rather than silently attending over the wrong rows;
  speculative decoding needs a later slice.
- Qwen4's GDN gates its output with sigmoid. `DeltaNetConfig::output_gate`
  selects it per architecture; the default stays silu for existing models.
- The engram keeps its token window and convolution history in `State`, so
  checkpoints, rollback and truncation restore it with the KV cache. EOS cuts
  the n-gram window like llama.cpp; image rows (grid positions) are rejected
  by QSA before they reach it.
- Qwen4 stores the GDN query/key/value projection and its output gate in one
  tensor, and beta with alpha in another. The loader takes the merged tensors
  when present (`Matrix::rows` splits them) and the separate ones otherwise.
- The prediction block runs on the CPU with its own HC mixers. `Forward`
  carries the pre-head HC residual in `nextn`, and the drafter's hidden width
  comes from `Target::hidden_width`, so chained drafts feed the block its own
  residual. The CUDA and Vulkan prediction blocks reject multi-stream models.
- A file with `nextn_predict_layers` fails with "prediction blocks are not
  ported yet" instead of loading the MTP block as an ordinary layer.

## Tests

`cd engines/kinetic && cargo test -p kinetic-models --lib qwen4`: 10 pass
(block selection and mask, layer ordering, HC mix/combine/stream mean, pooled
indexer cache). `cargo test -p kinetic-models --lib engram`: 4 pass (hand-computed
n-gram hashes, EOS window, convolution taps, and an end-to-end gather/gate/norm
row). `cargo test -p kinetic-models --lib kv_`: 3 pass (quantized round-trip error
bounds, appends and reads across block boundaries, and attention over a
quantized cache against f16). Measured relative RMS against f16: q8_0 0.0053
round-trip and 0.0055 in attention; q4_0 0.0837 round-trip and 0.0925 in
attention. (6 other tests in that crate fail on the pristine upstream checkout
too, in `blocks::attention` and `blocks::tree`; they are not caused by this
work.) `cargo clippy -p kinetic-models -- -D warnings` is clean.

The real file `Qwen4-looped-T3.gguf` loads and answers on the CPU:

```
./target/debug/kinetic run -m /nixcord/data/qwen4/models/Qwen4-looped-T3.gguf --device cpu -n 8 --temp 0 -p "The capital of France is"
The capital of France is **Paris**.
[8 tokens at 0.0 tok/s; prompt 28 tokens at 0.2 tok/s on the CPU]
```

## Next slices

1. **4-bit KV on the GPU backends** (`kinetic-cuda/src/attention.rs` has f16
   and q8_0), and the O_DIRECT engram reader.
2. **MTP on the GPU backends**, which currently reject multi-stream
   prediction blocks.

## Notes

- The QSA layers keep full K/V (20 KiB/token at f16): the 4-token pool applies
  to the indexer keys only. A 256K context is 2.66 GiB in q8_0, so KV
  quantization is not optional on 6 GB of VRAM. `--cache-type-k` and
  `--cache-type-v` select the CPU cache type as well as the CUDA one; q4_0 is
  CPU only.
- Hyper-connections replace the layer norms, so a Qwen4 port that ignores them
  loads but computes the wrong model.
