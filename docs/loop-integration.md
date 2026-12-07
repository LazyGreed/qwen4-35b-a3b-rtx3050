# Looped Qwen4 in llama.cpp: where the integration forks

Status: `T=3` landed (`7/7` exact token match on RTX 3050 via the split-scoped scratch buffer fix in `engines/llama.cpp/ggml/src/ggml-backend.cpp`). Loop metadata (`loop.n_passes`, `loop.core_start`, `loop.core_end`, `loop.mixer_layers`, `loop.cd_omega`, commit `bb5672b`), the numpy reference (`tools/loop_reference.py`), and golden vectors (`benchmarks/loop_golden_t3.json`) remain the parity baseline.

## What the loop needs per pass

From the exported adapter (`core 12..28`, mixers after `15/19/23/27`,
`delta_rms_match`, `max_trained_passes 3`):

1. `L0..11` runs once (PLE at `L1`).
2. `L12..27` runs T times. On re-entry the hyper-connection workspace is
   re-grounded by `HCWorkspaceEntry` (anchor + previous pass state, per-stream
   RMS match) and after each mixer layer `HCCrossPassMixer` injects the previous
   pass's message.
3. `L28..39` runs once, then the final mixer and the head.

The compute is cheap (16 repeated layers, 8 of 256 experts per token), but each
pass has its own attention KV, QSA indexer cache and GatedDeltaNet recurrent
state - the upstream runtime allocates them per pass.

## The fork

llama.cpp indexes every cache by layer id (`n_layer_all`), and the graph hands
that same id to `build_attn` / `build_qsa_sel` / `build_recurrent_attn`. There is
no per-pass dimension. Two ways out:

**A. Extra cache layers (in-graph, one decode call).** Map core layer `il` at
pass `p` to cache layer `il + p*(core_end - core_start)`, i.e. add `(T-1)*16`
cache layers. Requires a cache-only layer count (`n_layer_cache_all`) separate
from `n_layer_all`, because `n_layer_all` also drives tensor creation and the MTP
block. Touches `llama-hparams`, `llama-kv-cache`, `llama-memory-hybrid-idx`,
`llama-context` (memory sizing) and the `qwen4exp` graph (thread a `cache_il`
through `build_layer_attn*`). Keeps one decode call and full CUDA graph capture.
Cost: `(T-1)` copies of the core KV - ~2x the core cache, about +180 MiB at 32K
with `q4_0`.

**B. Multi-pass decode with state save/restore.** Run the core T times as
separate graph evaluations, saving and restoring the core's KV/recurrent state
between passes with the existing sequence state machinery
(`llama_state_seq_get_data` / `set_data`). No cache-layout change, but T
evaluations per token, no single CUDA graph, and the HC workspace has to be
carried across calls through an extra input tensor.

A is the right shape for this hardware (one graph, CUDA graphs, no host round
trips per pass); B is a smaller first step that can validate the adapter maths
against the reference before A lands.

## Recommended order

1. A's plumbing with `T=1` (no behavior change): `n_layer_cache_all`,
   `cache_il` threading, memory sizing.
2. Adapter tensors: GGUF names, loader fields, the `qwen4exp` graph ops for the
   workspace entry, the four mixers and the LoopCD blend.
3. Parity: `T=1` logits must match the stock checkpoint bit-for-bit, then the
   numpy golden vectors for `T=2/3` mixer outputs.
4. Then the measured comparison (accuracy per second, tokens) against stock.
