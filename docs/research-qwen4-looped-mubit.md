# Looped Qwen4 and Mubit n-gram memory: what the adapters contain

Notes from the published artifacts (read with `uv run python`, safetensors
headers only). Both are small overlays on the same base model we serve.

## Looped Qwen4 (`sliderforthewin/Looped-Qwen4-35B-A3B`, MIT)

`mlx/default_t3/loop_adapter_mlx.safetensors`, 24.5 MB, 54 tensors, all F32:

| prefix | count | shapes |
|---|---:|---|
| `workspace_entry.*` | 4 | the HC workspace entry |
| `mixer.{15,19,23,27}.norm.weight` | 4 | `[4, 2048]` |
| `pass.{1,2}.mixer.{15,19,23,27}.{gamma,gamma_tanh,one_plus_dkappa,one_plus_dkappa_tanh}` | 38 | `[4, 2048]` |

No LoRA pairs: the `22.8 MB` sushi variant strips the 342 zero `lora_b` pairs, so
the adapter is only the hyper-connection machinery.

The loop topology (`docs/QWEN4_35B_LOOP_PLAN.md`): prelude `L0..11` runs once
(PLE at `L1`), the core `L12..27` (4 macro-blocks) runs `T` times, coda `L28..39`
once; `T=2` is 56 effective layers, `T=3` is 72. The cross-pass mixers sit after
layers 15, 19, 23 and 27, feeding the next pass's workspace. `LoopCD-Hidden`
blends the first pass's hidden state back in (`omega`, `ref=first|prev`) at zero
extra FLOPs and zero extra cache.

## Mubit n-gram memory (`MubitLabs/...-NGram-Memory-512`, Apache-2.0)

`mubit_ngram_512_sparse_patch.safetensors`, 10.2 MB, 10 tensors, metadata
`format=mubit_q2_sparse_ngram_patch_v1`, `ple_one_indexed_layer_id=2`,
`split_ngram_parts=128`, `num_sparse_rows=6144`, `k_facts=512`,
`includes_tail_readout=true`:

- `ple_sparse.{fact,global_row,head,local_row,shard}_indices`, i64 `[6144]`:
  which PLE rows a fact touches, addressed by shard and local row.
- `ple_sparse.delta_rows_bf16`, BF16 `[6144, 128]`: the row deltas.
- `tail_readout.layer_{36..39}.delta_w_bf16`, BF16 `[2048, 512]`: a shared-expert
  readout on the last four layers.

The PLE table is `160,003,584 x 128` rows (20.48 B parameters, layer 2), so 512
facts touch 0.00384% of it. The overlay is a row-addressed delta at the PLE
lookup: base weights stay untouched, and dropping the patch is the unlearning.
Reported: 100% canonical / 90.5% rephrase recall, 6/6 retention, 0.25 ms
unlearning - to be reproduced, not assumed.
