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

The loop topology (from upstream `sliderforthewin/Looped-Qwen4-35B-A3B`, `QWEN4_35B_LOOP_PLAN.md`): prelude `L0..11` runs once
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

## Engram cost model and where to optimize

**Structure.** One PLE layer at index 1 (`ple_one_indexed_layer_id=2`), `n_gram=3`,
`heads_per_gram=8`, so `n_heads = (3-1)*8 = 16` (`qwen4exp.cpp:209`), head width
128. The window is the current token plus 2 predecessors from the attention KV
cells, reset to EOS on EOS or a missing cell (`qwen4exp.cpp:1636`). The hash is
`mixed = t0*m0 ^ t1*m1 ^ ...`, then `row = mixed % head_vocab[h] + head_offset[h]`
(`qwen4exp.cpp:1653-1661`): 16 rows gathered per token (`qwen4exp.cpp:1729`) from
one shared `160,003,584 x 128` table. The depthwise causal conv has kernel 4,
dilation 3 and 9 history rows per sequence (`qwen4exp.cpp:1783-1785`,
`llama-hparams.cpp:298`). It is injected into all 4 hyper-connection streams by
`ggml_add(hidden, ggml_add(gated, conv_out))` (`qwen4exp.cpp:1814`).

**Row bytes.** Q4_0 = 72 B and Q2_0 = 36 B per 128-wide row (4 or 2 blocks x 18 B),
so 1152 B/token at Q4_0 and 576 B at Q2_0. The shipped engram shard is
10.73 GiB / 160,003,584 rows = 72.0 B/row, i.e. Q4_0.

**Measured.** `bench_ngram_simple_16k.json`: cold = 12,054.9 MiB NVMe for 13,288
prompt tokens = 0.907 MiB/token; warm = 1.59 MiB/token.
`bench_mtp2_cache512_16k.json`: cold = 1.59 MiB/token. Row bytes are 0.12% of
that.

**Pages, not rows.** mmap faults 4 KiB pages: 56 rows per page at Q4_0 and ~16
distinct pages per token (collision probability ~4e-5), so the effective traffic
is 64 KiB/token = 6.9% of cold and 3.9% of warm reads. Over a 16k prompt that is
~1 GiB of page cache for ~18 MB of useful rows.

**Critical path.** The gather is one graph node fed before layer 1;
`madvise(WILLNEED)` is issued immediately before the graph
(`llama-mmap.cpp:1129`), so it overlaps at most one layer. 16 random faults at
~80-100 us is ~1.3-1.6 ms/token (estimate) against a 40.0 ms warm decode step.

**Recurrent depth.** The gather runs ONCE per token because PLE is in the prelude
(layer 1 < `core_start`), `ple_emb` is built outside the loop (`qwen4exp.cpp:634`)
and `build_ple` is called once (`qwen4exp.cpp:707`). This is correct and should be
guarded by an invariant. If it moved inside the loop, table reads would not
increase (same `ple_emb`) but the conv history row would advance T steps per
token - a correctness bug - and, if the gather were rebuilt, T=3 would give 48
pages = 192 KiB/token (+128 KiB/token, +2 GiB over 16k, ~+2.6-3.2 ms/token
estimated).

**Candidate optimizations, ranked.**

1. Attribute PLE I/O first: only keep an engram optimization if PLE-attributable
   cold reads are >=10% of `nvme_read_mib` or warm decode improves >=5%. Current
   evidence predicts ~7%, so expect to drop it.
2. A hot-row cache (exact, zero quality risk): 1M rows at Q4_0 is 72 MB,
   estimated 20-30% hit rate.
3. Q2_0 table: halves rows and frees 5.4 GiB of page cache for experts, no
   per-token page-count win.

Frequency pruning is high quality risk: rare n-grams are names and entities,
exactly what the needle cases test.
