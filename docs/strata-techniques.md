# Strata techniques worth taking to Qwen4 on 6 GB

> **Centurion Phase 3A/3B status (`HEAD=050ce5f`):** Centurion has shipped Tiered 16K QSA KV + 256K NVMe Spill (`LLAMA_KV_RESIDENT=16384`, `LLAMA_KV_SPILL_DIR`, GPU `k_stage`/`v_stage`, **`71.69 tok/s`** 256K `code_edit`, **`39.52 / 38.52 / 36.42 tok/s`** at `35K / 65K / 96K` occupied with `KEY_96K` needle **PASS**), Native MTP `shared-Q4_0` (**`62.65 tok/s`** all-time `rust_2k` record, `63.83` `code_edit`), and 41-layer weighted ClassLRU + S3-FIFO (`90.93%` MoE hit / `270.63 GB/s` @ `mc3072`). External control **Strata `0.1.75.1` Compact + `Qwen4-35B-A3B-MTP.strata` (`128K, q4_0`)** measures **`16.60 tok/s`** (`rust_2k`) and **`23.80 tok/s`** (`code_edit`) — our `Slim2` MTP `62.65` / DFlash2 `71.69` is **3.77× / 3.01× faster**.

Status: historical Strata audit. All numbers marked
"(Strata)" are the Strata authors' measurements on their hardware, not ours;
our own figures are marked unmeasured.

Reference engine: MIT-licensed Strata, `github.com/Niko1221/Strata`. Our engine
is the llama.cpp fork in `engines/llama.cpp`. Target: Qwen4-35B-A3B
(`qwen4exp`: 40 trunk layers + MTP block, 10 full-attention layers with 2 KV
heads x 256 head dim, 30 DeltaNet/GDN layers, QSA sparse indexer with a 4-token
pool and 2048-token budget, 256 experts/layer, 8 active, hyper-connections) on
an RTX 3050 6 GB, 20 GB RAM, NVMe, 12 threads. Context target 262,144, generation
32,768.

The interesting part of Strata is not its kernels: it is the residency policy
for experts and KV, and the fact that its speculative controller is priced
against the same residency. That maps directly onto a 6 GB card.

## 1. Expert residency and prefetch

### What Strata does

| Mechanism | Strata source |
|---|---|
| Router lookahead: BF16 host copies of every layer's router; when layer `l` is dispatched, a worker applies layer `l+1`'s router to layer `l`'s MoE input, takes top-k, drops resident experts, warms the rest | `include/strata/core/expert_source.hpp:326-370`, `src/core/expert_source.cpp:3585` (`submit`), `:3701` (`run`) |
| Bounded I/O queue: `FileExpertSource::io_q_` capped at 512, newest first, oldest dropped; `warm_scored` admits by confidence vs queue pressure, per-window byte budget, per-job deadline; `TwoPriorityExpertScheduler` gives demand priority over speculative 512 KiB chunks, `drop_stale`, per-projection readiness | `src/core/expert_source.cpp` |
| `ExpertCache`: int32 residency table (slot or -1), admit never evicts (profile fill, per-layer admission ranges) | `include/strata/core/expert_source.hpp` |
| Adaptive tier in `generate.cpp`: usage counts, decay 0.7, adapt every 4, up to 96 swaps, min gain 1.5 -> LFU-with-decay eviction | `generate.cpp` |
| Exclusive residency: swap copies the evicted slot D2H into a pinned exchange buffer and the incoming expert from the pinned RAM complement into that slot; commit moves the blob in the complement. No expert exists both on GPU and in RAM. `STRATA_EXCHANGE_ROTATE=1` transfers ownership instead of copying | `src/core/expert_source.cpp` |
| Async transfers: pinned+mapped RAM complement, pinned stage buffers with `cudaEvents`, per-card adapt streams, `--adapt-async` state machine (Idle/Pick/CopyBack/SwapIn/RamFence/Commit), `STRATA_ADAPT_OVERLAP`/`_LAG`/`_NOWAIT`, `STRATA_DMA_BATCH` with `cudaMemcpyBatchAsync` | `src/core/expert_source.cpp`, `generate.cpp` |

Lookahead confidence is `(k-j)/k * 0.5^dj` for rank `j` and depth distance `dj`.
Depth defaults to 1, clamped 1..4, and is set to 2 when I/O prefetch / SSD is
active.

### Tunables and their defaults (Strata)

| Flag / env | Default |
|---|---|
| `--adapt-every` / `--adapt-swaps` | 4 / 96 |
| `--adapt-decay` | 0.7 (0.92 at mid coverage) |
| `--adapt-min-gain` | 1.5 |
| `--adapt-async` | 0 |
| `STRATA_FS_SLOTS` / `_BUDGET` / `_ADMIT` / `_DEPTH` / `_AHEAD` | 0 / 32 / 1 / 4 / 1 |
| `STRATA_IO_PREFETCH` / `_PF_THREADS` / `_PREFETCH_DEPTH` / `LOOKAHEAD_K` | on / 8 / 2 / 10 |
| `STRATA_PF_SCHED` / `_PF_MINCONF` / `_PF_BUDGET_FRAC` / `_PF_TARGET` / `_PF_GATE` | 0 / 0.5 / 0.5 / 0.5 / 1 |
| `STRATA_FETCH_THREADS` | 8 |
| `STRATA_EXCHANGE_ROTATE` / `STRATA_DMA_BATCH` / `_LAG` / `_OVERLAP` | 0 / 0 / 1 / 0 |

### What we already have

`engines/llama.cpp/src/llama-moe-cache.cpp` / `.h`:

- per-layer slot map in host memory; the scheduler's slot-map copy callback
  uploads the missing experts;
- class-LRU with a combined recency/frequency score (CRF, half-life 128
  tokens);
- CPU-share misses (misses computed on the CPU from host experts instead of
  being uploaded) once the cache is full;
- flags `--moe-cache-mib` and `--moe-cache-cpu-share`
  (`common/arg.cpp:2764`, `:2774`), plus `-ncffn/--n-cpu-ffn`.

Missing against Strata: router-lookahead prefetch, a pinned complement with
explicit exchange ownership, and the async adapt state machine. Our cache
decides on demand; Strata decides one layer ahead.

### What is worth porting

1. **Router lookahead on top of `llama_moe_cache`.** We already have the host
   router weights (the layer is partly CPU-resident) and a slot map; the missing
   piece is a worker that applies layer `l+1`'s router to layer `l`'s MoE input,
   takes top-k, subtracts resident experts, and warms the rest. Keep Strata's
   confidence formula and depth clamp, and set depth 2 for the NVMe tier.
2. **Bounded queue with demand preemption.** A 512-entry cap, newest-first
   drop, per-window byte budget and per-job deadline, with demand chunks
   beating speculative ones. Without the cap, lookahead competes with demand
   fetches for the same NVMe.
3. **Pinned complement with exchange ownership.** Today a miss either uploads
   or runs on the CPU, so expert bytes can exist on both sides. A pinned arena
   with copy-back-then-swap-in, and a rotate mode that transfers ownership,
   removes the duplicate. This is what makes the RAM budget honest.
4. **Async adapt state machine.** Idle/Pick/CopyBack/SwapIn/RamFence/Commit
   with pinned stage buffers and events. We can start with overlap off
   (`--adapt-async 0` equivalent) and only enable overlap once the state machine
   is correct.
5. **LFU-with-decay adaptive tier.** Our CRF score is already close; adding
   periodic decay and a minimum-gain gate is small. Worth doing after the
   prefetch path exists, since it only pays when the cache is churning.

Acceptance for (1): with a fixed prompt, speculative warms must not increase
demand-miss latency, and the hit rate of the next layer's top-k must be
recorded. Currently unmeasured.

## 2. KV residency and quantization

### What Strata does

- `--kv-resident N` keeps `max(N, floor)` cells per QSA layer in VRAM, the rest
  in pinned device-mapped RAM; 0 (default) means all VRAM. Floor is 4096 cells
  on CUDA (`STRATA_KV_RESIDENT_MIN`). The host copy is authoritative; VRAM holds
  pages of 4 cells (one indexer block); `page_table` maps block -> slot or -1;
  victim selection is CLOCK/second-chance; writers update host and slot. Prefill
  uses a one-layer staging pool; `STRATA_KV_PREFETCH=1` overlaps next-layer
  uploads (5.3% at 32K, 4.1% at 64K, no decode gain) (Strata).
- **K8V4**: K is plain INT8 (fp16 scale per 64), V is Walsh-Hadamard-rotated
  Q4_0, rotated back after; only V is rotated. 816 B/cell: at 256K that is
  2.0 GiB against 2.6 (int8), 5.0 (fp16), 1.4 (q4_0) (Strata). KL vs fp16 on an
  A6000: int8 0.0070, fp8 0.0080, k8v4 0.0101, q4_0 0.0113; the needle was found
  in every format; k8v4 costs 2-5% prompt speed (Strata).
- **The QSA indexer is not quantized**: pooled block keys are FP32, 128 B per
  token per layer, about 320 MiB VRAM at 256K for 10 layers, and are not
  streamed with the KV. Selection: per-cell score = sum over heads of
  `relu(dot(pooled, q)) + bias`, width `min(n_kv, 2048+3)`, radix top-k;
  wide/cluster/split variants past 65536 cells.
- **Prefill borrow**: the prompt path borrows expert-cache slots as workspace
  and refills them; `--no-prefill-borrow` reserves them (2-5% faster prompt,
  10-23% slower decode on Intel) (Strata).
- 1M context measured (Strata): 1,048,576 cells, needle answered, 2,883 tok/s
  reading new tokens, 110 tok/s decode, 3.09 GiB pinned K/V.

### What we already have

KV cache types `q8_0`, `q4_0`, `f16`, and the QSA indexer inside the cache
(`engines/llama.cpp/src/llama-kv-cache*`, QSA selection in the `qwen4exp`
graph). No host-resident KV tier, no page table, no K8V4.

### What is worth porting

1. **Host-resident KV streaming with a CLOCK page table.** Our 10 full-attention
   layers are 2 KV heads x 256 head dim; at 256K the fp16 KV alone is far past
   6 GB. A host-authoritative copy with 4-cell pages and a VRAM victim scan is
   the single biggest context enabler. Start with `--kv-resident` semantics and
   prefill staging; add `STRATA_KV_PREFETCH` only if the overlap shows up.
2. **int8 or K8V4 KV.** K8V4 is the better capacity/quality point than q4_0 on
   Strata's numbers, and the rotation is cheap. Needs a Qwen4 quality check
   (needle + short-answer regression) before it becomes a default. Unmeasured
   for us.
3. **Keep the indexer separate.** The FP32 pooled keys are about 320 MiB at 256K
   for 10 layers (Strata). That is a fixed cost we must budget explicitly rather
   than stream.

Not worth porting: nothing here is entirely worthless, but the prefill borrow
is a trade against decode and our decode budget is tighter than Strata's.

## 3. Quantization packs, speculation, recurrent depth

### Quantization pack

Strata's `.strata` pack has 6 sections: a zstd JSON manifest, an expert
directory of 32-byte entries (`expert_id`, `gu_code_id`, `dn_code_id`,
`cluster_id`, offsets, sizes), and a `vram_load_order` priority table. Codecs
are 256-weight superblocks with 4x64 sub-groups (S1_25 48B, S1_5 58B,
S2_K..S8_K 70..262B), FWHT rotation, and NVFP4/MXFP8/GGUF passthrough.

The mixed-precision allocation policy and any QAT are **not** in the MIT
source; only the mechanism that consumes such a plan is. A hybrid for us:
keep a per-expert directory plus manifest, add LMQ-style rotations before S_K
encoding, and drive per-expert format choice from measured router frequency
plus residency. Our per-expert measurements are not done.

### Speculation

Strata's drafters and controller:

| Piece | Strata source | Notes |
|---|---|---|
| `MtpDrafter` | `core/mtp.cpp` | MTP draft |
| `SuffixDrafter` | `spec/suffix_drafter.cpp` | trigram, `WAYS=4`, `min_match=3`, capacity `2^19` |
| `CostModel::step_ms` | `spec/controller.cpp` | prices dense + CPU-miss + sync + draft; the CPU-miss term uses VRAM hit rate, i.e. it is residency-aware; returns `k=0` unless the best beats plain decode by `min_gain=0.05` |
| Draft policy | `spec/draft_policy.cpp` | learns per-context-bucket window costs, `kDecay 0.97`, 3% margin over MTP |

Ours: MTP drafting and n-gram lookup drafting in
`engines/llama.cpp/common/speculative.cpp`. The gap is not another drafter; it
is the **pricing**. Our controller does not know what an expert miss or a KV
page miss costs. Porting `step_ms`-style costing on top of our residency
counters is the high-value piece.

### Recurrent depth (loop)

Strata: `Loop.safetensors` is `strata_dual_coda_loop_v1`, default `T=2` (max 3),
core layers 12..27, coda 28..39, each pass starts from the anchor residual at
layer 12 with a gated residual update; the coda LoRA is gated by the
think start/end ids (`--loop-direct-t1`, `LOOP_BYPASS_EFFORT_OFF`); on Qwen4 the
MTP draft layer is off while Loop is on; about 268 MiB FP32 adapter at `T=2`
plus GDN/QSA state per pass.

Ours: loop adapter sidecar loading and `T=1..3` recurrent passes
(`docs/loop-integration.md`). The loop itself is not the porting target here;
its *interaction* with residency is: each pass keeps its own KV, QSA indexer
cache and GDN state, so loop passes evict expert cache and disable drafting.

## 4. What we already have (summary)

| Area | Ours | Strata extra |
|---|---|---|
| Expert cache | per-layer slot map, CRF class-LRU, upload on slot-map copy, CPU-share misses (`src/llama-moe-cache.*`) | lookahead prefetch, bounded queue, pinned complement/exchange, async adapt |
| KV | `q8_0`/`q4_0`/`f16`, QSA indexer in cache | host-resident tier + CLOCK page table, K8V4 |
| Spec | MTP + n-gram lookup (`common/speculative.cpp`) | residency-aware cost model, learned draft policy |
| Loop | sidecar adapter, `T=1..3` passes (`docs/loop-integration.md`) | same idea, differently wired |

## 5. Porting priorities for 6 GB VRAM / 20 GB RAM

1. **Router-lookahead prefetch** on top of `llama_moe_cache`, feeding a bounded
   queue with demand preemption.
2. **Pinned host complement with exchange ownership** (no duplicate expert
   bytes) and an async adapt state machine.
3. **Host-resident KV streaming** with an int8/K8V4 cache and a CLOCK page
   table.
4. **Residency-aware speculative controller** that prices CPU misses.
5. Keep **prompt lookup drafting over MTP** on 6 GB: the MTP draft layer is a
   third of VRAM.
6. Run **loop passes only for thinking requests**: they disable drafting and
   evict expert cache.

## 6. Risks

- **Page-cache vs pinned-arena accounting.** A pinned complement is charged
  against our 20 GB differently from mmap'd weights in the page cache. Our
  measured 32K profile (`docs/g02-memory-pressure.md`) shows zram absorbing
  swap while NVMe reads were file-backed expert/engram faults, not swap; a
  pinned arena changes that picture and the accounting has to be redone.
- **20 GB cannot pin the working set.** 10,240 experts of a 26.75 GiB IQ3 pack
  do not fit in RAM, so an SSD tier remains and the queue/deadline logic is not
  optional.
- **QSA indexer FP32 growth at 256K** (about 320 MiB for 10 layers, Strata):
  fixed cost that competes with expert slots.
- **Prefill borrow hurts decode.** Borrowing cache slots for prompt workspace
  is a measured decode loss on Strata's Intel runs; do not adopt it by default.
- **Lookahead can thrash.** Speculative warms that displace useful residents
  make decode slower; the confidence gate and the minimum-gain check exist for
  that reason, and we should keep both.
- None of the capacity, quality or speed claims in this document have been
  measured on Qwen4 yet.
