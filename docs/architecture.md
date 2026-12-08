# Why the laptop is the bottleneck

*Research report · audited engine baseline [6a513d8](https://github.com/LazyGreed/qwen4-35b-a3b-rtx3050/commit/6a513d89410ea0c40ccac79f3e6f742023f3f336).*

A 6 GiB device cannot keep the entire sparse model resident. The engineering objective is to minimize critical-path time per committed output token while preserving a useful model, not merely maximize an attractive TPS number.

```mermaid
flowchart LR
  P["Prompt / token history"] --> T["Target GPU: GDN, QSA, dense layers"]
  T --> R["MoE router"]
  R --> C["VRAM expert cache"]
  H["Host expert weights"] -->|"Cold expert misses over PCIe"| C
  N["NVMe: lazy Engram + cold KV"] --> H
  H <-->|"QSA staging"| T
  C --> T
  T --> D["DFlash2 or MTP draft"]
  D -->|"Verify and commit"| T
```

A useful cycle-level accounting model is

$$\mathrm{TPS} = \frac{\mathbb{E}[\text{committed tokens per cycle}]}{\mathbb{E}[T_{\mathrm{cycle}}]}.$$

The cycle is constrained by GPU computation, critical-path PCIe transfers, synchronization and other overhead. Overlapped work must not be double-counted. Historical counters are diagnostic, not physical link-bandwidth measurements; in particular the archived `eff_bw_gbs` values should not be interpreted as PCIe wire rate.

This report preserves the project’s mechanistic experiment history. Numerical observations not directly backed by the [archived receipts](benchmarking.md) are **reported historical results**, not independently replicated findings. The two throughput families (unpruned and approximate) must be kept separate.

## 1. The PCIe Roofline

Once dense projections, GDN recurrent state, and the hot MoE working set sit in VRAM, **GPU FLOPs alone do not determine end-to-end throughput.** Across decode and speculative verification cycles, `MoE sync_wait` consumes **`21.7–32.5 ms/cyc`** (~65% of total step time) stalling on cold expert weights crossing `PCIe Gen4 x8`.

> Any optimization that does not shrink `mb/cyc`, overlap or hide `sync_wait`, or increase committed tokens per PCIe transfer cycle vanishes behind the bus. This is why an `IQ2_S` Tensor Core kernel (`mmq-few.cu`) delivered a `+15–44%` microbenchmark speedup yet produced flat end-to-end throughput and was reverted.

### 1.1 Cutting Transfer Latency and Synchronization

- **Stream-specific MoE sync & hit-only H2D event arming (`7b88bfd`):** Prevents GPU compute from waiting on unrelated transfers when a layer hits the VRAM MoE cache.
- **Immediate DMA flush (`fcbf7c9`):** A single `cudaStreamQuery(copy_stream)` inside `moe_h2d_mark` kicks the CUDA driver to submit queued H2D DMA descriptors immediately rather than batching them lazily.
- **Mapped-memory doorbell + bounded SpinWait (`528ca29`):** Replaces coarse CUDA event waits in the MoE compute sync path with a zero-copy mapped-memory doorbell kernel and bounded CPU spin-wait (`LLAMA_MOE_DOORBELL=1`).
- **Ampere `sm_86` host/graph overhead removal (`47adbf8`, `c15ca56`):**
  - Target backend sampling (`-bs`) eliminates host round-trips (`+4.95 tok/s` on `rust_2k` alone).
  - A 4 MiB pinned async H2D ring (`GGML_CUDA_ASYNC_SET_TENSOR=1`) and fast-path multi-key CUDA graph replay (`GGML_CUDA_GRAPH_MULTI_KEY=1`, `GGML_CUDA_GRAPH_CHUNK_SIZE=0`, `GGML_CUDA_GRAPH_FAST_REPLAY=1`) lift `rust_2k` to `68.49` mean / `70.56` peak and `code_edit` to `67.55` mean / `71.69` peak (`69.87 / 72.27` with `GGML_CUDA_MMF_DETERMINISTIC=1`).
  - Guarding GDN recurrent state writeback with `(rep.keep && n_r > 0)` skips `30–60 MiB/step` of no-op writes.
  - Quantizing the lazy NVMe n-gram PLE table from `BF16` (`38.15 GiB`) to `IQ4_NL` (`10.73 GiB`, cosine similarity `0.9973–0.9976`, `VmPin=0`) cuts page-cache pressure and adds `+4.40 tok/s` warm `rust_2k`.

### 1.2 MoE Cache Eviction and Cross-Layer Co-Activation (`L2-A`)

With `256` experts per layer across `40` layers, only ~25–30% of experts fit in the `2,528–2,816 MiB` VRAM MoE cache. Eviction quality directly sets `mb/cyc`:

1. **41-layer weighted ClassLRU + S3-FIFO (`252537d` → `8d2b5f8`):** Allocates VRAM cache slots proportionally to empirical per-layer miss weights (`LLAMA_MOE_CACHE_WEIGHTS`), combines verify-batch hit weighting with S3-FIFO cold demotion, and uses pinned IDs D2H (`-10.5%` MoE PCIe traffic, `90.33%` hit rate at `62.17 MB/cyc`).
2. **Heat-profile warm-start (`19b4570`):** `LLAMA_MOE_PROFILE_LOAD` pre-populates the VRAM cache on boot from `profiles/slim2_40x256_heat.prof` (`1,745,696` recorded selections), removing the cold-cache ramp.
3. **Cross-layer future-cone eviction protection (`L2-A`, `f228a58`):** Even though global QSA attention has infinite causal range ($v_{\text{LR}} = \infty$), residual streams across adjacent MoE layers (`l → l+1`) are smooth enough that router activations at layer `l` carry strong predictive mutual information about layer `l+1`. `LLAMA_LIGHTCONE_MOE=1` maintains an online fixed-width `(l-1, e_prev) → top-8 (e_next, EMA score)` table (`~656 KiB` host RAM, `0` VRAM, `0.96` decay) and scales the victim age score of predicted next-layer experts by `0.25×` (`LLAMA_LIGHTCONE_MOE_PIN_SCALE`).

Protecting an already-resident expert does not itself issue a PCIe fetch; eviction policy is intended to preserve the routed computation. However, `L2-A` is workload-dependent. The archived comparison gives:

| Workload (`Slim2 + MTP`, `mc2560`) | `L2-A` OFF | `L2-A` ON | Delta |
| :--- | :---: | :---: | :---: |
| `rust_2k` @ 0K | `60.220 tok/s` | **`62.088 tok/s`** | **`+3.10%`** |
| `reasoning` @ 0K | `54.198 tok/s` | **`55.290 tok/s`** | **`+2.01%`** |
| `tool_calling` @ 0K | `56.490 tok/s` | **`58.459 tok/s`** | **`+3.49%`** |
| `rust_2k` @ 32K spilled | `43.983 tok/s` | **`47.860 tok/s`** | **`+8.81%`** |
| `code_edit` @ 0K | `59.694 tok/s` | `58.271 tok/s` | `-2.38%` |

In controlled A/B runs (`rust_2k`), `L2-A` cut PCIe traffic from `114.80 → 107.44 MB/cyc` (`-6.4%`) and raised hit rate from `82.19% → 83.28%` at `+0 MiB` VRAM.

## 2. Representational Alignment in Speculative Decoding

Speculative decoding amortizes the fixed `~27–33 ms` PCIe MoE transfer across multiple committed tokens per verification step, making **mean accepted draft length (`dl`)** a direct multiplier on bus efficiency.

### 2.1 The 3-Line Post-PLE Hidden-State Fix (`80938ab`)

In `engines/llama.cpp/src/models/qwen4exp.cpp`, the target model originally tapped `hc_stream_mean(ctx0, res_hc)` **before** Per-Layer Embeddings (PLE) and Hyper-Connection attention mixing to feed the DFlash2 drafter. Because DFlash2 was trained on post-PLE states, pre-PLE features systematically misaligned its conditioning.

Moving those 3 lines to tap `attn_mix.cur` **after** PLE nearly doubled DFlash2 mean accepted length (**`2.21 → 4.14`**) and lifted sustained `rust_2k` throughput by **`+36.7%`** (`51.49 → 70.37 tok/s`).

### 2.2 Dynamic Context Draft Vocabulary (`b3c29b5`) & EcoSpec

Static draft-vocabulary truncation (`32K`) shrank the draft LM-head read footprint but dropped rare identifiers, EOS, and `</think>` tokens. Replacing it with a **`32K + 1,024` dynamic context vocabulary** (`LLAMA_DFLASH2_VOCAB=32768`, `LLAMA_DFLASH2_DYN_ROWS=1024`) harvests up to `1,024` live tokens from the active prompt and generation stream, lifting `rust_2k` by `+4.0%` and `code_edit` by `+2.0%` while freeing `16 MiB` VRAM (`70.37` mean / `71.43` peak tok/s at `5,357 MiB` VRAM).

Online cost-aware speculation (`LLAMA_ECOSPEC=1`) picks $k^* = \arg\max_k \mathbb{E}[\text{committed}(k)] / (T_0 + k \cdot c_{\text{tok}})$ per step, paired with a `0.01 ms` suffix-match copy fast path (`LLAMA_HYBRID_COPY=1`) for repetitive code edits (`85.18 tok/s` peak).

### 2.3 Native MTP vs. DFlash2

Native MTP (`shared-Q4_0` / `shared-Q2_K`, `n-max 2`) shares target I/O and reaches `63.64` / `63.83 tok/s` (`59.89` warm 5-trial median) with `77–84%` acceptance. Capping MTP's context window via `LLAMA_MTP_N_CTX=8192` (`47adbf8`) reclaims **`330 MiB` VRAM**, allowing `mtp-l2a` to bump `--moe-cache-mib` to `2,816 MiB` (`59.96 / 58.48 tok/s` with `401 MiB` VRAM headroom).

## 3. Three-Tier Memory Hierarchy & Deep-Spill Fidelity

Static `256K` KV allocation starves the GPU MoE cache and OOMs on `6 GB`. Instead, QSA KV cache is tiered across three levels:

| Tier | Medium | Role & Budget |
| :--- | :--- | :--- |
| **Tier 0** | GPU VRAM | `LLAMA_KV_RESIDENT=16384` keeps the active `16K` QSA KV working set resident alongside GPU `k_stage`/`v_stage` buffers, freeing VRAM for `2,816 MiB` of MoE cache. |
| **Tier 1** | Host DDR5 | Reclaimable `mmap` + `32 MiB` pinned staging ring. Under `DEV_MODE=1` (cgroup v2 cap), `RssAnon` peaks at `1,429.83 MiB <= 2,048 MiB`. The archived soak nevertheless records swap growth from 199.24 to 1343.62 MiB and minimum system available RAM of 1001.93 MiB; anonymous RSS is not total memory use. |
| **Tier 2** | NVMe SSD (`btrfs nodatacow`) | `LLAMA_KV_SPILL_DIR` spills cold QSA pages (`720–1,440 MiB`) via `MAP_SHARED` (auto-`unlink()` on exit), while the `20.5B` Engram table streams lazily via `mmap`. |

### 32K soak and 192K overflow masking

- **32K continuous soak (`f228a58`):** Across `32,768` continuous tokens (`663.07 s`, `DEV_MODE=1`), crossing the `16K` spill threshold showed no observed median throughput cliff: pre-16K median **`49.45 tok/s`** → post-16K spilled median **`49.79 tok/s`** (`49.495 tok/s` overall, `0 MiB` post-spill VRAM drift, `0` thermal throttle at `83.6 °C`).
- **192K deep-spill needle recall (`a233df2`):** At `198K+` occupied tokens, unstaged QSA VRAM pool overflow entries initially leaked unmasked garbage logits into attention, failing needle recall in the archived sweep (`benchmarks/occupied_context_sweep.json`, `198,565` occ, `34.22 tok/s`, `needle_pass=false`). Masking `tail_idxs`, `pool_idxs`, and Tier-0 overflow entries to `-INFINITY` in `engines/llama.cpp/src/llama-kv-tiered.cpp` was reported to recover `192K` (`201,873` occupied tokens) needle recall (`CENTURION-OCC-192K-VORTEX63` **PASS** at `30.23 tok/s` decode / `214.81 tok/s` prefill, `5,561 MiB` VRAM). No matching post-fix machine-readable receipt is present at the audited head. **Limitation:** the reported needle recall recovery after masking unstaged overflow entries to `-INFINITY` does **not** establish full-attention logit or perplexity parity against an unspilled QSA baseline at `>16K` occupied context.
- **Memory-safety audit (`80938ab`):** Fixed a static `cudaMalloc` UAF/leak in `gated_delta_net.cu`, constructor-throw FD/`mmap` leaks in `llama-kv-tiered.cpp`, a CUDA graph replay `moe_h2d_wait_armed` race, and `move_head(0)` LRU age-masking.

## 4. Cache-aware tail pruning changes the problem

At each MoE layer, unpruned inference loads every routed expert on cache miss. The new `LLAMA_MOE_TAIL_PRUNE=K` mode in [6a513d8](https://github.com/LazyGreed/qwen4-35b-a3b-rtx3050/commit/6a513d89410ea0c40ccac79f3e6f742023f3f336) retains the top K routed experts plus cached tail hits, and redirects cold tail misses to zero slots. It therefore saves transfers by changing the computation, not by reproducing it more efficiently.

For a mixture output $y = \sum_i w_i E_i(h)$, the omitted contribution is $\Delta y = \sum_{i \in D} w_i E_i(h)$ for the dropped cold-tail set $D$, before any other routing or normalization changes. Small router weights alone do not certify a small final logit error. A 10-case smoke pass cannot establish equivalence.

Reported Slim2 stock versus prune-3: edit 86.36 → 102.77 TPS, traffic 136.39 → 26.67 MB/cycle, PPL 1.751 → 1.813. At the aggressive UD-IQ1_M k=4/prune-2 point: 162.26 TPS edit, 12.53 MB/cycle, math/tool failures. These measurements are historical notes, not raw receipts; see the [full frontier](benchmarking.md#experimental-tail-pruning).

The new hypothesis: as traffic shrinks, graph splits/host synchronization become more important. Profile and ablate GPU-side hit checks and graph fusion before attributing a speed ceiling to either one. Do not use pruning as the unqualified default.

## 5. Negative results (what failed and why)

Negative results constrain the design space as strongly as wins. These are historical experiment notes from the project; not every entry has a matching committed raw receipt. Preserve the negative outcomes, but treat causal explanations as hypotheses unless supported by a controlled ablation.

| Experiment | Measured Outcome | Root Cause |
| :--- | :--- | :--- |
| **`L1` Dynamic Spec Depth** (`n_max ∈ {1..4}`) | Regressed at `n_max=4` (`57.45 / 57.83` vs `58.42 / 61.53`); mixed at `n_max=3` (`60.50 / 60.01`) | Clamping `n_max` to `1` cut committed tokens per cycle faster than the `~13 MB/cyc` PCIe reduction paid back; fixed `n_max=2` MTP already sits near the amortization optimum. |
| **`L2-B/C` Proactive MoE H2D Prefetch** | `63.39 / 61.04` (`K=2, MC=2.0`) and `59.39 / 61.80` (`MC=12.0`); `mb/cyc` jumped `107.4 → 129.9` | `21.6%–27.1%` prediction precision wasted ~73–78% of speculative PCIe bandwidth. Removed from `llama-moe-cache.cpp`. |
| **`L3` 1-Layer-Ahead Async KV Prefetch** | `+8.4%` at 35K (`49.69`) but **`-6.5%` at 65K** (`46.82 → 43.80`), `+22–24 MiB` VRAM | 65K decode had `34,120` raw KV misses (`~1.1 ms/stage` H2D) vs `133,568` `posix_madvise` neighbor blocks (~4× wasted readahead) and disrupted contiguous-run coalescing. |
| **`IQ2_S` `mmq-few.cu` Tensor Core Kernel** | `+15–44%` kernel microbenchmark, **flat end-to-end** | Compute gains are completely hidden behind `21.7–32.5 ms` PCIe `sync_wait`. |
| **Static / Adaptive MoE Reweighting** | Did not beat calibrated 41-float `LLAMA_MOE_CACHE_WEIGHTS` | Static empirical miss weights already capture steady-state layer skew. |
| **P-Core Thread Affinity & CPU Token-Sort** | No decode speedup on `i5-12450HX` | Host scheduling and CPU MoE sorting are off the critical path when `cpu-share=0`. |
| **MoE Scratch Slots** | No net TPS gain + extra complexity | Extra slot indirection did not reduce PCIe `mb/cyc`. |
| **FlashHead Sparse LM Head** (`4.95 MiB`) | Shaved `~0.60 ms` sync (`+1.44 tok/s` `code_edit`), regressed dense `rust_2k` | Ceiling too small to justify dense-coding accuracy loss. |
| **`-ctk/-ctv iq4_nl`** | Saved `110 MiB` VRAM, slashed decode `50.09 → 27.58 tok/s` | Dequantization overhead destroys attention throughput; keep `q4_0`. |
| **Kinetic CUDA Port** | Missing Qwen4 HC, QSA, and multi-stream MTP on CUDA | `engines/llama.cpp` remains unblocked; `engines/kinetic/` removed. |

## 6. Open directions

- **Layer-wise sensitivity-aware quantization (`L4`, deferred):** Profiling `Slim2` (`9,612 MiB` MoE, `86.40 MiB/cyc`) showed an inverted bit-allocation relative to PCIe streaming: early layers (`L00–L05`, `90.2%–98.1%` cached, highest perturbation amplification) are quantized down to `IQ1_S`/`IQ1_M`, while late miss-heavy layers (`L20`, `L32–L33`, `L35–L39`, `L39` alone burning `5.95 MiB/cyc` at `74.48%` hit) are bloated with `IQ3_S` (`274–330 MiB/lyr`). Rebalancing bits toward hot early layers and compressing cold late experts projects a `-22.5%` to `-39.8%` PCIe traffic reduction once full `Q8_0`/`BF16` source weights and a matching `.imatrix` are available for quality-gated requantization.
- **Ampere `sm_86` kernel fusion:** Fusing 4-stream rank-256 hyper-connections, GDN updates, and `IQ2_S` dequantization only if future cache/quant reductions shift the bottleneck off PCIe `sync_wait`.

## 7. Falsifiable next experiments

| Hypothesis | Control and acceptance criterion |
|---|---|
| Cache-aware pruning is useful | Same checkpoint, prompt, seed, residency and draft configuration; compare exact output/logits, task correctness and PPL, then Pareto frontier across k/prune settings. |
| Graph splits dominate the low-traffic regime | Capture per-cycle H2D bytes and CUDA timeline; matched no-prune/prune runs with and without graph optimization. No quality regression for the graph-only change. |
| Deep spill is correct | Post-fix receipt with multiple needle positions, full-reference logit checks where feasible, 512/2K decode and capacity/headroom constraints. |
| L4 improves the trade-off | Matched checkpoint provenance, calibration and sensitivity experiments, held-out quality gate before full-system benchmark. |
