# Architecture & Hardware Roofline

This note models the exact physical bottlenecks of serving `Qwen4-35B-A3B-Cyber` (`Q4_K_M`, `30.63 GiB`) on a `5,826 MiB` VRAM laptop GPU and documents each verified kernel/runtime win (`P4–P21`) alongside falsified hypotheses (`P18` zero-copy, `P19` `M=63`, `P21-A` `DENSE_OPT`).

## 1. The Physical Deficit

`Qwen4-35B-A3B` has `40` layers (`30` linear recurrent DeltaNet + `10` full GQA attention) and `256` MoE experts per layer (`10,240` total; `top-8` routed + `1` shared). Each expert is `~2.82 MiB` (`Q4_K` gate/up + `Q6_K` down), totaling `28.8 GiB` of MoE weights plus `~2.91 GiB` of resident dense weights, buffers, and DFlash2 `Q8_0` drafter.

```
30.63 GiB Q4_K_M on Samsung PM9A1 TLC (4.55 GB/s QD6 O_DIRECT; 5.0x vs Micron QLC)
  └── 8,192 MiB Pinned Host RAM Expert Cache (2,904 experts = 28.4%, AVX-VNNI @ 32.1 GB/s)
        └── 5,826 MiB RTX 3050 VRAM (2.91 GiB dense + 2,380 MiB Elastic Cache = 843 experts = 8.2% = 21/layer)
              └── PCIe 4.0 x8 (12.74 GB/s H2D, asyncEngineCount=2)
```

At `1` uncached token (`M=1`, `k=8`), loading `40 × 8 = 320` experts requires `902 MiB` of weight traffic:

$$\text{Roofline}_{M=1} = \frac{12.74\text{ GB/s}}{0.902\text{ GB/tok}} \approx 14.1\text{ tok/s (RAM-warm)} \qquad \text{or} \qquad \frac{4.55\text{ GB/s}}{0.902\text{ GB/tok}} \approx 5.0\text{ tok/s (PM9A1 cold)}$$

## 2. Speculative Cycle Economics & The 6 GB Silicon Ceiling

Drafting `K` tokens with DFlash2 `Q8_0` (or suffix-copy) and verifying `M = K + 1` tokens in one forward pass amortizes every expert load across all `M` tokens. For a cycle accepting $\bar{a}$ tokens:

$$t_{\text{cycle}}(K) = t_{\text{draft}}(K) + t_{\text{dense}}(M) + \frac{B_{\text{PCIe}}(M)}{12.74\text{ GB/s}} + \frac{B_{\text{SSD}}(M)}{4.55\text{ GB/s}}, \qquad \text{TPS} = \frac{\bar{a}}{t_{\text{cycle}}(K)}$$

**Why `200 tok/s` is physically unreachable on 6 GB (`Q4_K_M`):**
At `M=8` (`max_copy=7`, peak `VERBATIM_EDIT` regime), telemetry measures `~57 MiB/tok` PCIe (`4.5 ms/tok` @ `12.74 GB/s`) + `3.8 MB/tok` SSD (`0.8 ms/tok` @ `4.55 GB/s`) + `2.91 GiB / 192 GB/s / 7 = 2.2 ms/tok` dense = **`~7.5 ms/tok` (`~133 tok/s`) absolute zero-overhead hardware floor** before CUDA compute, kernel launch latency, DFlash2 overhead, or partial accepts. Widening `M > 8` (`P19`: `M=16..63`) touches `40–60` unique experts/layer, exceeding the **`21` VRAM slots/layer** limit and thrashing both VRAM and SSD caches.

## 3. Memory Hierarchy & Elastic VRAM (`P5–P8, P14, P15, P21-C`)

- **Elastic VRAM Cache + `KV_GPU_LAYERS=4` (`P6`):** Keeps 4 of 10 full-attention KV layers resident in VRAM (`+36.3%` at `92.6K` context), host-mapping the other 6 (`KV_HOST=1`) for `0` OOM up to `131,072` context.
- **Cooperative Tiering (`P7`) + `HOST_CACHE_MIB=8192`:** Pins `2,904` experts in host RAM without `VmSwap` thrashing (unlike `10240 MiB` which pushed `947 MiB` into `zram0`).
- **Offset-Sorted Parallel `O_DIRECT` + Samsung PM9A1 (`P15`):** Flattened `HostExpertStore::fetch_batch` Pass 3 into offset-sorted per-tensor `O_DIRECT` reads across `io_pool`. Moving the `30.63 GiB` GGUF from Micron QLC (`0.68–0.90 GB/s`) to Samsung PM9A1 TLC (`1.78 / 3.41 / 4.55 GB/s` at `QD=1/3/6`, `4.0x–6.7x` faster) nearly doubled cold Exact throughput (`10.69 -> 19.50 tok/s`).
- **Layer-Aware `P14` Prefetch:** Non-blocking prefetch thread warms next-layer RAM misses while GPU computes current layer (`~4–6%` cold-miss reduction).
- **Eviction-Blocking Slot Pinning (`P21-C`, `ik2_host_store.hpp`):** Added per-slot refcount `P.pin[s]` + rollback so host RAM experts stay pinned across async CPU-RAM MoE execution while concurrent `fetch_batch` NVMe reads populate other slots safely.

## 4. Exact vs. Approximate Compute Tracks (`P5, P13, P16, P17, P18, P21-B/C`)

### Exact Track (`q4km-lossless`, `COLD_CAP=0`) — Hybrid CPU-RAM || NVMe || GPU-Miss Engine
1. **P13 CPU+GPU Split (`CPU_SPLIT_PCT=70`):** Routes RAM-resident cold misses to CPU `AVX-VNNI` (`32.1 GB/s`) instead of saturating PCIe 4.0 ×8 (`12.74 GB/s`), lifting single-prompt Exact `10.40 -> 17.77 tok/s`.
2. **P16 Async CPU-RAM || GPU-Miss Overlap:** Decoupled `PendingCpuMoe` + `cpu_out_done_ev` in `gpu_engine.cu` so GPU `if (has_misses)` kernels launch *before* `cpu_moe_q4k_forward()`, running CPU RAM experts concurrently with GPU VRAM/DMA misses (`20.61 -> 23.02 tok/s`).
3. **P17 `ColdMoeWorkerPool` + Zero-Barrier `AVX-VNNI`:** Adapted Wave 100–104 patterns (`0x1d1e/qwen4-35b-a3b-rtx5070ti`) into `moe_cpu_avx.cpp`: persistent `4P+4E`-pinned spin-wait pool (`0` OpenMP barriers), zero-barrier pipelined Phase 1 -> Phase 2 atomic tile stealing with inline L1/L2 last-tile `quantize_q8k`, and 4-row `M==1` + `MT=1..4` zero-spill `Q4_K` `AVX-VNNI` microkernels (`max_rel <= 2.9e-6`). Lifted single-prompt Exact to **`25.82 tok/s`** (`2.48x` vs P13 GPU baseline) and strict 5-trial Exact `REASONING_4K` to `19.44 tok/s`.
4. **P18 Zero-Alloc RAM Fast Path:** Replaced heap allocation in `HostExpertStore` with stack `slot_ptrs[64]` via `get_ram_ptr_touch()`.
5. **P21-B Grouped `Q4_K x Q8_1 __dp4a` on `use_overlap` (`gpu_engine.cu`):** Enabled grouped `__dp4a` (`TINTERO_QWEN4_OVERLAP_GROUPED=2` default) for `M >= 2` Q4_K hits & misses via `want_hit` + `bucket_slot` scatter reusing `d_bucket_pos`.
6. **P21-C Async CPU-RAM MoE || NVMe `O_DIRECT` (`moe_cpu_avx.{hpp,cpp}`, `gpu_engine.cu`):** Pool-owned scratch + `dispatch_async()` (keeping core 0 free for `io_pool` NVMe `O_DIRECT`) fired *before* `fetch_batch`, joined via `wait()` (`TINTERO_QWEN4_CPU_ASYNC_OVERLAP=1`). Swept 5/5 Exact workloads (`15/15` pass): `REASONING_4K` **`23.60 tok/s`** (`24.30` peak, `+21.4%` vs P18), `VERBATIM_EDIT` **`22.41 tok/s`** (`+39.7%`), `AGENTIC_REAL` **`15.31 tok/s`** (`+19.0%`).

### Approximate Track (`q4km-dflash2`) — Layer-Wise Cold Budgets (`P5`)
Caps cold misses per layer at `COLD_CAP=4` (middle layers `[6..34)` at `COLD_MID_CAP=3`) with L2-RMS weight renormalization. Cuts PCIe/SSD traffic `~3x` while holding **`9/10`** on the quality gate (`PPL 1.518` vs `1.441` Exact). `CPU_MOE=0` remains default for warm Approx (`36.94 tok/s` warm vs `34.89` with `SPLIT_35`, though `SPLIT_35` hits `39.38 tok/s` cold). With P20c + P21-B+C, Approx reaches **`43.85 tok/s`** (`43.90` peak) on `VERBATIM_EDIT`, **`30.37 tok/s`** on `SUSTAINED_2K`, and **`37.68 tok/s` peak** on `REASONING_4K` with **`0.0 MiB` swap**.

## 5. Speculative Economics (`P4, P9, P11, P12, P20b, P20c`)

- **Cost-Aware Adaptive DFlash2 (`P11`):** Dynamically selects draft length `K in [1..7]` from acceptance EMA vs miss penalty.
- **Suffix-Copy Speculation (`P12`):** Zero-compute `n`-gram suffix copy for verbatim edits and tool templates (`VERBATIM_EDIT` `40.52–43.85 tok/s`).
- **Gated Fast-Promote Bandit (`P20b/P20c`, `protocol.cpp`):** Jumps to `got + 2` on 2-step full-accept streaks when `cost_cnt[next_d] < 2 || next_tps >= 0.92 * best_tps` (with `cost_rounds % 24` periodic probe). Delivered 5/5 Exact wins (`+5.8%` to `+10.7%` decode, `-15–21%` TTFT) while avoiding Approx `SUSTAINED_2K` over-drafting (`30.21 -> 30.37 tok/s`).

## 6. Falsified Hypotheses (Archived & Reverted)

| Experiment | Hypothesis | Measured Outcome | Decision |
|---|---|---|---|
| **P21-A `TINTERO_QWEN4_DENSE_OPT=1` on `sm_86`** | Enable dense-layer `sm_86` kernel path on Approx | Flat/neutral on long decode across workloads | Falsified & skipped |
| **P18 Zero-Copy Mapped Read** | Read `cudaHostAllocMapped` CPU MoE output directly in `moe_reduce_parts_kernel` | Uncached PCIe kernel reads stalled `sm_86` warps (`25.82 -> 20.74 tok/s`) vs bulk `cudaMemcpyAsync` DMA | Reverted (`2a9326a`), [receipt](../benchmarks/p18_zerocopy_mapped_approx_split.json) |
| **P19 63-Token Copy-Verify** | Raise `verify()` to `M=64` (`16->32->63` suffix copy) for tensor-core amortization | Exceeded `21` VRAM slots/layer (`40–60` unique experts/layer), thrashing SSD `1,202 -> 2,933 MB`; `VERBATIM_EDIT` `40.52 -> 29.49`, `AGENTIC_REAL` `28.74 -> 23.55` | Reverted (`ea36855`), [receipts](../benchmarks/p19_copy63_approx.json) |
| **P10 Host `mlock` + `HOST_CACHE_MIB=10240`** | Lock larger host RAM expert cache | Pushed `947 MiB` into `zram0` `VmSwap` on `SUSTAINED_2K` Exact (`6.32 tok/s`) | Reverted to `8192 MiB` |
