# Architecture & Hardware Roofline

*Mechanistic research note on serving `Qwen4-35B-A3B-Cyber-Q4_K_M` (`30.63 GiB`) at `131,072` context on an `RTX 3050 6 GB` laptop (`sm_86`, `i5-12450HX`, `19.2 GiB DDR5`).*

## 1. The Physical Deficit

A `30.63 GiB` checkpoint cannot stay resident in `5.69 GiB` usable VRAM + `19.2 GiB` physical RAM. Even before allocating `131K` KV cache, scratch buffers, DFlash2 (`412 MiB`), and OS pages, there is a hard **`5.74 GiB` capacity deficit**. Every decode step therefore runs across a four-tier memory hierarchy:

```mermaid
flowchart LR
  NVMe["NVMe O_DIRECT\n0.43 GB/s QD1 / 0.75 GB/s QD3"] -->|"Disk misses (~12–17%)"| RAM["HostExpertStore (Pinned DDR5)\n8 GiB (~4,854 slots)"]
  RAM -->|"PCIe 4.0 x8 H2D\n12.74 GB/s (0.139 ms/exp)"| VRAM["Elastic VramPool\n1.39 GiB (843 slots)"]
  RAM -->|"P13 Exact Split (80%)\nAVX-VNNI 32.1 GB/s"| CPU["i5-12450HX CPU MoE"]
  VRAM -->|"192 GB/s GDDR6"| GPU["RTX 3050 Compute\nGDN + QSA + Dense + Hit MoE"]
  CPU -->|"32 KB partial sum"| GPU
  GPU -->|"Verify + Commit"| Spec["DFlash2 (P9/P11) + Copy-Draft (P12)"]
```

Direct microbenchmarks on this machine establish the physical ceilings:

| Tier / Path | Measured Rate | Cost per `1.6875 MiB` Expert |
|---|---:|---:|
| GPU GDDR6 (`sm_86`) | `192 GB/s` (spec) | `0.009 ms` |
| CPU DDR5 (`AVX-VNNI` `Q4_K × Q8_K`) | `32.1 GB/s` | `0.055 ms` |
| PCIe Gen4 ×8 (`asyncEngineCount=2`) | `12.74 GB/s` H2D / `13.02 GB/s` D2H | `0.139 ms` |
| Micron NVMe `O_DIRECT` (3 serial `576 KiB` `pread`s) | `0.43 GB/s` | `4.107 ms` |
| Micron NVMe `O_DIRECT` (3 parallel `pread`s, `QD=3`) | `0.75 GB/s` | `2.352 ms` (`1.75x`) |

**Key takeaway:** One cold NVMe expert read (`4.11 ms` serial) costs as much as **~30 PCIe expert uploads**. On `Approx` (`34.7 misses/tok`, `58.6 MiB/tok`), raw PCIe transfer needs only `~4.8 ms/tok`, while `~4.4` disk reads/tok explain the remaining `~12–13 ms/tok` of the `17.56 ms/tok` measured `upload` wall.

## 2. Speculative Cycle Economics & The 200 TPS Ceiling

Speculative decoding shifts the unit of optimization from single tokens to verification cycles:

`TPS = E[committed tokens / cycle] / E[T_cycle]`

Live `TINTERO_QWEN4_PROFILE=1` instrumentation on `RUST_1K` (`KV_GPU=4`, `PROTECT_AHEAD=8`) decomposes where every millisecond goes:

| Track | VRAM Hit | PCIe Upload | Disk Read | Verify `upload` | Non-Upload Compute | Warm DFlash2 (`draft` / `verify` / `acc`) |
|---|---:|---:|---:|---:|---:|---|
| **Exact (`CAP=0`, GPU-only)** | `36.1%` | `251.1 MiB/tok` | `12.6 MiB/tok` | `45.44 ms/tok` (76.3%) | `14.15 ms/tok` | `6.52 ms` / `137.3 ms` / `0.853` |
| **Approx (`P5–P9`, GPU-only)** | `67.1%` | `62.3 MiB/tok` | `4.6 MiB/tok` | `16.00 ms/tok` (55.8%) | `12.65 ms/tok` | `6.86 ms` / `57.4 ms` / `0.910` |

**Why 200 TPS (`5.0 ms/tok`) is unreachable via kernel micro-optimizations alone:** Even if `upload` were reduced to **`0.0 ms/tok`**, `2.91 GiB` of dense weights on `192 GB/s` GDDR6 plus `12.65–14.15 ms/verified-tok` compute and `6.8 ms` draft overhead caps `acc = 0.9` at **`~47–51 tok/s`**. Crossing `100–200 tok/s` requires **both** `acc >= 5–6` tokens/cycle **and** `< 20 MiB/tok` upload.

## 3. Memory Hierarchy & Elastic VRAM (`P5–P8, P14`)

1. **Host Embeddings (`HOST_EMBD=1`):** Moving `token_embd.weight` to host RAM frees `~500 MiB` VRAM, expanding `VramPool` to **`843` slots (`1.39 GiB`)** and lifting short code-edit decode `24.56 -> 42.04 tok/s` (`+71.2%`).
2. **Hybrid GPU-Hot / Host-Cold KV (`P6`, `KV_GPU_LAYERS=4`):** Pure GPU elastic KV OOMs at `65,536` tokens; pure host-mapped KV (`KV_HOST=1`) scales to `131K` but slows attention. Placing the first `4/10` attention layers on GPU elastic VMM and `6/10` on host-mapped `Q4_0` RAM lifts `92.6K` occupied decode `17.48 -> 23.82 tok/s` (`+36.3%`) and passes exact `114,699`-token 3-needle recall (`21.38 tok/s`, `5,563 MiB` VRAM).
3. **Cyclic Belady Lookahead (`P7`, `PROTECT_AHEAD=8`):** Two-pass eviction in `pick_vram_victim` protects upcoming layers `(L+1..L+8) mod 40` from decode eviction, lifting `RUST_1K` cold warmup `29.48 -> 33.48 tok/s` (`+13.6%`).
4. **Opt-In Prefix Caching (`P8`, `PREFIX=1`):** Cuts `TOOL_CALLING` TTFT `43.9x` (`5.80s -> 0.132s`, `50.5x` less SSD) and `VERBATIM_EDIT` TTFT `1,400x` (`5.60s -> 0.004s`), trading `~128 MiB` VRAM; kept opt-in.
5. **Skip-Sync on RAM-Only Batches (`P14`):** Skips `cudaEventSynchronize(stage_ev)` when all missed experts in a batch already reside in `HostExpertStore` RAM (`upload` `17.90 -> 17.56 ms/tok`).

## 4. Exact vs. Approximate Compute Tracks (`P5, P13`)

### Exact Track (`q4km-lossless`, `COLD_CAP=0`) — P13 Parallel CPU+GPU Split

With `k=8` unpruned, `~155` experts miss VRAM per token. Running 100% on GPU saturates PCIe (`260.7 MiB/tok`, `10.40 tok/s`) while leaving the 12-thread AVX-VNNI CPU idle. Sending all misses to CPU starves PCIe (`11.27 tok/s`).

**P13 (`TINTERO_QWEN4_CPU_SPLIT_PCT=80`)** splits decode misses concurrently:
- **CPU AVX-VNNI (`moe_cpu_avx.cpp`, `schedule(guided, 16)` for Alder Lake P+E cores):** Evaluates up to `80%` of unique misses, strictly preferring **RAM-resident, single-token cold experts** (zero NVMe stall, worst PCIe amortization, zero VRAM eviction).
- **GPU PCIe (`copy_stream`):** Asynchronously DMA-uploads multi-token shared, hot, and disk-cold experts in parallel with GPU hit-expert compute and CPU AVX-VNNI.

Result on `8G RAM` (`0 MiB` swap): **`10.40 -> 17.77 tok/s` (`+70.9%` lossless)**, VRAM hit `24.9% -> 37.4%`, PCIe upload **`260.7 -> 51.0 MiB/tok` (`5.1x` less)**. On Approx (`1–2` misses/layer), OpenMP wakeup outweighs 1-expert DMA, so `q4km-dflash2` keeps `CPU_MOE=0`.

### Approximate Track (`q4km-dflash2`) — Layer-Wise Cold Budgets (`P5`)

Cache-dependent cold pruning alters the MoE sum `y = sum_i w_i E_i(h)` by dropping cold misses beyond a per-layer cap and L2-RMS renormalizing the surviving weights. Uniform `COLD_CAP=3` broke tool calling (`8/10`, `tool/weather_paris FAIL`). Protecting outer layers `[2..6)` and `[34..38)` at `COLD_CAP=4` while capping middle layers `[6..34)` at `COLD_MID_CAP=3` restores `9/10` quality (`tool/weather_paris PASS`, `6/6` needles, continuation PPL `1.518` vs `1.441` Exact) at `2.5–3.3x` speedup.

## 5. Speculative Economics (`P4, P9, P11, P12`)

- **Why longer drafts lose on 6 GB VRAM:** In `DRAFT_N` ablation, `DRAFT_N=3` beat stock `DRAFT_N=7` by **`+74.9%`** on Rust (`31.77` vs `18.16 tok/s`) because rejected speculative tokens still trigger MoE expert fetches that thrash the 843-slot VRAM cache (`55.4%` vs `72.4%` hit, `35.2` vs `17.7 GiB` PCIe).
- **`sm_86` DFlash2 Fusion (`P9`):** Fused `add_rmsnorm_rows_kernel` + shared-activation `Q8_1` quantization cuts `30` kernel launches/draft step.
- **Cost-Aware Draft Depth (`P11`, `COST_DRAFT=1`):** Online EWMA controller selects `D* = argmax_D (committed / cycle_ms)` instead of optimizing acceptance rate alone.
- **Zero-Cost Suffix-Copy Drafter (`P12`, `COPY_DRAFT=1`):** Matches `5–6`-token suffixes from recent context in `0.00 ms` with an 8-round cooldown on `<2` accepts (100% lossless via `verify+keep`), lifting `VERBATIM_EDIT` to a `43.67 tok/s` 5-trial median (`47.13 tok/s` peak).

## 6. Falsified Hypotheses

| Hypothesis | Result on Silicon | Disposition |
|---|---|---|
| Smaller RAM/VRAM caps reduce pressure (`Exp #3`) | `4G` `22.02` < `6G` `27.14` < `8G` `31.26`; `VRAM_RES=1024M` `23.97` | **Killed** ([`exp3_ram_vram_sweep.json`](../benchmarks/exp3_ram_vram_sweep.json)) |
| `HOST_CACHE_MIB=10240` safe default | `+45.9%` cold 1-workload, but `945 MiB` `VmSwap` on 5-trial suite (`SUSTAINED_2K` `11.96 -> 6.32`) | **Reverted to `8192 MiB`** |
| `BYPASS_VERIFY=1` avoids verify cache pollution | `31.6 tok/s` (`68.5%` hit) vs `32.1 tok/s` (`72.4%` hit) when `0` | **Disabled by default** |
| `DFlash2 Q4_0` frees VRAM for more speed | `35.59 tok/s` vs `Q8_0` `42.05 tok/s` (lower acceptance + scalar GEMV) | **Kept `Q8_0`** |
| Uniform `COLD_CAP=3` or `COLD_MASS=0.85` | Failed `tool/weather_paris` (`8/10`) / math (`6.08 tok/s`) | **Rejected** (`P5` outer-layer protection used) |
| `moe_cpu_avx` row-tiled Phase 3 (`P14`) | `1.40x` faster inside L3, but `38.89 -> 43.75 ms/tok` in 40-layer DRAM streaming | **Reverted to P13** ([`p14_avx_superkernel.json`](../benchmarks/p14_avx_superkernel.json)) |
| `COPY_DRAFT` `mlen >= 3` | False-fired on Rust syntax (`let mut `, `-> Result<`), dropping `RUST_1K` to `30.41` | **Tightened to `mlen in {5, 6}` + cooldown** |
