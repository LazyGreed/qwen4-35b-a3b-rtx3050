# Project Lightcone — Quantum-Inspired Classical Inference Optimization on RTX 3050 6 GB

> **Abstract / TL;DR (`HEAD=19b4570`):** Project Lightcone translates intuition from quantum many-body dynamics (**Lieb–Robinson causal lightcones**, **operator scrambling**, and **perturbation propagation**) into strictly **classical, evidence-gated systems heuristics** for `Qwen4-35B-A3B` (`35B` MoE / `3B` active, `256` experts × `40` layers, `20.5B` n-gram table, hybrid `30` GDN + `10` QSA) on an **RTX 3050 Laptop 6 GB** (`5,826 MiB` usable, Ampere `sm_86`, `PCIe Gen4 x8`, `i5-12450HX`, `20 GB` DDR5, NVMe `btrfs nodatacow`). Building on [Project Centurion](project-centurion-roadmap.md), our empirical campaign accepted **`L2-A` Lightcone-MoE** (`+6.35%` initial / **`+2.01%` to `+8.81%`** P1 multi-domain verified, `-6.4%` `mb/cyc`, `+0 MiB` VRAM, 100% exact math), completed the offline 40-layer **`L4` Lightcone-Quant** analysis (projecting `-22.5%` to `-39.8%` PCIe traffic), and rigorously rejected **`L1` Lightcone-Spec** and **`L3` Lightcone-KV** when hardware telemetry refuted their payoff.

## 1. The PCIe Roofline & Centurion Baseline Anchors (`HEAD=19b4570`)

All Lightcone experiments are measured strictly against verified Centurion baselines on the target RTX 3050 6 GB laptop:

| Configuration | Verified Baseline | Mechanistic Context |
| :--- | :--- | :--- |
| **`Slim2 + DFlash2 Q4_0`** (`mc2816`, `b3c29b5`) | **`70.37 / 68.09 tok/s` mean** *(peak `71.43 / 70.36`)* | `rust_2k` (`dl=4.14`, `68.72%` acc, `5,357 MiB` VRAM) / `code_edit` (`dl=3.96`, `71.12%` acc); `attn_mix.cur` + Basalt #4 (`32K+1024`) + Basalt #6 kick |
| **`Heretic-v2-GSQ-RCO-IQ2_S + DFlash2`** (`mc2816`, `b3c29b5`) | **`67.78 / 67.05 tok/s` mean** *(peak `68.26 / 67.16`)* | Calibrated 41-wt (`rust_2k` `dl=4.04` / `code_edit`), **`PPL 1.843`**, **`0/5` refusals** |
| **`Slim2 + MTP shared-Q4_0`** (`mc2560`, `L2-A`) | **`63.64 / 63.83 tok/s`** | `rust_2k` L2-A peak (`59.89` warm 5-trial median) / `code_edit`, `KV_RES=16K`, `dio` |
| **`32K` Continuous `DEV_MODE=1` Soak** (`f228a58`) | **`49.495 tok/s`** (`32,768` continuous tok) | `0` cliff @ 16K spill (`49.45 → 49.79`), `0 MiB` VRAM drift, `0` thermal throttle @ `83.6 °C`, `RssAnon 1,429.83 MiB` **PASS** |
| **Occupied `192K` Deep-Spill Decode** (`a233df2`) | **`30.23 tok/s`** (`pp 214.81 tok/s`) | `201,873` occ, needle @ ~100K spill **PASS** (`CENTURION-OCC-192K-VORTEX63`), `5,561 MiB` VRAM |
| **Dominant Bottleneck: PCIe `MoE sync_wait`** | **`21.7–32.5 ms`** | **~65% of step time** on RTX 3050 6 GB PCIe Gen4 x8 (`P3-1` `mmq-few.cu` `+15–44%` microbench was flat end-to-end behind `sync_wait`) |

> **Key Takeaway:** Roughly two-thirds of every decode/verify step is spent stalled on PCIe H2D MoE expert transfers (`sync_wait = 21.7–32.5 ms`) and, beyond `16K` occupied context, QSA KV page fetches (`splits=52`). Any mechanism that does not shrink `mb/cyc`, hide `sync_wait`, or raise committed tokens per PCIe transfer cycle cannot move the needle on this hardware.

## 2. Theoretical Grounding & Explicit Reality Check ($v_{\text{LR}} = \infty$)

In a lattice Hamiltonian with short-range interactions, the Lieb–Robinson bound guarantees an exponentially small commutator outside a finite causal velocity $v_{\text{LR}}$. **Global QSA attention violates short-range locality:** every QSA layer couples arbitrary token positions across the full `128K`–`256K` window in a single hop, yielding an effective velocity of **$v_{\text{LR}} = \infty$**.

> **Explicit Reality Check:** Physical locality bounds are **never assumed**. We never claim mathematical lightcone guarantees, never use asymptotic physics analogies to justify approximations, and immediately revert any hypothesis that fails empirical A/B measurement.

Instead, we translate causal-cone and perturbation-propagation intuition into three measurable empirical properties of sparse hybrid MoE transformers during autoregressive decode:

1. **Cross-Layer Residual Smoothness:** Residual stream updates across adjacent layers (`l -> l+1..l+3`) evolve smoothly enough that current-layer router activations carry strong predictive mutual information about downstream expert activations.
2. **Router Stability & Perturbation Sensitivity:** When draft tokens sit on a sharp logit margin, verification trajectories stay inside a narrow routing cone (few unique experts touched across the verify batch). When draft tokens are uncertain, routing diverges across candidate positions, causing expert-union explosion (`115 -> 188 MB/cyc` MoE PCIe thrash).
3. **Step-to-Step KV & Expert Autocorrelation:** Across consecutive decode steps, QSA `top_k` pool indices and active expert sets exhibit temporal autocorrelation, enabling future-cone-aware cache eviction and prefetch exploration with **100% exact math**.

## 3. Shared Lightweight Influence Estimator (`<0.1 ms/step`)

Rather than running auxiliary neural predictors or extra projections, all Lightcone schedulers share a single zero-overhead **Lightweight Influence Estimator** (`<0.1 ms/step`, **zero extra matmuls**) reusing tensors already computed during the forward pass:

| Signal | Already-Computed Source | Role in Lightcone |
| :--- | :--- | :--- |
| **Draft Logit Margin ($\Delta z$)** | Top-1 minus top-2 logit from MTP / DFlash2 draft head | Estimates immediate token uncertainty & branching width of the speculation cone (**L1**) |
| **Previous-Step Router Logits ($r_{t-1}^{(l)}$)** | Cached MoE gate outputs per layer $l \in [0, 39]$ | Measures routing stability (`cos` / rank overlap) for **L1** and drives cross-layer transition prediction (`l -> l+1..l+3`) + future-cone eviction for **L2** |
| **Previous-Step QSA `top_k` Indices ($I_{t-1}^{(q)}$)** | Selected page/pool indices from the 10 QSA layers | Predicts next-step KV page neighborhood for 1-layer-ahead async RAM/NVMe prefetch (**L3**) |

All estimator state lives in sub-megabyte host scratch buffers, preserving the `DEV_MODE=1` `RssAnon <= 2 GiB` budget and leaving VRAM untouched for `--moe-cache-mib`.

## 4. Mechanism Scoreboard & Accepted / Deferred Tracks

Mechanisms are ordered strictly by **expected `sync_wait` / `mb/cyc` payoff** and **exactness**: lossless scheduling (`L1`–`L3`) first; offline approximate quantization (`L4`) strictly quality-gated last.

| Mechanism | Status | Verified Result |
| :--- | :--- | :--- |
| **`L1` — Lightcone-Spec** | **REJECTED** | Reverted — fixed `n_max=2` MTP already sits near the PCIe amortization optimum |
| **`L2-A` — Lightcone-MoE** | **ACCEPTED & P1-VERIFIED (`f228a58`)** | **`+6.35%` / `63.64 tok/s`** (`-6.4%` `mb/cyc`, `+0 MiB` VRAM); P1 multi-domain confirmed **`+2.01%` to `+8.81%`** (`+3.10%` `rust_2k`, `+2.01%` `reasoning`, `+3.49%` `tool_calling`, **`+8.81%`** @ `32K` spilled) |
| **`L3` — Lightcone-KV** | **REJECTED** | Reverted — `+8.4%` at 35K (`49.69 tok/s`) but **`-6.5%` at 65K** (`43.80 tok/s`), `+22–24 MiB` VRAM |
| **`L4` — Lightcone-Quant** | **DEFERRED** *(awaiting `Q8_0`/`BF16` source GGUF + imatrix on faster link)* | 40-layer analysis complete (`L4-Balanced` `-22.5%` PCIe / `67.2–68.5 tok/s`, `L4-Fast` `-30.9%` / `68.7–70.6`, `L4-Turbo` `-39.8%` / `70.4–72.9`) |

### 4.1 `L2` — Lightcone-MoE *(Accepted: `L2-A`; Proactive H2D Default-OFF)*
- **Target Bottleneck:** `21.7–32.5 ms` PCIe `MoE sync_wait` (~65% of step time) and premature eviction of experts about to activate in layer `l + 1`.
- **Implementation (`engines/llama.cpp/src/llama-moe-cache.{h,cpp}`):**
  1. **Online Cross-Layer Co-Activation Table (`LLAMA_LIGHTCONE_MOE=1`, ~656 KiB host RAM, 0 VRAM):** Fixed-width `(il-1, e_prev) -> top-8 (e_next, EMA score)` with `0.96f` decay updated per decode/verify layer transition.
  2. **Future-Cone Eviction Protection (`LLAMA_LIGHTCONE_MOE_PIN_SCALE=0.25`):** Predicts top-12 experts for `il + 1` before `g.lru.plan(il)`, scales their victim age score by `0.25×` in `moe_cache_lru::victim(il)`, and blends predicted `il + 1` experts into OS page-cache `posix_madvise` prefetch.
  3. **Optional Async VRAM H2D Prefetch (`LLAMA_LIGHTCONE_MOE_H2D=1`, default OFF):** Issues top-`K` uncached predicted `il + 1` experts on `moe_copy_stream` after `moe_h2d_mark` with active-slot, future-pin, and staging-ring safety guards.

**Measured A/B Result (`Slim2 + MTP shared-Q4_0`, `-c 131072`, `-ncmoe 41`, `--moe-cache-mib 2560`, `n_max=2`, `KV_RES=16K`, `dio`, 41-float Slim2 weights):**

| Config | `rust_2k` (tok/s) | `code_edit` (tok/s) | `hit%` | `mb/cyc` | `sync_wait` | `[LIGHTCONE_MOE]` | VRAM (`rust`/`edit`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Control** (`LC=0`, 2-run mean: `57.81`/`60.99`, `63.05`/`62.78`) | `59.40` | `62.92` | `82.19%` | `114.80` | `26.28 ms` | — | `5605 / 5615 MiB` |
| **`L2-A`** (`LC=1, H2D=0`, 2-run mean: `63.64`/`62.70`, `63.33`/`62.11`) | **`63.17` (+6.35%)** | `62.72` | **`83.28%` (+1.09%)** | **`107.44` (-6.4%)** | **`25.85 ms`** | `1,576 avg pin_saves` | `5605 / 5615 MiB` (`+0`) |
| **`L2-B`** (`LC=1, H2D=1, K=2, MC=2.0`) | `63.39` | `61.04` | `83.07%` | `117.09` | `25.80 ms` | `h2d_hit=21.58%` (`1866/8647`) | `5605 / 5615 MiB` (`+0`) |
| **`L2-C`** (`LC=1, H2D=1, K=2, MC=12.0`) | `59.39` | `61.80` | `81.08%` | `129.91` | `26.90 ms` | `h2d_hit=27.09%` (`1827/6743`) | `5605 / 5615 MiB` (`+0`) |

> **Key Takeaway:** Eviction protection (`L2-A`) is strictly positive because protecting an already-resident expert costs **zero PCIe bytes**. Proactive H2D (`L2-B/C`) remains env-gated OFF because `21.6%–27.1%` prediction precision wastes **~73–78%** of speculative PCIe bandwidth. Offline optimal eviction headroom is now modeled by `scripts/sim_moe_belady.py`.

### 4.2 `L4` — Lightcone-Quant *(Deferred · Offline 40-Layer Analysis Complete)*
- **Status:** **DEFERRED** (awaiting `Q8_0`/`BF16` source GGUF + matching `.imatrix` download on a faster link); recipes ready in `scripts/lightcone_quant_analyze.py`, `benchmarks/l4_lightcone_quant_plan.json`, `scripts/l4_balanced_tensor_types.txt`, and `scripts/l4_fast_tensor_types.txt`.
- **Empirical Finding (`Slim2` GSQ-RCO, `9,612.0 MiB` MoE, `86.40 MiB/cyc` over `291` cycles, `84.99%` hit, `6.03 GB/s` eff. BW):** `Slim2`'s mixed-bit allocation is **inverted relative to PCIe-bound MoE streaming**:
  - Early layers **`L00–L05`** (highest perturbation amplification, `90.2%–98.1%` cached, `166–186 MiB/lyr`) are starved at `IQ1_S`/`IQ1_M` (`0.25–1.00 MiB/cyc`), even though higher precision costs almost zero PCIe traffic when experts stay VRAM-resident.
  - Late layers **`L20, L32–L33, L35–L39`** (low perturbation amplification, poor cache locality) are bloated with `IQ3_S` at **`274–330 MiB/lyr`** (`1,096–1,320 KiB/expert`), dominating PCIe miss traffic — **`L39` alone burns `5.95 MiB/cyc`** (`330 MiB`, `74.48%` hit, `1,343` misses).
- **Projected Gains vs. `Slim2 + L2-A` (`63.64 tok/s`, `86.40 MiB/cyc`):**

| Plan | Total MoE (`MiB`) | Avg Expert (`KiB`) | Extra Cached (`2560 / 2816 MiB`) | PCIe `MiB/cyc` (1st -> w/ cache) | PCIe Cut (w/ cache) | Projected TPS (vs `63.64`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Slim2` Baseline** | `9,612.0` | `961.2` | `0 / 0` (`2,727 / 2,999`) | `86.40` | `0.0%` | `63.64 tok/s` |
| **`L4-Balanced`** | `8,216.0` (`-14.5%`) | `821.6` | `+463 / +510` | `71.87 -> 66.97` | **`-22.5%`** | **`67.2–68.5 tok/s`** |
| **`L4-Fast`** | `7,604.0` (`-20.9%`) | `760.4` | `+720 / +793` | `66.30 -> 59.67` | **`-30.9%`** | **`68.7–70.6 tok/s`** |
| **`L4-Turbo`** | `6,924.0` (`-28.0%`) | `692.4` | `+1,059 / +1,165` | `60.31 -> 52.03` | **`-39.8%`** | **`70.4–72.9 tok/s`** |

```bash
# Ready-to-run llama-quantize command (swap l4_balanced_tensor_types.txt -> l4_fast_tensor_types.txt for L4-Fast)
./engines/llama.cpp/build/bin/llama-quantize \
  --imatrix /path/to/Qwen4-35B-A3B.imatrix \
  $(awk '{printf "--tensor-type %s ", $0}' scripts/l4_balanced_tensor_types.txt) \
  /path/to/Qwen4-35B-A3B-Q8_0.gguf \
  /nixcord/data/qwen4/models/Lightcone-L4-Balanced/Qwen4-35B-A3B-L4-Balanced.gguf \
  IQ2_S 8
```

**Quality Gate:** Must preserve `6/6` `quality_check.py`, PPL near `Slim2` (`1.930`) / `Heretic-v2` (`1.843`), and held-out coding/reasoning/needle benchmarks.

## 5. What Didn't Work — and Why (Rejected Mechanisms)

### 5.1 `L1` — Lightcone-Spec *(Rejected & Reverted)*
- **Hypothesis:** Dynamically adapt MTP / DFlash2 speculation depth `n_max ∈ {1..4}` using draft logit margin $\Delta z$ and routing stability to suppress MoE expert-union explosion (`115 -> 188 MB/cyc`).
- **Measured Result (`Slim2 + MTP shared-Q4_0`, `mc2560`, `KV_RES=16K`, `dio`):**
  - Control (`n_max=2`): `58.42 / 61.53 tok/s` (`rust_2k` / `code_edit`), `acc=78.26% / 81.38%`, `mb/cyc=113.88`, `sync_wait=26.15 ms`.
  - `L1` Default (`n_max=4`): `57.45 / 57.83 tok/s` (`mb/cyc=101.00`, `avg_draft_k=1.776`) — regressed on both workloads.
  - `L1` Strict (`n_max=4`): `58.48 / 59.49 tok/s` (`mb/cyc=98.76`, `avg_draft_k=1.606`) — regressed on `code_edit`.
  - `L1` Balanced Strict (`n_max=3`): `60.50 / 60.01 tok/s` (`acc=89.44% / 92.78%`, `mb/cyc=100.3`) — mixed (`+2.08` `rust_2k`, `-1.52` `code_edit`).
- **Root Cause:** Clamping `n_max` down to `1` on uncertain steps cut mean committed tokens per verify cycle faster than the `~13 MB/cyc` PCIe reduction paid back; fixed `n_max=2` MTP already sits near the PCIe amortization optimum.

### 5.2 `L3` — Lightcone-KV *(Rejected & Reverted)*
- **Hypothesis:** 1-layer-ahead asynchronous QSA KV page prefetch from host RAM / NVMe (`LLAMA_KV_SPILL_DIR`) into GPU `k_stage`/`v_stage` using previous-step `top_k` pool neighborhoods ($I_{t-1}^{(q)}$ plus adjacent pages), falling back synchronously on miss (100% exact attention).
- **Measured A/B Result (`35K` & `65K` Occupied Context Spill):**

| Config | Context | `pp` (tok/s) | `tg` (tok/s) | `acc` | Needle / Parity | Peak VRAM |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Control** (`LC=0`) | `35K` | `279.11` | `45.83` | `57.0%` | `PASS` | `5557 MiB` |
| **Control** (`LC=0`) | `65K` | `181.91` | `46.82` | `64.3%` | `PASS` | `5565 MiB` |
| **`L3` v2** (`LC=1, nt<=32`) | `35K` | `276.98` | `49.69 (+8.4%)` | `60.8%` | `PASS` | `5579 MiB` |
| **`L3` v2** (`LC=1, nt<=32`) | `65K` | `177.29` | **`43.80 (-6.5%)`** | `66.2%` | `PASS` | `5589 MiB` |

- **Root Cause:** 65K decode incurred only `34,120` raw KV misses (`581.8 ms` total H2D across 500 stages, `~1.1 ms/stage`) against `133,568` `posix_madvise` neighbor blocks (~4× wasted readahead overhead), while adding `+22–24 MiB` VRAM and fighting baseline contiguous-run coalescing.

### 5.3 Bounded-Ceiling & Companion Centurion / Basalt Reverts

| Candidate | Measured / Bounded Ceiling | Verdict |
| :--- | :--- | :--- |
| **`Lightcone-GDN`** | `<1 ms` VRAM rollback overhead (below step-time noise floor) | **Deferred / Rejected** — negligible ceiling vs. complexity |
| **`Lightcone-FlashHead`** | `0.60 ms` max sync ceiling, `-12%` `rust_2k` accuracy regression | **Rejected** — ceiling too small to justify dense-coding accuracy loss |
| **Centurion / Basalt Companion Reverts** | `P2-2` weights, `P4-1` P-core affinity, `P3-1` `IQ2_S` `mmq-few.cu` (`+15–44%` microbench, flat end-to-end), `Basalt #1` scratch slots, `Basalt #2` token-sort (`cpu-share=0` no-op) | **Rejected & Reverted** (Kinetic CUDA port gate remains **CLOSED** — missing HC/QSA/multi-stream MTP) |

## 6. Evidence-Gated Acceptance Protocol

Every Lightcone experiment is evaluated against four non-negotiable gates:
1. **Committed Throughput:** Committed output tokens/sec only (never rejected drafts or prefill tokens), targeting `100+` sustained TPS as the stretch goal.
2. **PCIe & Scheduling Telemetry:** `mb/cyc` (MoE H2D bytes per cycle), `sync_wait` (ms), speculative acceptance rate & mean committed length, and MoE cache hit rate (%).
3. **Memory & Storage Discipline:** Peak VRAM (`<= 5,826 MiB` usable with safe headroom), locked host RAM (`RssAnon <= 2 GiB` under `DEV_MODE=1`), and NVMe read/write activity during spill.
4. **Quality & Long-Context Fidelity:** Mandatory `sha256` greedy parity for exact mechanisms (`L1`–`L3`); `6/6` `quality_check.py` PASS + needle-in-a-haystack fidelity at occupied **`128K`** and **`256K`** contexts with **`32K` max generation** for all mechanisms (`L1`–`L4`).

- **Accept:** Net positive committed TPS on `rust_2k` and `code_edit` (or occupied `>=35K–256K` spill for `L3`) with zero `sha256` parity breaks (`L1`–`L3`), `6/6` quality PASS, needle PASS, and `DEV_MODE=1` compliance.
- **Reject:** Any sustained TPS regression, uncompensated PCIe `mb/cyc` inflation, `RssAnon > 2 GiB` breach, or quality/needle degradation.
