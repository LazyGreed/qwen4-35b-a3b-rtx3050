# Project Lightcone — Quantum-Inspired Classical Inference Optimization on RTX 3050 6 GB

> **Status:** Experimental Research Track (building on [Project Centurion Phase 3A/3B](project-centurion-roadmap.md)).
> **Target Hardware (Exclusive):** NVIDIA GeForce RTX 3050 Laptop 6 GB (`5,826 MiB` usable, Ampere `sm_86`, PCIe Gen4 x8) • Intel Core i5-12450HX (4 P-cores + 4 E-cores, 12 threads) • 20 GB DDR5 RAM • NVMe SSD (`btrfs nodatacow`) • CachyOS Linux, CUDA 13.x.
> **Target Model:** `Qwen4-35B-A3B` (35B MoE / 3B active, 256 experts × 40 layers, 20.5B n-gram table, hybrid 30 GDN + 10 QSA).
> **Stretch Goal:** `100+` sustained committed tok/s while preserving `128K` / `256K` context capacity, `32K` max generation, `DEV_MODE=1` (`RssAnon <= 2 GiB`), and `6/6` quality + needle fidelity.

---

## 0. Verified Centurion Phase 3 Baseline Anchors

All Lightcone experiments are measured strictly against the verified Centurion Phase 3A/3B baselines below:

| Configuration | Verified Baseline | Notes |
| :--- | :--- | :--- |
| **`Slim2 + MTP shared-Q4_0`** (`mc2560`, `n_max=2`) | **`62.65 / 63.83 tok/s`** | `rust_2k` / `code_edit`, `KV_RES=16K`, `dio` |
| **`Slim2 + DFlash2`** (`256K` NVMe spill) | **`53.54 / 71.69 tok/s`** | `rust_2k` / `code_edit`, `mc2816`, `splits=42` |
| **`Heretic-v2-GSQ-RCO-IQ2_S + DFlash2`** | **`56.37 / 70.54 tok/s`** | Calibrated 41-float weights, **`PPL 1.843`**, **`0/5` refusals** |
| **Occupied `35K/65K/96K` spilled decode** | **`39.52 / 38.52 / 36.42 tok/s`** | `256K` tiered 16K QSA KV + NVMe spill (`KEY_96K` PASS) |
| **Dominant Bottleneck: PCIe `MoE sync_wait`** | **`21.7–32.5 ms`** | **~65% of step time** on RTX 3050 6 GB PCIe Gen4 x8 |

**Core Observation:** GPU compute is no longer the primary wall. Roughly two-thirds of every decode/verify step is spent stalled on PCIe H2D MoE expert transfers (`sync_wait = 21.7–32.5 ms`) and, beyond `16K` occupied context, synchronous QSA KV page fetches (`splits=52`). Any mechanism that does not shrink `mb/cyc`, hide `sync_wait`, or raise committed tokens per PCIe transfer cycle cannot move the needle on this hardware.

---

## 1. Theoretical Grounding & Reality Check

Project Lightcone draws conceptual inspiration from quantum many-body dynamics — specifically **Lieb–Robinson causal lightcones**, **operator scrambling**, and **perturbation propagation** — but applies them strictly as **classical systems-engineering heuristics**, not physical theorems.

### Explicit Reality Check ($v_{\text{LR}} = \infty$)
- In a lattice Hamiltonian with short-range interactions, the Lieb–Robinson bound guarantees an exponentially small influence outside a finite causal velocity $v_{\text{LR}}$.
- **Global QSA attention violates short-range locality:** every QSA layer couples arbitrary token positions across the full `128K`–`256K` window in a single hop, giving an effective Lieb–Robinson velocity of **$v_{\text{LR}} = \infty$**.
- **Therefore, physical locality bounds are NOT assumed.** We never claim mathematical lightcone guarantees, never rely on asymptotic physics analogies to justify approximations, and immediately discard any hypothesis that fails empirical measurement.

### Empirical Translation for `Qwen4-35B-A3B`
Instead of assuming $v_{\text{LR}} < \infty$, we translate causal-cone and perturbation-propagation intuition into three measurable empirical properties of sparse hybrid MoE transformers during autoregressive decode:

1. **Cross-Layer Residual Smoothness:** Residual stream updates across adjacent layers (`l -> l+1..l+3`) evolve smoothly enough that current-layer router logits carry strong predictive mutual information about downstream expert activations.
2. **Router Stability & Perturbation Sensitivity:** When draft tokens sit on a sharp logit margin, verification trajectories stay inside a narrow routing cone (few unique experts touched across the verify batch). When draft tokens are uncertain, routing diverges across candidate positions, causing expert union explosion (`115 -> 188 MB/cyc` MoE PCIe thrash).
3. **Step-to-Step KV & Expert Autocorrelation:** Across consecutive decode steps, QSA `top_k` pool indices and active expert sets exhibit high temporal autocorrelation, enabling 1-layer-ahead asynchronous prefetch and future-cone-aware cache eviction with **100% exact math**.

---

## 2. Shared Lightweight Influence Estimator (`<0.1 ms/step`)

Rather than running auxiliary neural predictors or extra projections, all Lightcone schedulers share a single zero-overhead **Lightweight Influence Estimator** (`<0.1 ms/step`, **zero extra matmuls**) that reuses tensors already computed during the forward pass:

| Signal | Source (Already Computed) | Role in Lightcone |
| :--- | :--- | :--- |
| **Draft Logit Margin ($\Delta z$)** | Top-1 minus top-2 logit from MTP / DFlash2 draft head | Estimates immediate token uncertainty & branching width of the speculation cone (**L1**) |
| **Previous-Step Router Logits ($r_{t-1}^{(l)}$)** | Cached MoE gate outputs per layer $l \in [0, 39]$ | Measures routing stability (`cos` / rank overlap) for **L1** and drives cross-layer transition prediction (`l -> l+1..l+3`) + future-cone eviction for **L2** |
| **Previous-Step QSA `top_k` Indices ($I_{t-1}^{(q)}$)** | Selected page/pool indices from the 10 QSA layers | Predicts next-step KV page neighborhood for 1-layer-ahead async RAM/NVMe prefetch (**L3**) |

All estimator state lives in tiny pinned CPU / scratch buffers (sub-megabyte footprint), preserving the `DEV_MODE=1` `RssAnon <= 2 GiB` budget and leaving VRAM untouched for `--moe-cache-mib`.

---

## 3. Prioritized Mechanism Roadmap (Exact Scheduling First, Approximate Last)

Mechanisms are ordered strictly by **expected `sync_wait` / `mb/cyc` payoff** and **exactness**: lossless scheduling and prefetch mechanisms (`L1`–`L3`) come first; offline approximate quantization (`L4`) is strictly gated on held-out quality; low-ceiling ideas are explicitly deferred/rejected.

### L1 — Lightcone-Spec *(Immediate · 100% Exact)*
- **Target Bottleneck:** Speculative MoE PCIe thrash (`115 -> 188 MB/cyc`) during low-confidence verify batches vs. under-speculation on deterministic spans.
- **Mechanism:** Dynamically adapt MTP / DFlash2 speculation depth `n_max ∈ {1..4}` per step using the shared influence estimator's **draft top-1/top-2 logit margin** combined with **recent routing stability**.
  - On uncertain / high-entropy spans (narrow margin or unstable routing), clamp `n_max` down (`1–2`) to prevent rejected draft positions from pulling cold experts across PCIe (`115 -> 188 MB/cyc`).
  - On high-confidence, stable spans (wide margin, steady router cone), expand `n_max` to `3–4+` to amortize a single PCIe MoE pass across more committed tokens.
- **Exactness:** 100% exact target-model distribution (`sha256` greedy parity required).

### L2 — Lightcone-MoE *(Immediate · 100% Exact)*
- **Target Bottleneck:** `21.7–32.5 ms` PCIe `MoE sync_wait` (~65% of step time).
- **Mechanism:**
  1. **Cross-Layer Expert Transition Predictor (`l -> l+1..l+3`):** Use lightweight empirical transition statistics conditioned on layer-$l$ router logits to issue speculative async H2D prefetches for layers `l+1..l+3` while layer `l` executes on `sm_86`.
  2. **Future-Cone-Aware Cache Eviction:** Augment ClassLRU / S3-FIFO eviction scoring with predicted downstream reuse distance across the remaining layers and next-step cone, avoiding premature eviction of experts about to be re-activated.
- **Exactness:** 100% exact math — mispredicted prefetches only waste spare PCIe slack (throttled if miss budget exceeds baseline); active experts are always verified identically.

### L3 — Lightcone-KV *(Secondary, `>16K` Spill · 100% Exact)*
- **Target Bottleneck:** Synchronous QSA KV spill stalls (`splits=52`) at occupied `35K / 65K / 96K / 128K / 256K` contexts (`39.52 / 38.52 / 36.42 tok/s`).
- **Mechanism:** 1-layer-ahead asynchronous QSA page prefetch from host RAM / NVMe (`LLAMA_KV_SPILL_DIR`) into GPU `k_stage`/`v_stage` using **previous-step `top_k` pool neighborhoods** ($I_{t-1}^{(q)}$ plus adjacent neighbor pages).
- **Exactness:** 100% exact attention — if a newly selected `top_k` page missed prefetch, fall back seamlessly to the synchronous spill load.

### L4 — Lightcone-Quant *(Offline · Approximate, Quality-Gated)*
- **Target Bottleneck:** Raw per-expert PCIe payload (`mb/cyc`) on cache misses.
- **Mechanism:** Offline **perturbation-amplification mixed-bit allocation** — measure how quantization perturbations at each MoE layer/expert propagate through the remaining network to final logits (empirical Jacobian / KL amplification profile). Allocate `IQ2_XS` to low-amplification late MoE experts while keeping high-amplification early/sensitive experts at `IQ2_S` or higher.
- **Target Payoff:** Shrink `mb/cyc` by **15–20%** on PCIe misses, directly reducing `sync_wait`.
- **Gate:** Must preserve `6/6` `quality_check.py`, PPL near `Slim2` (`1.930`) / `Heretic-v2` (`1.843`), and held-out coding/reasoning/needle benchmarks.

### Deferred / Rejected on RTX 3050 6 GB

| Candidate | Measured / Bounded Ceiling | Verdict |
| :--- | :--- | :--- |
| **`Lightcone-GDN`** | `<1 ms` VRAM rollback overhead (below step-time noise floor) | **Deferred / Rejected** — negligible return vs. engineering complexity |
| **`Lightcone-FlashHead`** | `0.60 ms` max sync ceiling, `-12%` `rust_2k` accuracy regression | **Rejected** — ceiling too small to justify accuracy loss on dense coding |

---

## 4. Benchmark & Acceptance Protocol

Project Lightcone is strictly **experimental and evidence-gated**: any mechanism that regresses committed TPS, degrades quality/needle fidelity, violates memory constraints, or relies on unsupported theory is reverted immediately.

### Required Metrics (Every Experiment)
1. **Committed Throughput:** Committed output tokens/sec only (never counting rejected drafts or prefill tokens), targeting `100+` sustained TPS as the stretch goal.
2. **PCIe & Scheduling Telemetry:** `mb/cyc` (MoE H2D bytes per cycle), `sync_wait` (ms), speculative acceptance rate & mean committed length, and MoE cache hit rate (%).
3. **Memory & Storage Discipline:** Peak VRAM (`<= 5,826 MiB` usable with safe headroom), locked host RAM (`RssAnon <= 2 GiB` under `DEV_MODE=1`), and NVMe read/write activity during spill.
4. **Quality & Long-Context Fidelity:**
   - Exact mechanisms (`L1`, `L2`, `L3`): mandatory `sha256` greedy parity against Phase 3 baseline.
   - All mechanisms (`L1`–`L4`): `6/6` `quality_check.py` PASS + needle-in-a-haystack fidelity at occupied **`128K`** and **`256K`** contexts with **`32K` max generation**, verified under `DEV_MODE=1` safe limits.

### Acceptance / Rejection Rules
- **Accept:** Net positive committed TPS on `rust_2k` and `code_edit` (or occupied `>=35K–256K` spill for `L3`) with zero `sha256` parity breaks (for `L1`–`L3`), `6/6` quality PASS, needle PASS, and `DEV_MODE=1` compliance.
- **Reject:** Any sustained TPS regression, uncompensated PCIe `mb/cyc` inflation, `RssAnon > 2 GiB` breach, or quality/needle degradation.
