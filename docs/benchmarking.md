# Benchmarking Methodology, Integrity Protocol & Empirical Ledger

> **Abstract / TL;DR (`HEAD=19b4570`):** On a `6 GB` laptop GPU streaming a `55B`-parameter hybrid MoE + Engram model across `PCIe Gen4 x8`, single-point TPS claims are meaningless unless **memory residency**, **configured vs. genuinely occupied context**, **thermal/power throttling**, and **SHA-256 checkpoint provenance** are locked down. This document defines our falsification harness (`scripts/bench_api.py`, `scripts/quality_check.py`, `scripts/bench_p0_occupied.py`) and archives the verified empirical ledger through commit `19b4570` (`70.37` mean / `71.43` peak `rust_2k`, `49.495 tok/s` zero-cliff 32K soak, and `192K` `201,873`-tok deep-spill needle PASS).

`scripts/bench_api.py` measures an OpenAI-compatible `llama-server` endpoint; `scripts/quality_check.py` scores it against a fixed prompt set. Both write versioned JSON documents with full provenance. Neither script starts a server: point them at one that is already running (`scripts/serve.sh` or `scripts/launch.sh`).

## 1. Experimental Discipline: Residency, Provenance & Distributions

### 1.1 Conditions Are Never Averaged Together
A benchmark number without a residency condition is not comparable to anything. `bench_api.py` records one of three labels per run:

| Condition | Meaning | How It Is Prepared |
| :--- | :--- | :--- |
| **`cold_weights`** | First touch: checkpoint pages are not in the OS page cache. | `posix_fadvise(POSIX_FADV_DONTNEED)` on every checkpoint file before each run; `--drop-caches` additionally writes `/proc/sys/vm/drop_caches=3` when run as root. |
| **`warm_weights`** | The model is resident. | A one-token warmup request before measuring. |
| **`warm_kv`** | The exact prompt's KV is prefilled and reused. | The exact prompt is sent once with `max_tokens=1`, then measured runs reuse the prefix. |

Each condition gets its own `conditions[]` entry, its own runs, and its own distribution summary—there is deliberately **no cross-condition average**. `verified` and `verification` state whether the intended residency actually occurred; KV prefix reuse (`timings.cache_n`) is reported per run even in the weights conditions so cache contamination is visible rather than hidden.

> **Key Takeaway:** Configured context capacity (`-c 262144`) is never conflated with genuinely occupied context (`tokens_cached + prompt_n`), and rejected speculative drafts or prefill tokens are never counted toward decode TPS.

### 1.2 Reproducible Inputs & Provenance
Every result document records:
- **Checkpoint:** absolute path, byte size, and SHA-256 when available (reused from `benchmarks/machine-manifest.json` generated with `scripts/manifest.py --hash`, or passed via `--hash-model` / `--model-sha256 PATH=HEX`; unavailable hashes are recorded as unavailable, never guessed).
- **Prompt:** exact text, SHA-256, and token count from `/tokenize` (or a labelled approximation when that endpoint is absent), with deterministic filler repetition for context padding.
- **Generation:** temperature `0`, seed, `n_predict`, `n_ctx`, batch/ubatch sizes, `n_threads`, offload flags (`n_gpu_layers`, `n_cpu_moe`), thinking flag, and exact request payload.
- **Provenance:** repo `HEAD`, branch, dirty flag and dirty paths; engine path/version from `scripts/manifest.py:engine()` (not re-probed); machine facts from `benchmarks/machine-manifest.json`; server PID, full command line, parsed launch flags, unrecognised tokens; and the exact benchmark command line.

### 1.3 Distributions, Resource Evidence & Result Schema
Each condition's `summary.metrics` reports full distributions (`n, mean, median, p90, p99, min, max, stdev`), using linear interpolation for `p90`/`p99` and sample standard deviation (`n-1`, `0.0` for `n=1`, `null` for `n=0`). Prefill and decode tokens/s are separate fields; when a prompt is served from KV cache, prefill tokens/s is `null`.

Around and during every run, the harness captures:
- peak RSS (sampled `VmRSS` max and lifetime `VmHWM`), server swap, swap in/out pages/bytes, and major faults;
- VRAM used (`min`/`max`), GPU temperature, power, utilisation, and GPU throttle reason masks (`nvidia-smi --query-gpu=clocks_throttle_reasons.active`, with `thermal_or_power_observed` true only for thermal/power-cap bits);
- NVMe read/write bytes from `/sys/block/<dev>/stat` sector deltas plus `/proc/<pid>/io` storage read/write bytes;
- CPU package and thermal-zone temperatures before/after.

`schema` is `qwen4.bench.result`, `schema_version` is `2`:

```text
schema, schema_version, generated_at_utc, generator
provenance { repo, engine, machine, server, command_line }
inputs     { checkpoint, prompt, generation, server_props }
conditions [ { name, verified, verification, preparation, runs, summary } ]
environment { started_at_utc, finished_at_utc, gpu_before, gpu_after,
              thermal_zones_before, thermal_zones_after }
label
```

Print the annotated skeleton without touching an endpoint: `python3 scripts/bench_api.py --print-schema`.

## 2. Quality & Fidelity Verification Suite

`scripts/quality_check.py` reads `benchmarks/quality/prompts.json` and scores each case deterministically:

| Kind | Deterministic Scoring Rule |
| :--- | :--- |
| **`coding`** | Generated Python is executed against fixed unit tests. |
| **`math`** | Regex-extracted numeric answer compared within tolerance. |
| **`tool`** | Function name, JSON arguments, required values, and argument schema validation. |
| **`structured`** | JSON extracted and validated against a JSON schema subset. |
| **`needle`** | Exact retrieval of a unique code at multiple context lengths and spill depths. |
| **`perplexity`** | `exp(-mean logprob)` over greedy continuation tokens from `/v1/completions` (reported separately; continuation perplexity, not corpus perplexity). |

Per case it reports seconds, completion tokens, tokens/s, and `accuracy_per_second = score / seconds`.

## 3. Reproducible Benchmark Commands

Both `bench_api.py` and `quality_check.py` are stdlib-only:

```sh
# Warm weights, three runs, full schema v2 result document
python3 scripts/bench_api.py --runs 3 --condition warm_weights \
    --json-out benchmarks/bench_api_warm_weights.json

# Cold weights (OS page cache evicted before each run)
python3 scripts/bench_api.py --condition cold_weights --runs 3 \
    --model-file ~/qwen4/models/UD-IQ3_XXS/Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf

# Warm KV (same prompt prefilled, then reused)
python3 scripts/bench_api.py --condition warm_kv --runs 3 --context 16384

# Quality suite & case listing
python3 scripts/quality_check.py --json-out benchmarks/quality_result.json
python3 scripts/quality_check.py --list-cases
```

128K (`131072`) & 256K (`262144`) sweep runners (targeting RTX 3050 Laptop 6 GB `sm_86`, `i5-12450HX`, `20 GB DDR5`, `q4_0`/`int4` KV, official defaults in `benchmarks/official-baselines.json`):

```bash
# 1. 128K max-TPS sweep (IQ2_S / IQ3_XXS)
python3 -u scripts/bench_128k_max.py

# 2. 128K MoE cache vs static -ncmoe vs cpu-share sweep
python3 -u scripts/bench_128k_tps.py

# 3. 256K GSQ-RCO-IQ2_S + DFlash2 combo sweep (29.18 tok/s warm @ 256K)
python3 -u scripts/bench_iq2s_combo.py

# 4. Head-to-head Strata Compact 256K (int4 KV) speed + 6-suite quality
python3 -u scripts/bench_strata_256k.py

# 5. 6-suite local quality check (--thinking recommended for coding/agentic parity)
python3 -u scripts/bench_suite.py --thinking \
  --suites bfcl_v4,livecodebench,humanbench,reviewbench,testgeneval,contextbench_256k \
  --out benchmarks/suite_latest.json

# 6. Full-dataset LiveCodeBench v6 (175 problems vs 70.86% BF16 / 71.24% IQ3_XXS / 68.38% IQ2_S)
python3 -u scripts/eval_lcb_v6.py --effort high \
  --out benchmarks/lcb_v6_gsq_256k_dflash2.jsonl
```

## 4. Master Verified Throughput & Telemetry Ledger (128K & 256K)

| Run File / Commit | Model, Engine & Config | Context | Warm `tg` | Long-Code `pp` | VRAM (Free) | Quality & Mechanistic Notes |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| `b3c29b5` *(DF2 DynCtx + Basalt #4/#6)* | `GSQ-RCO-IQ2_S-Slim2` + `DF2 Q4_0` (`mc2816`, `attn_mix.cur` fix, `32K+1024` DynCtx, `cudaStreamQuery` kick, `dio`) | **128K** | **`70.37 / 68.09`** *(peak `71.43 / 70.36`)* | — | `5,357 MiB` (`469`) | **All-time `rust_2k` record** (`dl=4.14`, `acc=68.72%`) / `code_edit` (`dl=3.96`, `acc=71.12%`); `80938ab` post-PLE `attn_mix.cur` jumped `dl` `2.21 → 4.14` (`+36.7%`, `51.49 → 70.37`); Basalt #4 lifted `rust_2k` `+4.0%` & `code_edit` `+2.0%` while cutting `-16 MiB` VRAM |
| `b3c29b5` *(Heretic-v2, cal 41-wt)* | `Heretic-v2-GSQ-RCO-IQ2_S` + `DF2 Q4_0` (`mc2816`, `attn_mix.cur` + Basalt #4/#6, calibrated 41-wt) | **128K** | **`67.78 / 67.05`** *(peak `68.26 / 67.16`)* | — | — | `rust_2k` (`dl=4.04`) / `code_edit`; **`6/6` PASS**, **`PPL 1.843`**, **`0/5` refusal** |
| `p0_p1_p4_verified.json` (`f228a58`) | `GSQ-RCO-IQ2_S-Slim2` + `DEV_MODE=1` 32K Continuous Soak (`32,768` tok, `KV_RES=16K`, `L2-A`) | **128K** | **`49.495 tok/s`** | — | `5,585–5,607 MiB` (`0` drift post-spill) | `0` cliff @ 16K spill (`49.45 → 49.79 tok/s`), `0` thermal throttle @ `83.6 °C`, `RssAnon` peak `1,429.83 MiB <= 2,048 MiB` **PASS**, raw trace `benchmarks/traces/p4_32k_telemetry.jsonl` |
| `Phase 3B` (`050ce5f`) | `GSQ-RCO-IQ2_S-Slim2` + Native MTP `shared-Q4_0` (`mc2560`, `n_max=2`, `KV_RES=16K`, `dio`) | **128K** | **`62.65` / `63.83`** | — | `5,535 MiB` (`291`) | Phase 3B MTP baseline (`+5.06 tok/s` vs Wave 14 `57.59`, `77.03%` acc / `2.54` len); `code_edit` (`83.90%` acc / `2.68` len) |
| `Phase 3B` (`050ce5f`) | `GSQ-RCO-IQ2_S-Slim2` + Native MTP `shared-Q2_K` (`mc2816`, `n_max=2`, `KV_RES=16K`, `dio`) | **128K** | **`60.92` / `61.39`** | — | `5,535 MiB` (`291`) | `rust_2k` (`75.99%` / `2.52` len) / `code_edit` (`82.96%` / `2.66` len); FlashHead (`slim2-c1024-m243.fh.gguf`, `4.95 MiB`, `C=1024, M=243`, C-accel CPU build `~61.3s`) shaves `~0.60 ms` sync (`+1.44 tok/s` on `code_edit` @ `mc2304`), dense wins `rust_2k` |
| `Phase 3A` (`050ce5f`) | `GSQ-RCO-IQ2_S-Slim2` + `DF2 Q4_0` Tiered 16K QSA KV + 256K NVMe Spill (`mc2816`, `tiered_direct`, `splits=42`) | **256K** | **`71.69` / `53.54`** | `269.28 tok/s` (35K) | `5,537 MiB` | `code_edit` (`73.44%` acc / `4.44` len) / `rust_2k`; `128K mc3072`: `55.87 / 62.98 tok/s` (`MoE hit 90.93%`, `eff_bw 270.63 GB/s`) |
| `Phase 3A` (`050ce5f`) | `GSQ-RCO-IQ2_S-Slim2` + `DF2 Q4_0` Spilled Occupied (`splits=52` dec / `131` pp, GPU `k_stage`/`v_stage`, `35K / 65K / 96K`) | **256K** | **`39.52 / 38.52 / 36.42`** | `269.28 / 173.85 / 132.25` | `5,537–5,561 MiB` (`265` @ `96K`) | `35K` (`34,855` tok): **`+51.5%`** vs pre-opt `26.09`, needle **PASS**; `65K` (`65,051` tok); `96K` (`95,850` tok): `1.5 GiB` NVMe spill, needle `KEY_96K` **PASS** (`CENTURION-96K-OK`) |
| `Phase 3B` *(Heretic-v2, cal 41L)* | `Heretic-v2-GSQ-RCO-IQ2_S` + `DF2 Q4_0` (`-c 131072`, `KV_RES=16K`, `mc2816`, `dio`, cal 41-wt) | **128K** | **`56.37 / 70.54`** | `85.45 / 345.37` | `5,557 MiB` (`269` boot; `5,735`/`5,753` peak) | `rust_2k` (`-0.71` vs uncal `57.08`, `52.87%` `1306/2470`, `2.77` len) / `code_edit` (**`+5.35 tok/s` / `+8.21%`** vs uncal `65.19`, `72.76%` `780/1072`, `4.22` len, `eff_bw 284.61 GB/s`); **`6/6` PASS**, **`PPL 1.843`**, **`0/5` refusal**, FlashHead `heretic-v2-c1024-m243.fh.gguf` (`4.95 MiB`, `mean_cos=0.5226`); MTP `shared-Q2_K` (`mc2304`): `56.32 / 58.23` |
| `External Control` | `Strata 0.1.75.1` Compact + `Qwen4-35B-A3B-MTP.strata` (`128K`, `q4_0`) | **128K** | `16.60 / 23.80` | — | — | `rust_2k` / `code_edit`; our `Slim2` MTP `62.65` / DF2 `71.69` is **3.77× / 3.01× faster** |
| `Wave 14` (`8d2b5f8`) | `GSQ-RCO-IQ2_S-Slim2` + GPU-only `DF2 Q4_0` (`dio`, `mc2528`, `VOCAB=32768`, 40L weighted) | **128K** | **`85.18 tok/s`** | `422.5 tok/s` | `5,611–5,655 MiB` (`171–215`) | Code-edit peak (`13.3×` vs `6.42`, `n-max 7`) |
| `Wave 14` (`8d2b5f8`) | `GSQ-RCO-IQ2_S-Slim2` + GPU-only `DF2 Q4_0` (`dio`, `mc2528`, `VOCAB=65536`, 40L weighted) | **128K** | **`68.40 tok/s`** | `422.5 tok/s` | `5,611–5,655 MiB` (`171–215`) | 5-trial `code_edit` (1024 tok) median (`64.39–77.24`; trials `68.40, 64.39, 77.24, 69.67, 65.63`) |
| `Wave 14` (`8d2b5f8`) | `GSQ-RCO-IQ2_S-Slim2` + GPU-only `DF2 Q4_0` (`dio`, `mc2528`, `VOCAB=65536`, 40L weighted) | **128K** | **`57.59 tok/s`** | `422.5 tok/s` | `5,611–5,655 MiB` (`171–215`) | 5-trial `rust_2k` (2048 tok) median (`55.81–60.17`; `90.33%` MoE hit, `62.17 MB/cyc`, `256.5 GB/s` eff BW, `79.7–86.6 °C @ 74.7–86.7 W`) |
| `Wave 14` (`8d2b5f8`) | `GSQ-RCO-IQ2_S-Slim2` + GPU-only `DF2 Q4_0` (`DEV_MODE=1`, `mmap` + `32 MiB` ring, `mc2528`, weighted) | **128K** | **`50.94 / 54.79`** | `383.0 tok/s` | `5,591 MiB` (`235`) | `rust_2k` / `code_edit`; **`1,152 MiB` `RssAnon`**, `14,773 MiB` (`14.4 GiB`) `MemAvailable` (`128k-iq2s-dflash2`) |
| `quality_check.py` (`Slim2`) | `GSQ-RCO-IQ2_S-Slim2` + GPU-only `DF2 Q4_0` (`mc2528`, `VOCAB=65536`) | **128K** | **`72.41` / `52.39`** | `422.5 tok/s` (16K) | `5,611–5,655 MiB` | **6/6 PASS** (`coding/merge_sorted` `72.41 t/s`, `math`, `tool`, `structured`, `needle@4K/16K` `--no-thinking`, PPL `1.930`) |
| `centurion_phase12_occupied.json` | `GSQ-RCO-IQ2_S-Slim` + `DF2 Q4_0` (`dio`, `mc2432`, Wave 11 baseline) | **128K** | `56.48 / 74.35` | `422.7 tok/s` | `5,623 MiB` (`203`) | Wave 11 sustained 2K Rust / code-edit peak |
| `ram_cap_128k_rtx3050.json` | `GSQ-RCO-IQ2_S` + `DF2 Q4_0` (`mc1792`, `dio`, `p_min 0.80`) | **128K** | `50.85 tok/s` | `318.9 tok/s` | `5,447 MiB` (`379`) | Pre-Centurion peak (`2.7 GiB` sys avail) |
| `vram_tps_push_rtx3050.json` | `GSQ-RCO-IQ2_S` + `DF2 Q4_0` (`mc1792`, `mmap`, `p_min 0.80`) | **128K** | `50.09 tok/s` | `250.5 tok/s` | `5,447 MiB` (`379`) | `13.6 GiB` sys avail (`DF2 Q4_0`: `222.78 MiB`, `1.63–1.79 ms/cyc`) |
| `vram_tps_push_rtx3050.json` | `GSQ-RCO-IQ2_S` + `DF2 Q4_0` (`mc512`, `ub128`, `p_min 0.80`) | **256K** | **`30.85 tok/s`** | `162.5 tok/s` | `5,349 MiB` (`477`) | `256k-iq2s-dflash2` (`4.8×` vs `6.42`, `84–94%` acc) |
| `tps_128k_max_rtx3050.json` | `GSQ-RCO-IQ2_S` + `DFlash2` (`mc1408`, `ub512`, `p_min 0.80`) | **128K** | `45.91 tok/s` | **`422.2 tok/s`** | `5,419 MiB` (`407`) | Early 128K `ub512` sweep |
| `tps_128k_max_rtx3050.json` | `GSQ-RCO-IQ3_XXS` + `DFlash2` (`mc1280`, `ub512`, `p_min 0.80`) | **128K** | **`37.26 tok/s`** | `336.7 tok/s` | `5,419 MiB` (`407`) | **`99.6%` BF16 recovery** · `128k-dflash2` |
| `iq2s_combo_256k_rtx3050.json` | `GSQ-RCO-IQ2_S` + `DFlash2` (`-ncmoe 39`, `mc256`, `p_min 0.80`) | **256K** | `29.18 tok/s` | `145.3 tok/s` | `5,567 MiB` (`259`) | Early 256K `IQ2_S` (`Q8_0` drafter) |
| `strata_256k_rtx3050.json` | `Strata Compact` (`int4` KV, no drafter) | **256K** | `28.00 tok/s` | **`424.7 tok/s`** | `5,201 MiB` (`625`) | `4/6` 100% (`50%` mini-LCB, `89.3%` match) |
| `dflash2_256k_rtx3050.json` | `GSQ-RCO-IQ3_XXS` + `DFlash2` (`n_max=3`, `mc512`) | **256K** | `25.07 tok/s` | `192.0 tok/s` | `5,631 MiB` (`195`) | **5/6 100%** (`suite_gsq_256k_df2_thinking.json`) |
| `ab_gsq_vs_ud_256k.json` | `GSQ-RCO-IQ3_XXS` + `MTP` (`n_max=2`, `mc320`) | **256K** | `21.64 tok/s` | `151.7 tok/s` | `5,581 MiB` (`245`) | `87.4%` MTP acceptance |
| `ab_gsq_vs_ud_256k.json` | `UD-IQ3_XXS` + `MTP` (`n_max=2`) | **256K** | `6.42 tok/s` | — | `5,677 MiB` (`149`) | Original 256K baseline |

### Steady-State Telemetry Anchors
- **Calibrated `Heretic-v2` (Phase 3B, 41-float `LLAMA_MOE_CACHE_WEIGHTS=1.949,0.989,1.158,0.843,0.933,0.839,0.573,0.697,0.899,0.826,0.723,0.710,0.876,0.874,1.370,0.694,0.883,0.897,1.295,0.544,0.827,0.893,0.912,0.933,0.642,0.895,1.300,0.655,0.906,0.886,0.922,0.839,1.085,1.340,1.002,1.180,1.434,0.990,1.898,1.892,1.000`):** Boot VRAM `5,557 MiB` used / `269 MiB` free. **`rust_2k` (2048 tok):** `56.37 tok/s` (`-0.71` vs uncalibrated `57.08`), `pp=85.45 tok/s`, acc `52.87%` (`1306/2470`), `mean len=2.77`, VRAM `5,735 / 91 MiB` free (`77.5 °C`, `76.8 W`), `[CENTURION_MOE] hit=83.33% miss/lyr=3.45 mb/cyc=131.69 sync_wait=30.34ms eff_bw=281.04GB/s`. **`code_edit` (1024 tok):** **`70.54 tok/s`** (**`+5.35 tok/s` / `+8.21%`** vs uncalibrated `65.19`), `pp=345.37 tok/s`, acc `72.76%` (`780/1072`), `mean len=4.22`, VRAM `5,753 / 73 MiB` free (`78.7 °C`, `74.0 W`), `[CENTURION_MOE] hit=82.42% miss/lyr=3.92 mb/cyc=149.86 sync_wait=32.49ms eff_bw=284.61GB/s`. Quality preserved: `6/6` PASS, `PPL 1.843` (beats stock `Slim2` `1.930`), `0/5` refusal, FlashHead `heretic-v2-c1024-m243.fh.gguf` (`4.95 MiB`, `mean_cos=0.5226`).
- **Wave 14 Steady-State (`6,800` cycles, `Slim2`, `dio`, `mc2528`, `VOCAB=65536`, 40-layer weighted):** `TGT 30.98 ms` (`28.58 ms` async + `2.40 ms` sync), `DF2 1.35 ms`, `MoE 90.33%` hit, `62.17 MB/cyc` (`-10.5%` PCIe traffic), `sync_wait 23.09 ms`, `eff_bw 256.5 GB/s`, VRAM `5,611–5,655 MiB` (`171–215 MiB` free), GPU `79.7–86.6 °C @ 74.7–86.7 W`.

## 5. P0 / P1 / P4 Verified Integrity Suite (`benchmarks/p0_p1_p4_verified.json`)

Archived at `HEAD=f228a58` (git state `7b88bfd` in JSON provenance) with raw per-token/telemetry JSONL traces (`benchmarks/traces/p0_mtp_5trial.jsonl`, `p0_df2_5trial.jsonl`, `p4_32k_telemetry.jsonl`) in [`benchmarks/p0_p1_p4_verified.json`](../benchmarks/p0_p1_p4_verified.json):

### 5.1 Suite 1 — P1 Multi-Domain L2-A ON vs. OFF (`LLAMA_LIGHTCONE_MOE=1`, `H2D=0`)

| Domain & Occupied Depth | L2-A OFF Median | L2-A ON Median | Delta (`tok/s`) | Delta (`%`) |
| :--- | :---: | :---: | :---: | :---: |
| **`rust_2k@occ0`** | `60.220 tok/s` | **`62.088 tok/s`** | `+1.868` | **`+3.10%`** |
| **`code_edit@occ0`** | `59.694 tok/s` | `58.271 tok/s` | `-1.423` | `-2.38%` |
| **`reasoning@occ0`** | `54.198 tok/s` | **`55.290 tok/s`** | `+1.092` | **`+2.01%`** |
| **`tool_calling@occ0`** | `56.490 tok/s` | **`58.459 tok/s`** | `+1.969` | **`+3.49%`** |
| **`rust_2k@occ32768`** *(32K spilled)* | `43.983 tok/s` | **`47.860 tok/s`** | `+3.877` | **`+8.81%`** |

### 5.2 Suite 2 — P0 5-Trial Cold vs. Warm Rolling Curves
- **`MTP shared-Q4_0 + L2-A` (`mc2560`, `rust_2k`):** Cold trial 1 `58.626 tok/s` → warm trials 2–5 median **`59.890 tok/s`** (`+1.18 tok/s` warm-cold, 5-trial median `59.468`, range `58.581–60.861`, rolling-512 sustained median `59.336` / peak `62.900`, VRAM peak `5,581 MiB`, `RssAnon` peak `1,728.61 MiB`).
- **`DFlash2 Q4_0 + L2-A` (`mc2816`, `code_edit`, pre-`80938ab` `attn_mix.cur` fix):** Cold trial 1 `53.268 tok/s` → warm median **`53.779 tok/s`** (5-trial median `53.268`, range `51.709–55.318`, rolling-512 sustained `53.627` / peak `58.297`, VRAM `5,371 MiB`). Subsequent `80938ab` + `fcbf7c9` + `b3c29b5` fixes lifted `Slim2 + DFlash2` to **`70.37` mean / `71.43` peak** (`rust_2k`) and **`68.09 / 70.36`** (`code_edit`).

### 5.3 Suite 3 — P4 32,768-Token Continuous `DEV_MODE=1` Soak (`663.07 s`)

> **Key Takeaway:** Crossing the `16K` QSA KV spill boundary during a `32,768`-token continuous generation produced **zero throughput cliff**, **zero VRAM drift**, and **zero thermal throttling** over `132` telemetry samples (`5.0 s` interval, `32,901` final occupied context).

| Telemetry Metric | Pre-16K Resident | Post-16K Spilled | Overall / Gate |
| :--- | :---: | :---: | :--- |
| **Rolling-512 Median TPS** | `49.454 tok/s` | **`49.785 tok/s`** | **`49.495 tok/s`** overall (`p10 47.044`, `p90 52.066`, `0` cliff) |
| **GPU VRAM Used (`MiB`)** | `5,585 → 5,587` | **`5,607 → 5,607`** | **`0 MiB` post-spill drift** (`leak_detected=false`) |
| **GPU Thermal / Clock / Power** | — | — | `83.56 °C` median (`84.75 °C` max), `1,920 MHz` SM, `78.79 W` median, **`sw_thermal=0`, `hw_thermal=0`** |
| **Host `RssAnon` / NVMe Spill** | — | — | Peak **`1,429.83 MiB <= 2,048 MiB`** (**PASS**), flat **`720.0 MiB`** NVMe spill |

## 6. P0 Genuinely Occupied Context Scaling (`16K`–`192K`)

Measured with `Slim2 + DFlash2 Q4_0`, `L2-A` (`LLAMA_LIGHTCONE_MOE=1`, `LLAMA_LIGHTCONE_MOE_H2D=0`), `KV_RES=16K` (`LLAMA_KV_RESIDENT=16384`), `256K` NVMe spill, `mc2816` (`-ncmoe 41`, `dio`), and `512` committed output tokens per depth ([`benchmarks/occupied_context_sweep.json`](../benchmarks/occupied_context_sweep.json) + `a233df2`):

| Target Depth | Occupied Context | Sustained `tg` | Prefill `pp` | DFlash2 Acc | Needle Recall | VRAM Used / Free | `RssAnon` | Telemetry Notes |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **16K** | `16,947` tok | **`44.76 tok/s`** | `272.7 tok/s` | `51.6%` | **PASS** | `5579 / 247 MiB` | `2069.8 MiB` | `NVMe 1440 MiB`, `splits=52`, `MoE hit 80.72%`, `sync_wait 21.94 ms` |
| **32K** | `33,801` tok | **`45.64 tok/s`** | `167.3 tok/s` | `50.5%` | **PASS** | `5583 / 243 MiB` | `1541.6 MiB` | `NVMe 1440 MiB`, `splits=54`, `MoE hit 82.98%`, `sync_wait 21.36 ms` |
| **64K** | `67,419` tok | **`39.70 tok/s`** | `82.5 tok/s` | `54.5%` | **PASS** | `5595 / 231 MiB` | `691.1 MiB` | `NVMe 1440 MiB`, `splits=54`, `MoE hit 82.77%`, `sync_wait 21.37 ms` |
| **128K** | `132,865` tok | **`37.63 tok/s`** | `67.4 tok/s` | `52.3%` | **PASS** | `5557 / 269 MiB` | `761.4 MiB` | `NVMe 1440 MiB`, `splits=52`, `MoE hit 83.11%`, `sync_wait 20.48 ms` |
| **192K** *(fixed `a233df2`)* | `201,873` tok | **`30.23 tok/s`** | `214.81 tok/s` | — | **PASS** @~100K spill | `5561 / 265 MiB` | — | Needle `CENTURION-OCC-192K-VORTEX63` **PASS**; fixed `tail_idxs`, `pool_idxs`, and Tier-0 overflow `-INFINITY` masking (`pre-fix` `198,565` tok: `34.22 tok/s`, FAIL) |

## 7. Reproducible Artifact & Commit Provenance

| Artifact / Commit | Size / Scope | Exact SHA-256 / Reference |
| :--- | :---: | :--- |
| `Qwen4-35B-A3B-GSQ-RCO-IQ2_S-Slim2-00001-of-00002.gguf` | `12,973,187,360 B` | `3fe33056d84159c43288c6667cdc2121464b6efed8447af80b53815978de45b7` |
| `Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00002-of-00002.gguf` *(Engram)* | `40,960,917,696 B` | *(lazy NVMe mmap shard)* |
| `mtp-Qwen4-35B-A3B-shared-Q4_0.gguf` | `523,464,064 B` | `e345fe9dd214f88a472c11321967d00c8a4f6cae8610b6d535700d3d1fe1bc15` |
| `dflash2-Qwen4-35B-A3B-Q4_0.gguf` | `233,599,008 B` | `079e71e3fdf8e4dac2a7413c5e12fd486b04672df6d2ef05841556aa0edbc817` |
| **`80938ab`** | Engine & launch | DFlash2 post-PLE `attn_mix.cur` fix, CUDA graph H2D race, MoE LRU age-mask, CUDA/NVMe leaks, `DEV_MODE=1` |
| **`fcbf7c9`** | CUDA DMA | Basalt #6 `cudaStreamQuery(copy_stream)` DMA kick in `moe_h2d_mark` |
| **`a233df2`** | Tiered KV | Mask unstaged QSA VRAM pool overflow (`-INFINITY`), `tail_idxs` / `pool_idxs` fix for `192K` needle recall |
| **`b3c29b5`** | DFlash2 | Basalt #4 listed draft vocab + `1,024` dynamic context rows (`32K+1024` default) |
| **`528ca29`** | CUDA sync | Basalt #3 mapped-memory doorbell + bounded SpinWait for MoE compute sync (`LLAMA_MOE_DOORBELL`) |
| **`19b4570`** | MoE cache | Basalt #7 `40×256` expert heat profile warm-start & live export (`profiles/slim2_40x256_heat.prof`) |
