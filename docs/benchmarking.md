# Measurement Protocol, Occupied-Context Scaling & Empirical Ledger

*Reproducible benchmarking discipline, residency controls, quality verification, and provenance for `Qwen4-35B-A3B` on RTX 3050 Laptop 6 GB.*

---

On a 6 GB laptop GPU streaming a 55B-parameter hybrid model across `PCIe Gen4 x8`, single-point TPS numbers are meaningless unless **memory residency**, **configured vs. genuinely occupied context**, **thermal/power throttling**, and **SHA-256 checkpoint provenance** are locked down.

`scripts/bench_api.py` measures any running OpenAI-compatible `llama-server` endpoint (`scripts/launch.sh` or `scripts/serve.sh`); `scripts/quality_check.py` scores it against fixed deterministic cases. Both are stdlib-only and emit versioned JSON with full provenance.

## 1. Residency & Provenance Protocol

### 1.1 Conditions Are Never Averaged Together

Every `bench_api.py` run is labeled with one of three residency conditions and summarized independently—never averaged across conditions:

| Condition | Meaning | Preparation |
| :--- | :--- | :--- |
| **`cold_weights`** | First touch: checkpoint pages are absent from the OS page cache. | `posix_fadvise(POSIX_FADV_DONTNEED)` on every checkpoint file before each run (`--drop-caches` also writes `/proc/sys/vm/drop_caches=3` as root). |
| **`warm_weights`** | Model weights are resident. | Single-token warmup request prior to measurement. |
| **`warm_kv`** | Exact prompt KV is prefilled and reused. | Exact prompt sent once with `max_tokens=1`; measured runs reuse the prefix. |

`verified` and `verification` record whether the intended residency held, and `timings.cache_n` is logged per run so accidental prefix reuse is visible rather than hidden.

> Configured capacity (`-c 262144`) is never conflated with genuinely occupied context (`tokens_cached + prompt_n`), and rejected speculative drafts or prefill tokens are never counted toward decode TPS.

### 1.2 Logged Evidence & Schema (`qwen4.bench.result` v2)

Every result records:
- **Checkpoint & prompt:** absolute path, byte size, SHA-256 (`benchmarks/machine-manifest.json` via `scripts/manifest.py --hash`, or `--hash-model` / `--model-sha256`), exact prompt text + SHA-256 + `/tokenize` count.
- **Provenance:** repo `HEAD`, branch, dirty state/paths, engine version, machine manifest, server PID, full command line, and benchmark CLI.
- **Distributions:** `n, mean, median, p90, p99, min, max, stdev` (linear interpolation for percentiles; sample `n-1` stdev). Prefill and decode TPS are separate (`pp` is `null` on KV cache hits).
- **Hardware telemetry:** sampled `VmRSS` / `VmHWM`, swap pages/bytes, major faults, VRAM `min`/`max`, GPU temp/power/utilization/throttle bitmask (`clocks_throttle_reasons.active`), NVMe sector deltas (`/sys/block/<dev>/stat` + `/proc/<pid>/io`), and CPU thermal zones.

Inspect the schema without touching a server: `python3 scripts/bench_api.py --print-schema`.

### 1.3 Deterministic Quality Suite (`scripts/quality_check.py`)

Reads `benchmarks/quality/prompts.json` and scores six deterministic categories:

| Kind | Scoring Rule |
| :--- | :--- |
| **`coding`** | Generated Python executed against fixed unit tests. |
| **`math`** | Regex-extracted numeric answer checked within tolerance. |
| **`tool`** | Function name, JSON arguments, required values, and schema validation. |
| **`structured`** | Extracted JSON validated against a JSON schema subset. |
| **`needle`** | Exact code retrieval across context lengths and NVMe spill depths. |
| **`perplexity`** | `exp(-mean logprob)` over greedy continuation tokens from `/v1/completions` (reported separately). |

## 2. Reproducible Commands

```bash
# Schema v2 API throughput (warm weights, cold weights, warm KV)
python3 scripts/bench_api.py --runs 3 --condition warm_weights --json-out benchmarks/bench_api_warm_weights.json
python3 scripts/bench_api.py --runs 3 --condition cold_weights --model-file ~/qwen4/models/UD-IQ3_XXS/Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf
python3 scripts/bench_api.py --runs 3 --condition warm_kv --context 16384

# Deterministic quality parity
python3 scripts/quality_check.py --json-out benchmarks/quality_result.json

# Occupied-context, 5-trial, 32K soak, and L2-A multi-domain harness
python3 -u scripts/bench_p0_occupied.py --help
python3 -u scripts/bench_occupied_context_sweep.py

# 6-suite local quality check & LiveCodeBench v6 (175 problems)
python3 -u scripts/bench_suite.py --thinking \
  --suites bfcl_v4,livecodebench,humanbench,reviewbench,testgeneval,contextbench_256k \
  --out benchmarks/suite_latest.json
python3 -u scripts/eval_lcb_v6.py --effort high --out benchmarks/lcb_v6_gsq_256k_dflash2.jsonl
```

## 3. Verified Throughput Ledger

| Commit / Artifact | Model & Configuration | Ctx | Warm `tg` | `pp` | VRAM (Free) | Notes |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| Post-cleanup clean build | `Slim2` + `DF2 Q4_0` (`dio`, `mc3136`, `KV_RES=8192`, `32K+1024`) | **128K** | **`68.48 / 91.48`** | — | `5,639 MiB` (`187`) | Clean build `[409/409]` PASS + `quality_check.py` **10/10 PASS**; **`91.48 tok/s`** code-edit peak (`80.4%` acc) |
| `c15ca56` | `Slim2` + MTP `shared-Q2_K` (`mc2816`, `MTP_N_CTX=8192`, GDN `n_r>0`) + `IQ4_NL` PLE | **128K** | **`59.96 / 58.48`** *(+`4.40` PLE)* | — | `5,425 MiB` (`401`) | `-330 MiB` reclaimed; `IQ4_NL` PLE `38.15 → 10.73 GiB` (cos `0.9973–0.9976`, `VmPin=0`) |
| `47adbf8` | `Slim2` + `DF2 Q4_0` (`-bs`, `ASYNC_SET_TENSOR`, `CHUNK_SIZE=0`, `FAST_REPLAY`, `mc2816`) | **128K** | **`68.49 / 67.55`** *(peak `70.56 / 71.69`)* | — | — | `+15.0%` `rust_2k` (`+4.95` from `-bs`); `MMF_DETERMINISTIC=1` hits `69.87 / 72.27` `code_edit` |
| `b3c29b5` | `Slim2` + `DF2 Q4_0` (`mc2816`, `attn_mix.cur`, `32K+1024` DynCtx, DMA kick, `dio`) | **128K** | **`70.37 / 68.09`** *(peak `71.43 / 70.36`)* | — | `5,357 MiB` (`469`) | **All-time `rust_2k` record** (`dl=4.14`, `68.72%` acc) / `code_edit` (`dl=3.96`, `71.12%` acc) |
| `b3c29b5` | `Heretic-v2-GSQ-RCO-IQ2_S` + `DF2 Q4_0` (`mc2816`, cal 41-wt) | **128K** | **`67.78 / 67.05`** *(peak `68.26 / 67.16`)* | — | — | `rust_2k` (`dl=4.04`) / `code_edit`; **`6/6` PASS**, **`PPL 1.843`**, **`0/5` refusal** |
| `p0_p1_p4_verified.json` (`f228a58`) | `Slim2` + `DEV_MODE=1` 32K Continuous Soak (`32,768` tok, `KV_RES=16K`, `L2-A`) | **128K** | **`49.495 tok/s`** | — | `5,585–5,607 MiB` | `0` cliff @ 16K spill (`49.45 → 49.79`), `0 MiB` post-spill drift, `RssAnon 1,429.83 MiB` **PASS** |
| `050ce5f` | `Slim2` + MTP `shared-Q4_0` (`mc2560`, `n_max=2`, `KV_RES=16K`, `L2-A`) | **128K** | **`63.64 / 63.83`** | — | `5,535 MiB` (`291`) | `59.89` warm 5-trial median (`p0_p1_p4_verified.json`), `77–84%` acc |
| `050ce5f` | `Slim2` + `DF2 Q4_0` Tiered 16K QSA KV + 256K NVMe Spill (`mc2816`, `splits=42`) | **256K** | **`71.69 / 53.54`** | `269.3` (35K) | `5,537 MiB` | Short-prompt `code_edit` (`73.44%` / `4.44` len) / `rust_2k`; `96K` occ: `36.42 tok/s` (`KEY_96K` **PASS**) |
| `8d2b5f8` | `Slim2` + `DF2 Q4_0` (`dio`, `mc2528`, `VOCAB=32768`, 40L weighted) | **128K** | **`85.18 tok/s`** | `422.5 tok/s` | `5,611–5,655 MiB` | Code-edit peak (`13.3×` vs `6.42`, `n-max 7`); `DEV_MODE=1`: `50.94 / 54.79` (`1,152 MiB` `RssAnon`) |
| `IQ3_XXS` | `GSQ-RCO-IQ3_XXS` + `DF2 Q8_0` (`mmap`, `mc1280`, `ub512`) | **128K** | **`37.26 tok/s`** | `336.7 tok/s` | `5,419 MiB` (`407`) | `99.6%` BF16 recovery (`128k-dflash2`) |
| External Control | `Strata 0.1.75.1` Compact + `MTP.strata` (`128K`, `q4_0`) | **128K** | `16.60 / 23.80` | — | — | `rust_2k` / `code_edit` |
| Initial Port | `UD-IQ3_XXS` + `MTP` (`n_max=2`) | **256K** | `6.42 tok/s` | — | `5,677 MiB` (`149`) | Starting 6 GB baseline |

## 3.5 Cache-Aware Tail Pruning (`LLAMA_MOE_TAIL_PRUNE`) & 1-bit `UD-IQ1_M` Frontier (`100–162 tok/s`)

Implemented in `engines/llama.cpp/src/llama-moe-cache.cpp`: setting `LLAMA_MOE_TAIL_PRUNE=K` keeps the top-`K` routed experts (loading on miss) plus any VRAM-cached tail experts, while zeroing only cold tail misses into dedicated zero slots (avoiding PCIe fetches and LRU churn). Default behavior when unset is unchanged (`128k-iq2s-dflash2` post-build regression check: **10/10 PASS**, `PPL 1.751`).

All runs below use `DFlash2 Q4_0` (`--spec-type draft-dflash2 --spec-draft-n-max 7`, `-bs`, `LLAMA_KV_RESIDENT=8192`). `UD-IQ1_M` uses [unsloth/Qwen4-35B-A3B-GGUF `UD-IQ1_M`](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/main/UD-IQ1_M) part-1 (`10.8 GB`) symlinked to local `IQ4_NL` n-gram table (`mc3008`).

| Configuration | `RUST` (`tok/s`) | `EDIT` (`tok/s`) | Cache Hit | `MB/cyc` | `quality_check.py` (`--no-thinking`) | Notes |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `Slim2` (`k=8`, stock) | `66.03` | `86.36` | `85.23%` | `136.39` | **10/10 PASS** (`PPL 1.751`) | Zero-regression default |
| `Slim2` (`k=8`, `LLAMA_MOE_TAIL_PRUNE=4`) | `71.02` | `98.16` | `94.51%` | `42.04` | **10/10 PASS** (`PPL 1.788`) | Cache-aware tail prune |
| `Slim2` (`k=8`, `LLAMA_MOE_TAIL_PRUNE=3`) | `70.02` | **`102.77`** | `96.47%` | `26.67` | **10/10 PASS** (`PPL 1.813`) | Lossless `>100 tok/s` on `Slim2` |
| `Slim2` (`k=5`, `--override-kv`) | `76.22` | **`117.40`** | `90.00%` | `58.43` | **10/10 PASS** (`PPL 1.868`) | Static top-5 routing |
| `Slim2` (`k=4`, `--override-kv`) | `89.80` | **`137.52`** | `92.12%` | `44.20` | **10/10 PASS** (`PPL 2.425`) | Higher PPL; `103.5 tok/s` coding |
| `Slim2` (`k=4`, `LLAMA_MOE_TAIL_PRUNE=2`) | `99.33` | **`155.44`** | `96.98%` | `15.13` | — | Aggressive speed mode |
| `UD-IQ1_M` (`k=8`, stock, `mc3008`) | `73.73` | **`103.51`** | `88.23%` | `92.12` | `9/10` (`PPL 2.053` @ `mc2048`) | Math fail; `ok=True` edit |
| `UD-IQ1_M` (`k=8`, `LLAMA_MOE_TAIL_PRUNE=3`) | `79.26` | **`125.84`** | `97.51%` | `17.15` | `9/10` (`PPL 1.931`) | Coding/tool/struct/6-needle PASS, math fail |
| `UD-IQ1_M` (`k=5`, `LLAMA_MOE_TAIL_PRUNE=3`) | `82.75` | **`149.76`** | `96.68%` | `15.65` | — | `ok=True` edit (`80.6%` acc) |
| `UD-IQ1_M` (`k=4`, `LLAMA_MOE_TAIL_PRUNE=2`) | **`145.95`** | **`162.26`** | `97.35%` | `12.53` | Degraded (math/tool fail) | Peak edit throughput (`151.04` 2nd run); quality tradeoff |

- **Draft block cap (`DFlash2`):** Extending `n_max` to `11` or `15` on `UD-IQ1_M` (`k=4, tp=2`) drops acceptance (`75% → 65.8%–70.1%`) and slows `EDIT` to `118.47–134.05 tok/s` because `DFlash2` is trained for `block_size=8` (`n_max=7`).
- **Next bottleneck (`~162 → 200 tok/s`):** At `12.53 MB/cyc`, PCIe transfer is no longer dominant—`~22–24 ms/cycle` is spent in `42` host-device CUDA graph splits (`sync_wait`). Breaking `200 tok/s` cleanly requires GPU-side hit-check / fused graph execution to eliminate per-layer host syncs.

## 4. Integrity Suites (`benchmarks/p0_p1_p4_verified.json`)

Raw per-token and telemetry traces are archived under `benchmarks/traces/` (`p0_mtp_5trial.jsonl`, `p0_df2_5trial.jsonl`, `p4_32k_telemetry.jsonl`).

- **Multidomain heuristic checks (`suite1_p1_l2a_validation.multidomain_0k`):** `rust_2k` and `spilled_32k` passed, whereas `multidomain_0k` recorded heuristic failures on `code_edit` (`has_class=false` on both `L2-A` OFF and ON), `reasoning` (`exact_answer_ok=false` on both OFF and ON), and `tool_calling` (`invalid_json_blocks=1` / `service=false` on `L2-A` ON).
- **Post-cleanup clean build & regression:** After stripping `engines/llama.cpp/` and wiping `build/`, `./scripts/build.sh` completed `[409/409]` cleanly and `scripts/quality_check.py --no-thinking` (`128k-iq2s-dflash2`) passed **10/10** scored cases (`coding/merge_sorted`, `math/average_speed`, `tool/weather_paris`, `structured/person`, `needle@1024/{0.1,0.5,0.9}`, `needle@4096/{0.1,0.5,0.9}`).

- **5-Trial Cold vs. Warm (`MTP shared-Q4_0 + L2-A`, `mc2560`, `rust_2k`):** Cold trial 1 `58.626 tok/s` → warm trials 2–5 median **`59.890 tok/s`** (range `58.581–60.861`, rolling-512 median `59.336` / peak `62.900`, VRAM peak `5,581 MiB`, `RssAnon` peak `1,728.61 MiB`).
- **32,768-Token Continuous `DEV_MODE=1` Soak (`663.07 s`, `132` samples @ `5 s`):**

| Telemetry Metric | Pre-16K Resident | Post-16K Spilled | Overall / Gate |
| :--- | :---: | :---: | :--- |
| **Rolling-512 Median TPS** | `49.454 tok/s` | **`49.785 tok/s`** | **`49.495 tok/s`** (`p10 47.044`, `p90 52.066`, `0` cliff) |
| **GPU VRAM Used** | `5,585 → 5,587 MiB` | **`5,607 → 5,607 MiB`** | **`0 MiB` post-spill drift** (`leak_detected=false`) |
| **GPU Thermal / Clock / Power** | — | — | `83.56 °C` median (`84.75 °C` max), `1,920 MHz`, `78.79 W`, **`0` throttle** |
| **Host `RssAnon` / NVMe Spill** | — | — | Peak **`1,429.83 MiB <= 2,048 MiB`** (**PASS**), flat `720.0 MiB` NVMe spill |

## 5. Genuinely Occupied Context Scaling (`16K`–`192K`)

Measured on `Slim2 + DFlash2 Q4_0`, `L2-A`, `KV_RES=16K`, `256K` NVMe spill, `mc2816` (`-ncmoe 41`, `dio`), `512` committed output tokens per depth ([`benchmarks/occupied_context_sweep.json`](../benchmarks/occupied_context_sweep.json)). **Note:** `benchmarks/occupied_context_sweep.json` still archives the pre-fix `192K` failure (`198,565` occ, `34.22 tok/s`, `needle_pass=false`); the `192K` row below reflects the post-`a233df2` verification run, and needle recall recovery at `192K` does **not** establish full-attention logit parity at `>16K` spill:

| Target | Occupied Context | Sustained `tg` | Prefill `pp` | DF2 Acc | Needle Recall | VRAM Used / Free | `RssAnon` | Telemetry |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **16K** | `16,947` tok | **`44.76 tok/s`** | `272.7 tok/s` | `51.6%` | **PASS** | `5579 / 247 MiB` | `2069.8 MiB` | `NVMe 1440 MiB`, `splits=52`, `hit 80.72%`, `sync_wait 21.94 ms` |
| **32K** | `33,801` tok | **`45.64 tok/s`** | `167.3 tok/s` | `50.5%` | **PASS** | `5583 / 243 MiB` | `1541.6 MiB` | `NVMe 1440 MiB`, `splits=54`, `hit 82.98%`, `sync_wait 21.36 ms` |
| **64K** | `67,419` tok | **`39.70 tok/s`** | `82.5 tok/s` | `54.5%` | **PASS** | `5595 / 231 MiB` | `691.1 MiB` | `NVMe 1440 MiB`, `splits=54`, `hit 82.77%`, `sync_wait 21.37 ms` |
| **128K** | `132,865` tok | **`37.63 tok/s`** | `67.4 tok/s` | `52.3%` | **PASS** | `5557 / 269 MiB` | `761.4 MiB` | `NVMe 1440 MiB`, `splits=52`, `hit 83.11%`, `sync_wait 20.48 ms` |
| **192K** | `201,873` tok | **`30.23 tok/s`** | `214.8 tok/s` | — | **PASS** @~100K | `5561 / 265 MiB` | — | `a233df2` Tier-0 overflow `-INFINITY` mask fix (`CENTURION-OCC-192K-VORTEX63`) |

## 6. Artifact & Commit Provenance

| Artifact / Commit | Scope / Size | SHA-256 / Summary |
| :--- | :---: | :--- |
| `Qwen4-35B-A3B-GSQ-RCO-IQ2_S-Slim2-00001-of-00002.gguf` | `12,973,187,360 B` | `3fe33056d84159c43288c6667cdc2121464b6efed8447af80b53815978de45b7` |
| `Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00002-of-00002.gguf` *(Engram)* | `40,960,917,696 B` | *(lazy NVMe mmap shard)* |
| `mtp-Qwen4-35B-A3B-shared-Q4_0.gguf` *(Dec 7 `e45bb952`)* | `523,464,064 B` | `fe7abe1e5c1a3562e9894eb320a7cf13b0284b945397f172ec5112ed478baada` |
| `dflash2-Qwen4-35B-A3B-Q4_0.gguf` | `233,599,008 B` | `079e71e3fdf8e4dac2a7413c5e12fd486b04672df6d2ef05841556aa0edbc817` |
| **`80938ab`** | Engine & launch | DFlash2 post-PLE `attn_mix.cur`, CUDA graph H2D race, MoE LRU age-mask, CUDA/NVMe leaks, `DEV_MODE=1` |
| **`fcbf7c9`** | CUDA DMA | `cudaStreamQuery(copy_stream)` DMA kick in `moe_h2d_mark` |
| **`a233df2`** | Tiered KV | Tier-0 QSA VRAM pool overflow `-INFINITY` mask + `tail_idxs`/`pool_idxs` fix (`192K` recall) |
| **`b3c29b5`** | DFlash2 | `32K + 1,024` dynamic context draft vocabulary |
| **`528ca29`** | CUDA sync | Mapped-memory doorbell + bounded SpinWait (`LLAMA_MOE_DOORBELL`) |
| **`19b4570`** | MoE cache | `40×256` expert heat-profile warm-start & export (`profiles/slim2_40x256_heat.prof`) |
| **`47adbf8`** | CUDA / MTP | `-bs`, `ASYNC_SET_TENSOR=1`, `CHUNK_SIZE=0`, `FAST_REPLAY=1`, `MMF_DETERMINISTIC`, `LLAMA_MTP_N_CTX=8192` |
| **`c15ca56`** | CUDA / PLE | GDN `n_r > 0` write guard, `mtp-l2a` `mc2816` (`59.96/58.48`), `IQ4_NL` PLE (`10.73 GiB`, `+4.40 tok/s`) |
