# Evidence ledger

*Snapshot: 2026-12-08; engine baseline [6a513d8](https://github.com/LazyGreed/qwen4-35b-a3b-rtx3050/commit/6a513d89410ea0c40ccac79f3e6f742023f3f336). No GPU experiments were rerun for this documentation revision.*

## How to read a result

- **Archived:** machine-readable summary is committed; underlying trace exists for the integrity suite. This is evidence of the recorded run, not independent replication.
- **Reported:** historical commit or experiment notes; raw matching per-run artifact is absent or not identified. Preserve, but do not promote to an audited headline.
- **Open:** unsupported as a general claim, or still needs a correctness/replication gate.

Decode TPS counts committed generated tokens and excludes prompt prefill and rejected drafts. Record the exact denominator: server generation interval, rolling client stream or end-to-end elapsed time. Configured capacity is not prompt occupancy. A short decode probe at a deep prompt is not a long generation soak at that depth.

## Archived integrity suite

Source: [p0_p1_p4_verified.json](../benchmarks/p0_p1_p4_verified.json), recorded Git head `7b88bfd`. Five trials per workload (one labeled cold, four warm); not five warm trials and not a matched cross-engine comparison.

| Workload | Configured tokens | Cold TPS | Warm median TPS | All-trial P10 TPS | Rolling-512 median TPS | Heuristic passes | VRAM peak MiB | RssAnon peak MiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| MTP / Rust | 131,072 | 58.626 | 59.890 | 58.599 | 59.336 | 5/5 | 5581 | 1728.61 |
| DFlash2 / edit | 131,072 | 53.268 | 53.779 | 52.097 | 53.627 | 2/5 | 5371 | 1620.92 |

Actual prompts: Rust 73 tokens, edit 217 tokens; 2,048 generated per trial. The recorded occupancy fields are ~2.1K/2.3K, not 128K. The labels cold/warm do not independently prove OS page-cache residency. Sources: [MTP trace](../benchmarks/traces/p0_mtp_5trial.jsonl) and [DFlash2 trace](../benchmarks/traces/p0_df2_5trial.jsonl).

L2-A validation at low occupancy: Rust +3.10%, edit −2.38%, reasoning +2.01%, tools +3.49%; one trial per arm per workload in the archived multidomain data. Rust spilled-32K +8.81% in the historical report. Edit and reasoning failed their heuristics in both arms, and tool calling failed with L2-A enabled. These do not establish universal improvement or correctness.

### 32K continuous MTP generation

[Summary](../benchmarks/p0_p1_p4_verified.json) · [Telemetry](../benchmarks/traces/p4_32k_telemetry.jsonl)

| Metric | Observed |
|---|---:|
| Output tokens / duration | 32,768 / 663.07 s |
| Overall generation TPS | **49.495** |
| Rolling-512 median / P10 / P90 | 49.690 / 47.044 / 52.066 |
| Resident / spilled rolling median | 49.454 / 49.785 |
| VRAM peak / post-spill drift | 5,607 MiB / 0 MiB |
| Anonymous RSS peak | 1,429.83 MiB |
| Process swap, first → last / peak | 199.24 → 1,343.62 / 1,368.78 MiB |
| System available RAM, minimum | 1,001.93 MiB |
| NVMe spill allocation | 720 MiB |
| Temperature median / max | 83.56 / 84.75 °C |
| Sampled thermal-throttle flags | 0 |

No observed rolling-median cliff when crossing the 16K resident threshold. The anonymous RSS criterion passed, not a total RAM/swap or leak-proof guarantee. One run; no 32K-generation-at-128K/256K proof.

## Occupied-context sweep

Source: [occupied_context_sweep.json](../benchmarks/occupied_context_sweep.json), pre-fix, 256K configured, 16K resident KV, Slim2 + DFlash2 Q4_0, cache 2816 MiB, 512 output tokens per depth. Some depths reuse prompt KV, so prefill is delta throughput and not directly comparable to full prefill at every depth.

![Archived sweep](assets/occupied-context.svg)

| Target | Prompt/cache occupancy | Decode TPS | Prefill TPS | Needle evidence | VRAM MiB | Anonymous RSS MiB |
|---|---:|---:|---:|---|---:|---:|
| 16K | 16,947 | 44.76 | 272.69 | Pass; matching excerpt | 5579 | 2069.8 |
| 32K | 33,801 | 45.64 | 167.33 | Pass; matching excerpt | 5583 | 1541.6 |
| 64K | 67,419 | 39.70 | 82.55 | Pass; matching excerpt | 5595 | 691.1 |
| 128K | 132,865 | 37.63 | 67.42 | Pass flag; excerpt insufficient | 5557 | 761.4 |
| 192K | 198,565 | 34.22 | 34.80 | Fail | 5581 | 587.1 |

- 128K: `needle_pass=true`, but the stored excerpt does not contain the expected needle. Do not label it independently verified recall from this excerpt.
- 192K: archived expected `CENTURION-OCC-192K-VORTEX63`, recalled a different value. Failure remains in the data.
- [a233df2](https://github.com/LazyGreed/qwen4-35b-a3b-rtx3050/commit/a233df27624946af6d555f7e9675d46f476f49e1) masks unstaged QSA overflow entries to negative infinity. Historical docs report a separate post-fix run at 201,873 occupied tokens, 30.23 decode TPS, 214.81 prefill TPS and passing retrieval. **No matching structured post-fix receipt** is in the audited tree. Even a passing needle does not establish full-reference logit fidelity.
- 16K exceeded 2,048 MiB RssAnon (2,069.8 MiB); the sweep is not a universal sub-2-GiB claim.
- No archived 256K occupied measurement. Reserve generation space inside the configured window: `prompt + cached prefix + output + template overhead <= capacity`. A 32K output at near-256K occupancy needs a larger window or a separately evaluated eviction policy.

## Experimental tail pruning

Source: [6a513d8](https://github.com/LazyGreed/qwen4-35b-a3b-rtx3050/commit/6a513d89410ea0c40ccac79f3e6f742023f3f336). Reported historical observations, **not** a digest-pinned set of per-run receipts. All use DFlash2 Q4_0, draft n-max 7, backend sampling and 8K resident KV per the experiment notes. UD-IQ1_M used a different target and local IQ4_NL Engram.

| Configuration | `RUST` (`tok/s`) | `EDIT` (`tok/s`) | Cache Hit | `MB/cyc` | `quality_check.py` (`--no-thinking`) | Notes |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `Slim2` (`k=8`, stock) | `66.03` | `86.36` | `85.23%` | `136.39` | **10/10 PASS** (`PPL 1.751`) | Reported default smoke pass |
| `Slim2` (`k=8`, `LLAMA_MOE_TAIL_PRUNE=4`) | `71.02` | `98.16` | `94.51%` | `42.04` | **10/10 PASS** (`PPL 1.788`) | Cache-aware tail prune |
| `Slim2` (`k=8`, `LLAMA_MOE_TAIL_PRUNE=3`) | `70.02` | **`102.77`** | `96.47%` | `26.67` | **10/10 PASS** (`PPL 1.813`) | Approximate `>100 tok/s` edit; smoke pass only |
| `Slim2` (`k=5`, `--override-kv`) | `76.22` | **`117.40`** | `90.00%` | `58.43` | **10/10 PASS** (`PPL 1.868`) | Static top-5 routing |
| `Slim2` (`k=4`, `--override-kv`) | `89.80` | **`137.52`** | `92.12%` | `44.20` | **10/10 PASS** (`PPL 2.425`) | Higher PPL; `103.5 tok/s` coding |
| `Slim2` (`k=4`, `LLAMA_MOE_TAIL_PRUNE=2`) | `99.33` | **`155.44`** | `96.98%` | `15.13` | — | Aggressive speed mode |
| `UD-IQ1_M` (`k=8`, stock, `mc3008`) | `73.73` | **`103.51`** | `88.23%` | `92.12` | `9/10` (`PPL 2.053` @ `mc2048`) | Math fail; `ok=True` edit |
| `UD-IQ1_M` (`k=8`, `LLAMA_MOE_TAIL_PRUNE=3`) | `79.26` | **`125.84`** | `97.51%` | `17.15` | `9/10` (`PPL 1.931`) | Coding/tool/struct/6-needle PASS, math fail |
| `UD-IQ1_M` (`k=5`, `LLAMA_MOE_TAIL_PRUNE=3`) | `82.75` | **`149.76`** | `96.68%` | `15.65` | — | `ok=True` edit (`80.6%` acc) |
| `UD-IQ1_M` (`k=4`, `LLAMA_MOE_TAIL_PRUNE=2`) | **`145.95`** | **`162.26`** | `97.35%` | `12.53` | Degraded (math/tool fail) | Peak edit throughput (`151.04` 2nd run); quality tradeoff |

- **Draft block cap (`DFlash2`):** Extending `n_max` to `11` or `15` on `UD-IQ1_M` (`k=4, tp=2`) drops acceptance (`75% → 65.8%–70.1%`) and slows `EDIT` to `118.47–134.05 tok/s` because `DFlash2` is trained for `block_size=8` (`n_max=7`).
- **Next bottleneck (`~162 → 200 tok/s`):** At `12.53 MB/cyc`, the reported lower traffic suggests PCIe transfer may no longer dominate—`~22–24 ms/cycle` is spent in `42` host-device CUDA graph splits (`sync_wait`). A candidate route toward `200 tok/s` is GPU-side hit-check / fused graph execution to eliminate per-layer host syncs.

Changed routing/zeroed expert contributions can alter logits. PPL and smoke results are not evidence of losslessness. Do not equate short edit rates with 32K sustained generation or real agentic task completion. Raw traces, matched task correctness, seeds and exact launch flags are required before promoting this frontier.

## Historical throughput ledger

Preserved from the pre-rewrite docs for research provenance. Treat each row as **reported**, except where explicitly linked to the integrity receipt above. Allocation labels do not prove occupancy. Cross-model / workload / context speedup ratios are descriptive, not controlled comparisons.

| Commit / Artifact | Model & Configuration | Ctx | Warm `tg` | `pp` | VRAM (Free) | Notes |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| Post-cleanup clean build | `Slim2` + `DF2 Q4_0` (`dio`, `mc3136`, `KV_RES=8192`, `32K+1024`) | **128K** | **`68.48 / 91.48`** | — | `5,639 MiB` (`187`) | Clean build `[409/409]` PASS + `quality_check.py` **10/10 PASS**; **`91.48 tok/s`** reported code-edit peak (`80.4%` acc) |
| `c15ca56` | `Slim2` + MTP `shared-Q2_K` (`mc2816`, `MTP_N_CTX=8192`, GDN `n_r>0`) + `IQ4_NL` PLE | **128K** | **`59.96 / 58.48`** *(+`4.40` PLE)* | — | `5,425 MiB` (`401`) | `-330 MiB` reclaimed; `IQ4_NL` PLE `38.15 → 10.73 GiB` (cos `0.9973–0.9976`, `VmPin=0`) |
| `47adbf8` | `Slim2` + `DF2 Q4_0` (`-bs`, `ASYNC_SET_TENSOR`, `CHUNK_SIZE=0`, `FAST_REPLAY`, `mc2816`) | **128K** | **`68.49 / 67.55`** *(peak `70.56 / 71.69`)* | — | — | `+15.0%` `rust_2k` (`+4.95` from `-bs`); `MMF_DETERMINISTIC=1` hits `69.87 / 72.27` `code_edit` |
| `b3c29b5` | `Slim2` + `DF2 Q4_0` (`mc2816`, `attn_mix.cur`, `32K+1024` DynCtx, DMA kick, `dio`) | **128K** | **`70.37 / 68.09`** *(peak `71.43 / 70.36`)* | — | `5,357 MiB` (`469`) | Reported historical `rust_2k` record (`dl=4.14`, `68.72%` acc) / `code_edit` (`dl=3.96`, `71.12%` acc) |
| `b3c29b5` | `Heretic-v2-GSQ-RCO-IQ2_S` + `DF2 Q4_0` (`mc2816`, cal 41-wt) | **128K** | **`67.78 / 67.05`** *(peak `68.26 / 67.16`)* | — | — | `rust_2k` (`dl=4.04`) / `code_edit`; **`6/6` PASS**, **`PPL 1.843`**, **`0/5` refusal** |
| `p0_p1_p4_verified.json` (recorded head `7b88bfd`) | `Slim2` + `DEV_MODE=1` 32K Continuous Soak (`32,768` tok, `KV_RES=16K`, `L2-A`) | **128K** | **`49.495 tok/s`** | — | `5,585–5,607 MiB` | No observed median cliff @ 16K spill (`49.45 → 49.79`), `0 MiB` post-spill drift, `RssAnon 1,429.83 MiB` **PASS** |
| `050ce5f` | `Slim2` + MTP `shared-Q4_0` (`mc2560`, `n_max=2`, `KV_RES=16K`, `L2-A`) | **128K** | **`63.64 / 63.83`** | — | `5,535 MiB` (`291`) | `59.89` median of four warm trials (five total) (`p0_p1_p4_verified.json`), `77–84%` acc |
| `050ce5f` | `Slim2` + `DF2 Q4_0` Tiered 16K QSA KV + 256K NVMe Spill (`mc2816`, `splits=42`) | **256K** | **`71.69 / 53.54`** | `269.3` (35K) | `5,537 MiB` | Short-prompt `code_edit` (`73.44%` / `4.44` len) / `rust_2k`; `96K` occ: `36.42 tok/s` (`KEY_96K` **PASS**) |
| `8d2b5f8` | `Slim2` + `DF2 Q4_0` (`dio`, `mc2528`, `VOCAB=32768`, 40L weighted) | **128K** | **`85.18 tok/s`** | `422.5 tok/s` | `5,611–5,655 MiB` | Code-edit peak (`13.3×` vs `6.42`, `n-max 7`); `DEV_MODE=1`: `50.94 / 54.79` (`1,152 MiB` `RssAnon`) |
| `IQ3_XXS` | `GSQ-RCO-IQ3_XXS` + `DF2 Q8_0` (`mmap`, `mc1280`, `ub512`) | **128K** | **`37.26 tok/s`** | `336.7 tok/s` | `5,419 MiB` (`407`) | `99.6%` external BF16 recovery reference (`128k-dflash2`) |
| External Control | `Strata 0.1.75.1` Compact + `MTP.strata` (`128K`, `q4_0`) | **128K** | `16.60 / 23.80` | — | — | `rust_2k` / `code_edit` |
| Initial Port | `UD-IQ3_XXS` + `MTP` (`n_max=2`) | **256K** | `6.42 tok/s` | — | `5,677 MiB` (`149`) | Starting 6 GB baseline |

## Quality evidence and external references

- [Deterministic prompt suite](../benchmarks/quality/prompts.json): coding, math, tools, structured data, needle retrieval and perplexity. The reported 10/10 and 6/6 results are smoke tests with different configurations, not broad model-quality estimates.
- [LiveCodeBench archive](../benchmarks/lcb_v6_gsq_256k_dflash2.jsonl): **1/1** recorded easy problem (43 tests). Not a 175-problem run or a statistically meaningful 100% benchmark score.
- Reported BFCL and ContextBench smoke results have no matching full-suite receipts at this head. Do not compare them to official full-suite scores.
- [Official/external baselines](../benchmarks/official-baselines.json) are captured references, not local evaluations. For example, 99.6% recovery for IQ3_XXS is the external reported aggregate over selected tasks, not measured local Slim2 recovery.

## Provenance and hashes

The machine [manifest](../benchmarks/machine-manifest.json) and [integrity summary](../benchmarks/p0_p1_p4_verified.json) are primary records. The latter contains launch commands, environment, model paths and hash values. Hash and verify every weight shard independently; a missing hash remains missing.

| Checkpoint | Bytes | SHA-256 from integrity summary |
|---|---:|---|
| slim2_part1 | 12,973,187,360 | `3fe33056d84159c43288c6667cdc2121464b6efed8447af80b53815978de45b7` |
| slim2_part2_engram | 40,960,917,696 | Not recorded |
| mtp_shared_q4_0 | 523,464,064 | `e345fe9dd214f88a472c11321967d00c8a4f6cae8610b6d535700d3d1fe1bc15` |
| dflash2_q4_0 | 233,599,008 | `079e71e3fdf8e4dac2a7413c5e12fd486b04672df6d2ef05841556aa0edbc817` |

The older documentation gave a different MTP hash (`fe7abe1e5c1a3562e9894eb320a7cf13b0284b945397f172ec5112ed478baada`) for a similarly sized file. Retain the recorded integrity hash above; do not silently identify those artifacts as identical.

Historical mechanisms are linked to commits in the [research report](architecture.md). For exact historical docs, see [the pinned original ledger](https://github.com/LazyGreed/qwen4-35b-a3b-rtx3050/blob/6a513d89410ea0c40ccac79f3e6f742023f3f336/docs/benchmarking.md).

## Acceptance gates for future headlines

Pin repo/engine revision, command, environment, every weight digest, prompt digest, workload/seed and raw output. Separate cold weights, warm weights, warm KV. At each feasible occupied depth, measure at least five trials, per-token traces, TTFT, median/P10 decode TPS, end-to-end TPS, accepted length, correctness, VRAM, anonymous RSS, cgroup memory, swap, NVMe I/O, temperatures and clocks. Label smoke, exact parity, external reference and approximation separately. Preserve failed runs.
