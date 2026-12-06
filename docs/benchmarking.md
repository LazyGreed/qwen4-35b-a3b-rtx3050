# Benchmarking and quality measurement

`scripts/bench_api.py` measures an OpenAI-compatible `llama-server` endpoint;
`scripts/quality_check.py` scores it against a fixed prompt set. Both write
JSON documents with a schema version and provenance. Neither script starts a
server: point them at one that is already running (`scripts/serve.sh` is the
launcher used on this box).

Nothing here is a result. Results live in `benchmarks/*.json`; this page
describes how to produce ones that can be trusted.

## Conditions are never averaged together

A benchmark number without a residency condition is not comparable to anything.
`bench_api.py` records one of three labels per run:

| Condition | Meaning | How it is prepared |
|---|---|---|
| `cold_weights` | First touch: checkpoint pages are not in the page cache. | `posix_fadvise(POSIX_FADV_DONTNEED)` on every checkpoint file before each run; `--drop-caches` additionally writes `/proc/sys/vm/drop_caches=3` when run as root. |
| `warm_weights` | The model is resident. | A one-token warmup request before measuring. |
| `warm_kv` | The exact prompt's KV is prefilled and reused. | The exact prompt is sent once with `max_tokens=1`, then measured runs reuse the prefix. |

Each condition gets its own `conditions[]` entry, its own runs and its own
distribution summary. There is deliberately no cross-condition average.
`verified` and `verification` state whether the intended residency actually
happened; KV prefix reuse (`timings.cache_n`) is reported per run even in the
weights conditions, so contamination is visible instead of hidden.

## Reproducible inputs

Every result records:

- **Checkpoint**: absolute path, byte size and SHA-256 when available. Hashes
  are reused from `benchmarks/machine-manifest.json` when it was generated with
  `scripts/manifest.py --hash`; otherwise pass `--hash-model` or
  `--model-sha256 PATH=HEX`. An unavailable hash is recorded as unavailable,
  never guessed.
- **Prompt**: the exact text, its SHA-256 and its token count from
  `/tokenize` (or a labelled approximation when that endpoint is missing).
  Context padding is deterministic repetition of a fixed filler.
- **Generation**: temperature 0, seed, `n_predict`, `n_ctx`, batch/ubatch
  sizes, `n_threads`, offload flags (`n_gpu_layers`, `n_cpu_moe`), thinking
  flag, and the exact request payload sent to the server.

## Provenance

Per result:

- repo `HEAD`, branch, dirty flag and dirty paths;
- engine path/version from `scripts/manifest.py:engine()` (not re-probed);
- machine facts copied from `benchmarks/machine-manifest.json` (not re-probed);
- server PID, full command line, parsed launch flags, and any tokens the
  parser did not recognise;
- the exact benchmark command line.

## Distributions, not single numbers

Each condition's `summary.metrics` contains, for every measured metric, the
full distribution:

```
n, mean, median, p90, p99, min, max, stdev
```

`p90`/`p99` use linear interpolation. `stdev` is the sample standard
deviation (n-1), 0.0 for n=1 and null for n=0. Prefill and decode tokens/s are
separate fields. When the prompt was mostly served from KV cache, prefill
tokens/s is `null` instead of pretending cached tokens were processed.

## Resource evidence

Around every run the harness takes before/after snapshots and samples during
the run:

- peak RSS (sampled `VmRSS` max and lifetime `VmHWM`), server swap;
- VRAM used (min/max), GPU temperature, power, utilisation;
- swap in/out pages and bytes, major faults;
- NVMe read/write bytes from `/sys/block/<dev>/stat` sector deltas, plus
  `/proc/<pid>/io` storage read/write bytes;
- CPU package and thermal-zone temperatures before/after;
- GPU throttle reason masks before/after and during the run
  (`nvidia-smi --query-gpu=clocks_throttle_reasons.active`), with
  `thermal_or_power_observed` true only for thermal/power-cap bits.

## Result schema

`schema` is `qwen4.bench.result`, `schema_version` is `2`. Top-level layout:

```
schema, schema_version, generated_at_utc, generator
provenance { repo, engine, machine, server, command_line }
inputs     { checkpoint, prompt, generation, server_props }
conditions [ { name, verified, verification, preparation, runs, summary } ]
environment { started_at_utc, finished_at_utc, gpu_before, gpu_after,
              thermal_zones_before, thermal_zones_after }
label
```

Print the annotated skeleton without touching an endpoint:

```sh
python3 scripts/bench_api.py --print-schema
```

## Quality suite

`scripts/quality_check.py` reads `benchmarks/quality/prompts.json` and scores
each case deterministically:

| Kind | Scoring |
|---|---|
| coding | generated Python is executed against fixed tests |
| math | regex-extracted number compared with a tolerance |
| tool | function name, JSON arguments, required values and argument schema |
| structured | JSON is extracted and validated against a JSON schema subset |
| needle | exact retrieval of a unique code at several lengths/depths |
| perplexity | `exp(-mean logprob)` over greedy continuation tokens from `/v1/completions` |

Per case it reports seconds, completion tokens, tokens/s and
`accuracy_per_second = score / seconds`. The summary reports accuracy,
tokens/s and accuracy/s overall and per kind. Perplexity has no pass/fail
score and is reported separately (it is continuation perplexity, not corpus
perplexity).

## Commands

```sh
# benchmark, warm weights, three runs, full result document
python3 scripts/bench_api.py --runs 3 --condition warm_weights \
    --json-out benchmarks/bench_api_warm_weights.json

# cold weights (page cache evicted before each run)
python3 scripts/bench_api.py --condition cold_weights --runs 3 \
    --model-file ~/qwen4/models/UD-IQ3_XXS/Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf

# warm KV: same prompt prefilled, then reused
python3 scripts/bench_api.py --condition warm_kv --runs 3 --context 16384

# quality suite against the same endpoint
python3 scripts/quality_check.py --json-out benchmarks/quality_result.json

# list the fixed cases without calling the endpoint
python3 scripts/quality_check.py --list-cases
```

Both scripts are stdlib-only; no new dependencies are required.

---

## 256K (`262144`) + 32K `max_tokens` Benchmark Suite (Dec 2026)

All 256K runs target the RTX 3050 Laptop 6 GB (`sm_86`) with `q4_0` KV cache and official Qwen4 sampling defaults (`benchmarks/official-baselines.json`).

### Quick Commands

```bash
# 1. Head-to-head 256K A/B (GSQ-RCO-IQ3_XXS vs UD-IQ3_XXS)
python3 -u scripts/ab_256k.py

# 2. DFlash2 Q8_0 + MoE cache sweep (up to 25.07 tok/s warm @ 256K)
python3 -u scripts/bench_dflash2.py

# 3. 6-suite local quality check (--thinking recommended for coding/agentic parity)
python3 -u scripts/bench_suite.py --thinking \
  --suites bfcl_v4,livecodebench,humanbench,reviewbench,testgeneval,contextbench_256k \
  --out benchmarks/suite_latest.json

# 4. Full-dataset LiveCodeBench v6 (175 problems, resumable JSONL vs 70.86% BF16 / 71.24% GSQ-RCO)
python3 -u scripts/eval_lcb_v6.py --effort high \
  --out benchmarks/lcb_v6_gsq_256k_dflash2.jsonl
```

### Verified 256K Results Summary

| Run File | Model & Speculative Config | Warm `tg` | Prefill `pp` | VRAM | Quality (`--thinking`) |
| :--- | :--- | :---: | :---: | :---: | :--- |
| `dflash2_256k_rtx3050.json` | `GSQ-RCO-IQ3_XXS` + `DFlash2 Q8_0` (`n_max=3`) + `mc512` | **`25.07 tok/s`** | `27.3` (short) / **`192.0`** (9.5K) | `5,631 MiB` | **5/6 100%** (`suite_gsq_256k_df2_thinking.json`) |
| `ab_gsq_vs_ud_256k.json` | `GSQ-RCO-IQ3_XXS` + `MTP` (`n_max=2`) + `mc320` | `21.64 tok/s` | `151.7` (9.5K) | `5,581 MiB` | Non-thinking smoke logged |
| `ab_gsq_vs_ud_256k.json` | `UD-IQ3_XXS` + `MTP` (`n_max=2`) | `6.42 tok/s` | `1.78` (short) | `5,677 MiB` | 5/6 100% (non-thinking) |
