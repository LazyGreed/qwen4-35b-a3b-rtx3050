# Reproduce the experiments

This guide describes the checked-in scripts, not a fresh hardware validation. Archived commands and environment values in [the integrity summary](../benchmarks/p0_p1_p4_verified.json) take precedence when reproducing a particular run.

## 1. Build and checkpoints

Target: Linux, CUDA toolkit and compatible NVIDIA driver, CMake, Ninja, Python 3, Git, curl, Hugging Face CLI. Build the vendored engine; upstream llama.cpp is not a substitute for the Qwen4 patches.

```bash
export QWEN4_ROOT="$HOME/qwen4"   # or /nixcord/data/qwen4
scripts/build.sh
```

`QWEN4_ROOT` sets local model/log storage (default `$HOME/qwen4`); `MODELS` overrides the models directory. `JOBS` controls build parallelism (default 8). `DRYRUN=1 scripts/build.sh` prints build commands.

For the public GSQ-RCO IQ2_S fallback and DFlash2 Q8_0:

```bash
mkdir -p "$QWEN4_ROOT/models/GSQ-RCO-IQ2_S" "$QWEN4_ROOT/models/DFlash2"
hf download ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF \
  Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00001-of-00002.gguf \
  ngram/Qwen4-35B-A3B-ngram-BF16.gguf \
  --local-dir "$QWEN4_ROOT/models/GSQ-RCO-IQ2_S"
ln -sf ngram/Qwen4-35B-A3B-ngram-BF16.gguf \
  "$QWEN4_ROOT/models/GSQ-RCO-IQ2_S/Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00002-of-00002.gguf"
hf download foobarbif/Qwen4-35B-A3B-DFlash2-GGUF \
  dflash2-Qwen4-35B-A3B-Q8_0.gguf \
  --local-dir "$QWEN4_ROOT/models/DFlash2"
```

These filenames are carried from the previous quick start; upstream availability has not been revalidated. They are **not the exact Slim2 + Q4_0 checkpoints** used in the main archived tests. For those, supply the local variants listed below; no public source for an identical Slim2 file is established in this repository.

| Directory under models | Expected part 1 / drafter |
|---|---|
| GSQ-RCO-IQ2_S-Slim2 | Qwen4-35B-A3B-GSQ-RCO-IQ2_S-Slim2-00001-of-00002.gguf |
| GSQ-RCO-IQ2_S | Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00001-of-00002.gguf |
| DFlash2 | dflash2-Qwen4-35B-A3B-Q4_0.gguf or dflash2-Qwen4-35B-A3B-Q8_0.gguf |
| MTP | mtp-Qwen4-35B-A3B-shared-Q4_0.gguf |
| Heretic-v2-IQ2_S | Qwen4-35B-A3B-Uncensored-Heretic-v2-GSQ-RCO-IQ2_S-00001-of-00002.gguf |

Supply the companion shard for each target with the filename expected by the model loader. Verify the file contents and hashes, not just symlink names; the [ledger](benchmarking.md#provenance-and-hashes) records known sizes/digests. The archived Slim2 two-shard total is about 54 GB decimal before the drafter, build and spill files. Plan adequate NVMe free space.

## 2. Launch profiles

Source of truth: [scripts/launch.sh](../scripts/launch.sh) and [scripts/common.sh](../scripts/common.sh).

| Profile | Allocation | Target / spec | Default MoE cache / key settings |
|---|---:|---|---|
| 128k-iq2s-dflash2 | 131072 | Slim2 → Slim → IQ2_S, Q4_0 → Q8_0 DF2 | 2528 / 2432 / 1792 MiB; dynamic KV; draft max 7 |
| mtp-l2a | 131072 | Slim2, shared-Q4_0 MTP | 3072 MiB, 8K resident KV, 8K MTP context, draft max 3 |
| 256k-spill | 262144 | Slim2, Q4_0 DF2 | 2816 MiB, 16K resident KV, spill directory, draft max 7 |
| heretic-l2a | 131072 | Heretic-v2, Q4_0 DF2 | 2816 MiB, 16K resident KV, draft max 7 |
| 128k-dflash2 | 131072 | QUANT target, Q8_0 DF2 | 1280 MiB |
| 256k-iq2s-dflash2 | 262144 | IQ2_S, Q4_0/Q8_0 DF2 | 512 MiB |
| 256k-dflash2 / 256k-mtp / 256k | 262144 | QUANT target, DF2 / MTP / off | 256 / 320 MiB / layer placement |
| fast / balanced / quality | 16384 / 32768 / 65536 | QUANT target, MTP, q8_0 KV | 6 / 4 / 2 expert layers in VRAM |

The defaults are launch recipes, **not** the flags of every historical run. Example: archived MTP integrity runs use mc2560, resident 16K and draft max 2 instead of current defaults 3072/8K/3. Profile names cannot substitute for recorded commands.

```bash
scripts/launch.sh 128k-iq2s-dflash2
# alternatively:
scripts/launch.sh mtp-l2a
LLAMA_KV_SPILL_DIR="$QWEN4_ROOT/qsa-spill" scripts/launch.sh 256k-spill
```

Set the spill path to a real NVMe-backed filesystem when measuring NVMe; `/tmp` may be tmpfs. Use `IQ2S_MODEL`, `SLIM2_MODEL`, `HERETIC_MODEL`, `DFLASH2_MODEL` or `MTP_MODEL` as applicable to override local filenames. `MC_BASE` controls cache size on supported profiles. Additional CLI arguments are appended.

`DEV_MODE=1` uses a systemd user scope with memory limits and lower CPU priority. It is not a 2-GiB total-memory cap; measure actual anonymous RSS, cgroup usage and swap. Check `scripts/launch.sh` for the current cap selection.

Tail pruning is experimental, off unless enabled. Keep unpruned and pruned runs distinct. Set `LLAMA_MOE_TAIL_PRUNE=3` only for an explicitly labeled quality-gated experiment, not a default replacement.

## 3. Measurement

After starting a local server, run:

```bash
curl -fsS http://127.0.0.1:8080/health
mkdir -p benchmarks/local
python3 scripts/bench_api.py --print-schema
python3 scripts/bench_api.py --runs 5 --condition warm_weights \
  --max-tokens 2048 --hash-model --keep-samples \
  --json-out benchmarks/local/warm.json
python3 scripts/quality_check.py --no-thinking \
  --json-out benchmarks/local/quality.json
```

`bench_api.py` supports `cold_weights`, `warm_weights` and `warm_kv`. Do not pool them. For cold measurements provide all checkpoint paths with repeated `--model-file`; use cache-residency verification and avoid global drop-caches on shared systems. Record the server PID and exact model/draft/shard hashes for reproducibility. The warm-KV condition measures prefix reuse rather than fresh prefill.

### Occupancy and sustained TPS

```bash
python3 scripts/bench_p0_occupied.py --help
python3 scripts/bench_p0_occupied.py --domains rust_2k,code_edit,reasoning,tool_calling \
  --occupied-ctx 0,16384,32768,65536,131072 --trials 5 \
  --max-tokens 2048 --full-sha256 --no-cache-prompt \
  --traces-dir benchmarks/local/traces --out benchmarks/local/occupied.json
```

Use a configured context large enough for each requested occupied depth plus generation; run the above against a 256K spill server for the 128K point. For a continuous soak, use `--domains rust_2k --occupied-ctx 0 --trials 1 --max-tokens 32768 --ignore-eos --telemetry-interval 5 --telemetry-jsonl benchmarks/local/soak.jsonl`. Forced-length throughput is a stress test, not task correctness. For matched L2-A ablations use a managed server (`--launch-profile mtp-l2a --l2a-mode ab`) and record the flags; reproduce older results using the exact commands from the archived receipt.

`scripts/bench_occupied_context_sweep.py` is the historical machine-specific sweep with hard-coded paths and port 8091. Inspect and adapt paths before running; it writes the canonical sweep result, so preserve the original artifact and use a separate checkout/output location for new experiments. Do not overwrite the archived failed 192K run.

### Quality

```bash
python3 scripts/quality_check.py --print-schema
python3 scripts/quality_check.py --no-thinking --only needle \
  --needle-lengths 16384 32768 65536 131072 196608 \
  --needle-depths 0.1 0.5 0.9 --json-out benchmarks/local/needle.json
python3 scripts/bench_suite.py --help
python3 scripts/eval_lcb_v6.py --help
```

Keep exact task counts and correctness results; a one-problem smoke is not the complete LiveCodeBench. Before making quality-equivalence claims, compare matching unpruned checkpoints, sampling settings, references and held-out tasks.

## 4. Documentation figure

```bash
python3 scripts/gen_svgs.py
git diff -- docs/assets/occupied-context.svg
```

The chart uses the archived JSON sweep without hand-entered TPS labels. It retains the failed 192K row and does not invent a 256K point. No runtime code or benchmark artifacts need to change when regenerating it.
