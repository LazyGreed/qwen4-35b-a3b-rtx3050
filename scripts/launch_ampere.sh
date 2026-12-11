#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MODEL_DIR="${MODEL_DIR:-/home/k/.cache/qwen4/models/Cyber-Q4_K_M}"
ENGINE_BIN="${ENGINE_BIN:-$REPO_ROOT/engines/ampere_q4km/ampere_q4km}"
SERVE_PY="${SERVE_PY:-$REPO_ROOT/engines/ampere_q4km/tools/serve_q4km.py}"
PYTHON_BIN="${PYTHON_BIN:-$REPO_ROOT/.venv-lamq/bin/python}"
PORT="${PORT:-8080}"
MAX_SEQ="${MAX_SEQ:-131072}"
KV_MODE="${KV_MODE:-int4}"
MODE="${MODE:-dflash2}"

# Frozen hard hardware caps for RTX 3050 6GB + i5-12450HX
export BW_CPU_THREADS="${BW_CPU_THREADS:-8}"
export BW_RAM_CAP_MB="${BW_RAM_CAP_MB:-8800}"
export BW_VRAM_CAP_MB="${BW_VRAM_CAP_MB:-5000}"
export BW_GPU_COLD_PCT="${BW_GPU_COLD_PCT:-0}"

exec "$PYTHON_BIN" "$SERVE_PY" \
  --host 127.0.0.1 \
  --port "$PORT" \
  --engine "$ENGINE_BIN" \
  --model "$MODEL_DIR/cyber_q4km.q4iq" \
  --ple-gguf "$MODEL_DIR/Qwen4-35B-A3B-Cyber-Q4_K_M.gguf" \
  --dflash "$MODEL_DIR/dflash2_q4.q4iq" \
  --expert-profile "$REPO_ROOT/engines/ampere_q4km/profiles/cyber_q4km_q4ep.bin" \
  --tokenizer "$MODEL_DIR/tokenizer" \
  --max-seq "$MAX_SEQ" \
  --kv "$KV_MODE" \
  --mode "$MODE" \
  "$@"
