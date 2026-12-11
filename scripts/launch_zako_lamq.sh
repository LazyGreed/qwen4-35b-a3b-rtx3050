#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MODEL_DIR="${MODEL_DIR:-/home/k/.cache/qwen4/models/Cyber-Q4_K_M}"
LAMQ_DIR="${LAMQ_DIR:-/home/k/.cache/qwen4/models/LookAtMyQuant-5.3-13.5GB}"
ENGINE_BIN="${ENGINE_BIN:-$REPO_ROOT/engines/zako/zako}"
SERVE_PY="${SERVE_PY:-$REPO_ROOT/engines/zako/tools/serve_zako.py}"
PYTHON_BIN="${PYTHON_BIN:-$REPO_ROOT/.venv-lamq/bin/python}"
[ -x "$PYTHON_BIN" ] || PYTHON_BIN="python3"
PORT="${PORT:-8080}"
MAX_SEQ="${MAX_SEQ:-131072}"
KV_MODE="${KV_MODE:-int8}"
MODE="${MODE:-hybrid}"
ROUTER_MODE="${ROUTER_MODE:-stock}"
REASONING_EFFORT="${REASONING_EFFORT:-high}"
SAMPLING_PRESET="${SAMPLING_PRESET:-qwen4}"

# Hard hardware caps for RTX 3050 6GB + i5-12450HX
export BW_CPU_THREADS="${BW_CPU_THREADS:-8}"
export BW_RAM_CAP_MB="${BW_RAM_CAP_MB:-9700}"
export BW_VRAM_CAP_MB="${BW_VRAM_CAP_MB:-5050}"
export BW_GPU_COLD_PCT="${BW_GPU_COLD_PCT:-100}"

exec "$PYTHON_BIN" "$SERVE_PY" \
  --host 127.0.0.1 \
  --port "$PORT" \
  --engine "$ENGINE_BIN" \
  --model "$MODEL_DIR/cyber_q4km.q4iq" \
  --ple-gguf "$MODEL_DIR/Qwen4-35B-A3B-Cyber-Q4_K_M.gguf" \
  --dflash "$MODEL_DIR/dflash2_q4.q4iq" \
  --lamq-experts "$LAMQ_DIR/lamq_experts.bin" \
  --lamq-meta "$LAMQ_DIR/lamq_meta.bin" \
  --router-mode "$ROUTER_MODE" \
  --tokenizer "$MODEL_DIR/tokenizer" \
  --max-seq "$MAX_SEQ" \
  --kv "$KV_MODE" \
  --mode "$MODE" \
  --reasoning-effort "$REASONING_EFFORT" \
  --sampling-preset "$SAMPLING_PRESET" \
  "$@"
