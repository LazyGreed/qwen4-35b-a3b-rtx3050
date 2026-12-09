#!/usr/bin/env bash
# Launch tintero OpenAI-compatible HTTP server for Qwen4-35B-A3B-Cyber-GGUF.
# Frozen contract: 131,072 context, 16,384 max generation.
# Profiles:
#   q4km-dflash2 (default) : Q4_K_M + DFlash2 Q4_0 + Q4 KV + elastic VMM
#   q4km-mtp               : Q4_K_M + native MTP + Q4 KV + elastic VMM
#   q4km-base              : Q4_K_M (no speculation) + Q4 KV + elastic VMM
#   iq4xs-dflash2          : IQ4_XS fallback + DFlash2 Q4_0 + Q4 KV + elastic VMM
set -euo pipefail
. "$(dirname "$0")/common.sh"
ensure_dirs

PROFILE=${1:-q4km-dflash2}
PORT=${PORT:-8080}
HOST=${HOST:-127.0.0.1}
CTX=${CTX:-131072}
TINTERO_BIN="$TINTERO_BUILD/tintero"
DF2_MODEL=${DFLASH2_MODEL:-$MODELS/DFlash2/dflash2-Qwen4-35B-A3B-Q8_0.gguf}

case "$PROFILE" in
  q4km-dflash2)
    M=${MODEL:-$MODELS/Cyber-Q4_K_M/Qwen4-35B-A3B-Cyber-Q4_K_M.gguf}
    DRAFT_ARGS=( --draft "$DF2_MODEL" )
    ;;
  q4km-mtp)
    M=${MODEL:-$MODELS/Cyber-Q4_K_M/Qwen4-35B-A3B-Cyber-Q4_K_M.gguf}
    DRAFT_ARGS=()
    export TINTERO_QWEN4_MTP=${TINTERO_QWEN4_MTP:-1}
    ;;
  q4km-base)
    M=${MODEL:-$MODELS/Cyber-Q4_K_M/Qwen4-35B-A3B-Cyber-Q4_K_M.gguf}
    DRAFT_ARGS=()
    export TINTERO_QWEN4_MTP=0
    ;;
  iq4xs-dflash2)
    M=${MODEL:-$MODELS/Cyber-IQ4_XS/Qwen4-35B-A3B-Cyber-IQ4_XS.gguf}
    DRAFT_ARGS=( --draft "$DF2_MODEL" )
    ;;
  *)
    echo "Unknown profile: $PROFILE (expected q4km-dflash2, q4km-mtp, q4km-base, iq4xs-dflash2)" >&2
    exit 1
    ;;
esac

export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
export TINTERO_QWEN4_KV=${TINTERO_QWEN4_KV:-q4_0}
export TINTERO_QWEN4_VRAM_RESERVE_MIB=${TINTERO_QWEN4_VRAM_RESERVE_MIB:-256}
export TINTERO_QWEN4_ELASTIC=${TINTERO_QWEN4_ELASTIC:-1}
export TINTERO_QWEN4_HIT_OVERLAP=${TINTERO_QWEN4_HIT_OVERLAP:-1}
export TINTERO_QWEN4_COOP_TIER=${TINTERO_QWEN4_COOP_TIER:-1}
export TINTERO_QWEN4_HOST_CACHE_MIB=${TINTERO_QWEN4_HOST_CACHE_MIB:-10240}
export TINTERO_QWEN4_PLE_HOST_MIB=${TINTERO_QWEN4_PLE_HOST_MIB:-0}
export TINTERO_QWEN4_HOST_EMBD=${TINTERO_QWEN4_HOST_EMBD:-1}
export TINTERO_QWEN4_DENSE_OPT=${TINTERO_QWEN4_DENSE_OPT:-1}
export TINTERO_QWEN4_KV_HOST=${TINTERO_QWEN4_KV_HOST:-1}
export TINTERO_QWEN4_COLD_CAP=${TINTERO_QWEN4_COLD_CAP:-4}
export TINTERO_QWEN4_DRAFT_N=${TINTERO_QWEN4_DRAFT_N:-3}
export TINTERO_QWEN4_BYPASS_VERIFY=${TINTERO_QWEN4_BYPASS_VERIFY:-0}

CFG=$(mktemp /tmp/tintero_cfg_XXXXXX.json)
python3 - "$CFG" "$TINTERO_BIN" "$M" "$CTX" "${DRAFT_ARGS[@]}" <<'PY'
import json, sys
cfg_path, exe, model, ctx, *draft_args = sys.argv[1:]
cfg = {
    "exe": exe,
    "cwd": "/home/k/Projects/Qwen4/engines/tintero",
    "gpu": 0,
    "backend": "cuda",
    "args": ["--model", model, "--ctx", str(ctx), "--serve"] + draft_args,
}
with open(cfg_path, "w") as f:
    json.dump(cfg, f, indent=2)
PY

cd "$TINTERO_SRC"
export PYTHONPATH="$TINTERO_SRC/serve:${PYTHONPATH:-}"
TOK=${TOK:-$MODELS/Cyber-Q4_K_M/tokenizer}
PYBIN=${PYBIN:-$QWEN4_REPO/.venv/bin/python}
exec "$PYBIN" -m serve.server --engine tintero --config "$CFG" --tokenizer "$TOK" --host "$HOST" --port "$PORT"
