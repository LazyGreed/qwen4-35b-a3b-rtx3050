#!/usr/bin/env bash
# Launch tintero OpenAI-compatible HTTP server for Qwen4-35B-A3B-Cyber-GGUF.
# Frozen contract: 131,072 context, 16,384 max generation.
# Profiles:
#   q4km-dflash2 (default) : Q4_K_M + DFlash2 Q8_0 + Q4 KV (host-mapped) + adaptive DFlash2 (1..7)
#   q4km-lossless          : Q4_K_M + DFlash2 Q8_0 + COLD_CAP=0 (100% unpruned k=8 baseline)
#   q4km-base              : Q4_K_M (no speculation) + Q4 KV
#   iq4xs-dflash2          : IQ4_XS fallback + DFlash2 Q8_0 + Q4 KV
set -euo pipefail
. "$(dirname "$0")/common.sh"
ensure_dirs

PROFILE=${1:-q4km-dflash2}
PORT=${PORT:-8080}
HOST=${HOST:-127.0.0.1}
CTX=${CTX:-131072}
TINTERO_BIN="$TINTERO_BUILD/tintero"
DF2_MODEL=${DFLASH2_MODEL:-$MODELS/DFlash2/dflash2-Qwen4-35B-A3B-Q8_0.gguf}
PM9A1_Q4KM="/home/k/.cache/qwen4/models/Cyber-Q4_K_M/Qwen4-35B-A3B-Cyber-Q4_K_M.gguf"
if [ -f "$PM9A1_Q4KM" ]; then
  DEFAULT_Q4KM="$PM9A1_Q4KM"
else
  DEFAULT_Q4KM="$MODELS/Cyber-Q4_K_M/Qwen4-35B-A3B-Cyber-Q4_K_M.gguf"
fi

case "$PROFILE" in
  q4km-dflash2)
    M=${MODEL:-$DEFAULT_Q4KM}
    DRAFT_ARGS=( --draft "$DF2_MODEL" )
    export TINTERO_QWEN4_COLD_CAP=${TINTERO_QWEN4_COLD_CAP:-4}
    export TINTERO_QWEN4_COLD_MID_CAP=${TINTERO_QWEN4_COLD_MID_CAP:-3}
    export TINTERO_QWEN4_COLD_MID_START=${TINTERO_QWEN4_COLD_MID_START:-6}
    export TINTERO_QWEN4_COLD_MID_END=${TINTERO_QWEN4_COLD_MID_END:-34}
    export TINTERO_QWEN4_KV_GPU_LAYERS=${TINTERO_QWEN4_KV_GPU_LAYERS:-4}
    ;;
  q4km-lossless)
    M=${MODEL:-$DEFAULT_Q4KM}
    DRAFT_ARGS=( --draft "$DF2_MODEL" )
    export TINTERO_QWEN4_COLD_CAP=0
    export TINTERO_QWEN4_COLD_MID_CAP=0
    export TINTERO_QWEN4_KV_GPU_LAYERS=${TINTERO_QWEN4_KV_GPU_LAYERS:-4}
    export TINTERO_QWEN4_CPU_MOE=${TINTERO_QWEN4_CPU_MOE:-1}
    export TINTERO_QWEN4_CPU_SPLIT_PCT=${TINTERO_QWEN4_CPU_SPLIT_PCT:-70}
    export TINTERO_QWEN4_CPU_DISK_SPLIT_PCT=${TINTERO_QWEN4_CPU_DISK_SPLIT_PCT:-85}
    ;;
  q4km-base)
    M=${MODEL:-$DEFAULT_Q4KM}
    DRAFT_ARGS=()
    export TINTERO_QWEN4_MTP=0
    export TINTERO_QWEN4_COLD_CAP=${TINTERO_QWEN4_COLD_CAP:-0}
    ;;
  iq4xs-dflash2)
    M=${MODEL:-$MODELS/Cyber-IQ4_XS/Qwen4-35B-A3B-Cyber-IQ4_XS.gguf}
    DRAFT_ARGS=( --draft "$DF2_MODEL" )
    export TINTERO_QWEN4_COLD_CAP=${TINTERO_QWEN4_COLD_CAP:-4}
    export TINTERO_QWEN4_COLD_MID_CAP=${TINTERO_QWEN4_COLD_MID_CAP:-3}
    export TINTERO_QWEN4_COLD_MID_START=${TINTERO_QWEN4_COLD_MID_START:-6}
    export TINTERO_QWEN4_COLD_MID_END=${TINTERO_QWEN4_COLD_MID_END:-34}
    export TINTERO_QWEN4_KV_GPU_LAYERS=${TINTERO_QWEN4_KV_GPU_LAYERS:-4}
    ;;
  *)
    echo "Unknown profile: $PROFILE (expected q4km-dflash2, q4km-lossless, q4km-base, iq4xs-dflash2)" >&2
    exit 1
    ;;
esac

if [ ! -x "$TINTERO_BIN" ]; then
  echo "ERROR: tintero binary not found at $TINTERO_BIN (build with cmake --build $TINTERO_BUILD -j)" >&2
  exit 1
fi
if [ ! -f "$M" ]; then
  echo "ERROR: model GGUF not found: $M" >&2
  if [ "$PROFILE" = "iq4xs-dflash2" ]; then
    echo "Download IQ4_XS fallback from https://huggingface.co/sergiogmn/Qwen4-35B-A3B-Cyber-GGUF (rev 2632aa1e9d49e6f005868d53ce26115cf102750d)" >&2
  fi
  exit 1
fi
if [ "${#DRAFT_ARGS[@]}" -gt 0 ] && [ ! -f "$DF2_MODEL" ]; then
  echo "ERROR: DFlash2 drafter GGUF not found: $DF2_MODEL" >&2
  exit 1
fi

# Portable tokenizer resolution: prefer explicit TOK, else model-adjacent tokenizer/, else Q4_K_M tokenizer/
TOK_CANDIDATE="$(dirname "$M")/tokenizer"
if [ -n "${TOK:-}" ] && [ -d "$TOK" ]; then
  TOK_DIR="$TOK"
elif [ -f "$TOK_CANDIDATE/tokenizer.json" ]; then
  TOK_DIR="$TOK_CANDIDATE"
elif [ -f "$MODELS/Cyber-Q4_K_M/tokenizer/tokenizer.json" ]; then
  TOK_DIR="$MODELS/Cyber-Q4_K_M/tokenizer"
else
  echo "ERROR: tokenizer.json not found in $TOK_CANDIDATE or $MODELS/Cyber-Q4_K_M/tokenizer" >&2
  exit 1
fi

export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
export TINTERO_QWEN4_KV=${TINTERO_QWEN4_KV:-q4_0}
export TINTERO_QWEN4_VRAM_RESERVE_MIB=${TINTERO_QWEN4_VRAM_RESERVE_MIB:-256}
export TINTERO_QWEN4_ELASTIC=${TINTERO_QWEN4_ELASTIC:-1}
export TINTERO_QWEN4_HIT_OVERLAP=${TINTERO_QWEN4_HIT_OVERLAP:-1}
export TINTERO_QWEN4_COOP_TIER=${TINTERO_QWEN4_COOP_TIER:-1}
export TINTERO_QWEN4_HOST_CACHE_MIB=${TINTERO_QWEN4_HOST_CACHE_MIB:-8192}
export TINTERO_QWEN4_PLE_HOST_MIB=${TINTERO_QWEN4_PLE_HOST_MIB:-0}
export TINTERO_QWEN4_HOST_EMBD=${TINTERO_QWEN4_HOST_EMBD:-1}
export TINTERO_QWEN4_DENSE_OPT=${TINTERO_QWEN4_DENSE_OPT:-1}
export TINTERO_QWEN4_KV_HOST=${TINTERO_QWEN4_KV_HOST:-1}
export TINTERO_QWEN4_ADAPTIVE_DRAFT=${TINTERO_QWEN4_ADAPTIVE_DRAFT:-1}
export TINTERO_QWEN4_BYPASS_VERIFY=${TINTERO_QWEN4_BYPASS_VERIFY:-0}
export TINTERO_QWEN4_PROTECT_AHEAD=${TINTERO_QWEN4_PROTECT_AHEAD:-8}
export TINTERO_QWEN4_PREFIX=${TINTERO_QWEN4_PREFIX:-0}
export TINTERO_QWEN4_COST_DRAFT=${TINTERO_QWEN4_COST_DRAFT:-1}
export TINTERO_QWEN4_COPY_DRAFT=${TINTERO_QWEN4_COPY_DRAFT:-1}

CFG=$(mktemp /tmp/tintero_cfg_XXXXXX.json)
python3 - "$CFG" "$TINTERO_BIN" "$TINTERO_SRC" "$M" "$CTX" "${DRAFT_ARGS[@]}" <<'PY'
import json, os, sys
from pathlib import Path
cfg_path, exe, cwd, model, ctx, *draft_args = sys.argv[1:]
cfg = {
    "exe": exe,
    "cwd": cwd,
    "gpu": 0,
    "backend": "cuda",
    "model_name": os.environ.get("MODEL_NAME") or Path(model).stem,
    "args": ["--model", model, "--ctx", str(ctx), "--serve"] + draft_args,
}
with open(cfg_path, "w") as f:
    json.dump(cfg, f, indent=2)
PY

cd "$TINTERO_SRC"
export PYTHONPATH="$TINTERO_SRC/serve:${PYTHONPATH:-}"
PYBIN=${PYBIN:-$QWEN4_REPO/.venv/bin/python}
exec "$PYBIN" -m serve.server --engine tintero --config "$CFG" --tokenizer "$TOK_DIR" --host "$HOST" --port "$PORT"
