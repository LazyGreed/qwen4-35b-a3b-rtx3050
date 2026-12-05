#!/usr/bin/env bash
# Download the Qwen4-35B-A3B GGUFs into $QWEN4_ROOT/models (default $HOME/qwen4/models).
# The first file holds the model, the second one only the 20.5B-row engram table
# (kept on the SSD and read lazily). Requires the `hf` CLI (huggingface_hub).
set -euo pipefail
. "$(dirname "$0")/common.sh"
DEST=${DEST:-$MODELS}
QUANT=${QUANT:-UD-IQ3_XXS}
REPO=${REPO:-unsloth/Qwen4-35B-A3B-GGUF}

ensure_dirs
mkdir -p "$DEST"
# model + engram shards
HF_XET_HIGH_PERFORMANCE=1 hf download "$REPO" --include "$QUANT/*" --local-dir "$DEST"
# vision projector, only for image input: WITH_MMPROJ=1
if [ "${WITH_MMPROJ:-0}" = 1 ]; then
    HF_XET_HIGH_PERFORMANCE=1 hf download "$REPO" --include "mmproj-F16.gguf" --local-dir "$DEST"
fi

ls -la "$DEST/$QUANT"
