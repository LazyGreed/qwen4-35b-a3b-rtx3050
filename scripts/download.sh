#!/usr/bin/env bash
# Download the Qwen4-35B-A3B GGUFs used here into $HOME/qwen4/models.
# The first file holds the model, the second one only the 20.5B-row engram table
# (kept on the SSD and read lazily). Requires the `hf` CLI (huggingface_hub).
set -euo pipefail
DEST=${DEST:-$HOME/qwen4/models}
QUANT=${QUANT:-UD-IQ3_XXS}
REPO=${REPO:-unsloth/Qwen4-35B-A3B-GGUF}

mkdir -p "$DEST"
# model + engram shards
HF_XET_HIGH_PERFORMANCE=1 hf download "$REPO" --include "$QUANT/*" --local-dir "$DEST"
# vision projector (only needed for image input)
HF_XET_HIGH_PERFORMANCE=1 hf download "$REPO" --include "mmproj-F16.gguf" --local-dir "$DEST"

ls -la "$DEST/$QUANT"
