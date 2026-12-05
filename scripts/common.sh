#!/usr/bin/env bash
# Shared paths. Override QWEN4_ROOT to install somewhere else:
#   QWEN4_ROOT=$HOME/qwen4 scripts/launch.sh fast
QWEN4_ROOT=${QWEN4_ROOT:-$HOME/qwen4}
MODELS=${MODELS:-$QWEN4_ROOT/models}
LLAMA_SRC=${LLAMA_SRC:-$QWEN4_ROOT/llama.cpp}
LLAMA_BUILD=${LLAMA_BUILD:-$LLAMA_SRC/build}
QUANT=${QUANT:-UD-IQ3_XXS}
MODEL=$MODELS/$QUANT/Qwen4-35B-A3B-$QUANT-00001-of-00002.gguf
ENGRAM=$MODELS/$QUANT/Qwen4-35B-A3B-$QUANT-00002-of-00002.gguf
LOGS=$QWEN4_ROOT/logs
mkdir -p "$LOGS" "$MODELS"
