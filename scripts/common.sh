#!/usr/bin/env bash
# Shared paths. Install location, override with QWEN4_ROOT:
#   QWEN4_ROOT=/mnt/data/qwen4 scripts/launch.sh fast
# scripts/local.sh (gitignored) may set it for one machine.
_here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
[ -f "$_here/local.sh" ] && . "$_here/local.sh"
QWEN4_ROOT=${QWEN4_ROOT:-$HOME/qwen4}
MODELS=${MODELS:-$QWEN4_ROOT/models}
LLAMA_SRC=${LLAMA_SRC:-$QWEN4_ROOT/llama.cpp}
LLAMA_BUILD=${LLAMA_BUILD:-$LLAMA_SRC/build}
QUANT=${QUANT:-UD-IQ3_XXS}
MODEL=$MODELS/$QUANT/Qwen4-35B-A3B-$QUANT-00001-of-00002.gguf
ENGRAM=$MODELS/$QUANT/Qwen4-35B-A3B-$QUANT-00002-of-00002.gguf
LOGS=$QWEN4_ROOT/logs

# scripts that write call this; sourcing the file stays side-effect free
ensure_dirs() { mkdir -p "$LOGS" "$MODELS"; }
