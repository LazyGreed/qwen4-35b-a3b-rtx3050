#!/usr/bin/env bash
# Shared paths for the RTX 3050 6GB (sm_86) Qwen4-35B-A3B-Cyber research harness.
_here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
[ -f "$_here/local.sh" ] && . "$_here/local.sh"
QWEN4_ROOT=${QWEN4_ROOT:-/nixcord/data/qwen4}
QWEN4_REPO=$(cd "$_here/.." && pwd)
MODELS=${MODELS:-$QWEN4_ROOT/models}
TINTERO_SRC=${TINTERO_SRC:-$QWEN4_REPO/engines/tintero}
TINTERO_BUILD=${TINTERO_BUILD:-$TINTERO_SRC/build}
QUANT=${QUANT:-Cyber-Q4_K_M}
MODEL=${MODEL:-$MODELS/$QUANT/Qwen4-35B-A3B-$QUANT.gguf}
LOGS=${LOGS:-$QWEN4_ROOT/logs}

ensure_dirs() { mkdir -p "$LOGS" "$MODELS"; }
