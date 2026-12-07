#!/usr/bin/env bash
# Launch Qwen4-35B-A3B as an OpenAI-compatible API server on this laptop
# (RTX 3050 Laptop 6 GB SM 8.6, i5-12450HX, 20 GB RAM).
#
# Usage: launch.sh [fast|balanced|quality|128k-dflash2|128k-iq2s-dflash2|256k|256k-mtp|256k-dflash2|256k-iq2s-dflash2] [extra args...]
#
# fast     : 6 expert layers in VRAM, 16K context, q8_0 KV, MTP speculative decoding
# balanced : 4 expert layers in VRAM, 32K context, q8_0 KV, MTP speculative decoding
# quality  : 2 expert layers in VRAM, 64K context, q8_0 KV, MTP speculative decoding
# 256k     : 2 expert layers in VRAM, 256K context (262144), q4_0 KV (~5.58 GiB VRAM)
#
# Every flag below was checked against the vendored llama.cpp engine
# (engines/llama.cpp, see build.sh). See README.md for the measurements behind the choices.
set -euo pipefail
. "$(dirname "$0")/common.sh"
BIN=$LLAMA_BUILD/bin/llama-server
M=$MODEL
ensure_dirs
PROFILE=${1:-balanced}
shift || true

common=(
    -m "$M"
    --host 127.0.0.1 --port 8080
    # keep the model read-only memory mapped, engram rows read on demand from NVMe
    --load-mode mmap --lazy-mode on
    --flash-attn on
    -t 8 -tb 12           # 8 decode threads, 12 prefill threads (+13-26% pp)
    -np 1                 # one slot: the model needs all the RAM it can get
    -ub 128               # small ubatch: fewer distinct experts per step
    --jinja
    --alias qwen4
)

case "$PROFILE" in
  fast)
    common+=( -ngl 99 -ncmoe 34 -c 16384 -ctk q8_0 -ctv q8_0 --spec-type draft-mtp --spec-draft-n-max 2 ) ;;
  balanced)
    common+=( -ngl 99 -ncmoe 36 -c 32768 -ctk q8_0 -ctv q8_0 --spec-type draft-mtp --spec-draft-n-max 2 ) ;;
  quality)
    common+=( -ngl 99 -ncmoe 38 -c 65536 -ctk q8_0 -ctv q8_0 --spec-type draft-mtp --spec-draft-n-max 2 ) ;;
  128k-dflash2)
    DFLASH2_MODEL=${DFLASH2_MODEL:-$MODELS/DFlash2/dflash2-Qwen4-35B-A3B-Q8_0.gguf}
    common+=( -ngl 99 -ncmoe 40 -c 131072 -b 2048 -ub 512 -ctk q4_0 -ctv q4_0 --spec-type draft-dflash2 -md "$DFLASH2_MODEL" -ngld 99 -otd "selector_(predecessor|successor)\.weight=CPU" -ctkd q4_0 -ctvd q4_0 --spec-draft-n-ubatch 128 --spec-draft-p-min 0.80 --moe-cache-mib 1280 --no-warmup ) ;;
  128k-iq2s-dflash2)
    [ -f "$MODELS/GSQ-RCO-IQ2_S-Slim/Qwen4-35B-A3B-GSQ-RCO-IQ2_S-Slim-00001-of-00002.gguf" ] && IQ2S_DEF="$MODELS/GSQ-RCO-IQ2_S-Slim/Qwen4-35B-A3B-GSQ-RCO-IQ2_S-Slim-00001-of-00002.gguf" || IQ2S_DEF="$MODELS/GSQ-RCO-IQ2_S/Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00001-of-00002.gguf"
    M=${IQ2S_MODEL:-$IQ2S_DEF}
    common[1]="$M"
    [ -f "$MODELS/DFlash2/dflash2-Qwen4-35B-A3B-Q4_0.gguf" ] && DF2_DEF="$MODELS/DFlash2/dflash2-Qwen4-35B-A3B-Q4_0.gguf" || DF2_DEF="$MODELS/DFlash2/dflash2-Qwen4-35B-A3B-Q8_0.gguf"
    DFLASH2_MODEL=${DFLASH2_MODEL:-$DF2_DEF}
    export LLAMA_KV_DYNAMIC=${LLAMA_KV_DYNAMIC:-1}
    export LLAMA_ECOSPEC=${LLAMA_ECOSPEC:-1}
    export LLAMA_DFLASH2_VOCAB=${LLAMA_DFLASH2_VOCAB:-32768}
    export LLAMA_HYBRID_COPY=${LLAMA_HYBRID_COPY:-1}
    export GGML_CUDA_GRAPH_MULTI_KEY=${GGML_CUDA_GRAPH_MULTI_KEY:-1}
    [ "$M" = "$MODELS/GSQ-RCO-IQ2_S-Slim/Qwen4-35B-A3B-GSQ-RCO-IQ2_S-Slim-00001-of-00002.gguf" ] && MC_BASE=${MC_BASE:-2112} || MC_BASE=${MC_BASE:-1792}
    common+=( -ngl 99 -ncmoe 40 -c 131072 -b 2048 -ub 256 -ctk q4_0 -ctv q4_0 --spec-type draft-dflash2 -md "$DFLASH2_MODEL" -ngld 99 -otd "selector_(predecessor|successor)\.weight=CPU" -ctkd q4_0 -ctvd q4_0 --spec-draft-n-ubatch 32 --spec-draft-n-max 7 --spec-draft-p-min 0.00 --moe-cache-mib "$MC_BASE" --no-warmup ) ;;
  256k)
    common+=( -ngl 99 -ncmoe 38 -c 262144 -ctk q4_0 -ctv q4_0 --no-warmup ) ;;
  256k-mtp)
    common+=( -ngl 99 -ncmoe 41 -c 262144 -ctk q4_0 -ctv q4_0 --spec-type draft-mtp --spec-draft-n-max 2 -ctkd q4_0 -ctvd q4_0 --moe-cache-mib 320 --no-warmup ) ;;
  256k-dflash2)
    DFLASH2_MODEL=${DFLASH2_MODEL:-$MODELS/DFlash2/dflash2-Qwen4-35B-A3B-Q8_0.gguf}
    common+=( -ngl 99 -ncmoe 41 -c 262144 -ctk q4_0 -ctv q4_0 --spec-type draft-dflash2 -md "$DFLASH2_MODEL" -ngld 99 -otd "selector_(predecessor|successor)\.weight=CPU" -ctkd q4_0 -ctvd q4_0 --moe-cache-mib 256 --no-warmup ) ;;
  256k-iq2s-dflash2)
    M=${IQ2S_MODEL:-$MODELS/GSQ-RCO-IQ2_S/Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00001-of-00002.gguf}
    common[1]="$M"
    [ -f "$MODELS/DFlash2/dflash2-Qwen4-35B-A3B-Q4_0.gguf" ] && DF2_DEF="$MODELS/DFlash2/dflash2-Qwen4-35B-A3B-Q4_0.gguf" || DF2_DEF="$MODELS/DFlash2/dflash2-Qwen4-35B-A3B-Q8_0.gguf"
    DFLASH2_MODEL=${DFLASH2_MODEL:-$DF2_DEF}
    common+=( -ngl 99 -ncmoe 40 -c 262144 -ctk q4_0 -ctv q4_0 --spec-type draft-dflash2 -md "$DFLASH2_MODEL" -ngld 99 -otd "selector_(predecessor|successor)\.weight=CPU" -ctkd q4_0 -ctvd q4_0 --spec-draft-p-min 0.80 --moe-cache-mib 512 --no-warmup ) ;;
  *)
    echo "unknown profile: $PROFILE" >&2
    exit 1 ;;
esac

# Drop the engram from the page cache only when memory gets tight. Measured to
# hurt decode when it evicts the table aggressively, so it is off by default.
if [ "${GOVERNOR:-0}" = 1 ]; then
    # one governor at a time: a restart must not leak another daemon
    pkill -f cache-governor.py 2>/dev/null || true
    setsid nohup python3 "$(dirname "$0")/cache-governor.py" \
        "$ENGRAM" --interval 30 --min-avail-gib 3 > "$LOGS/governor.log" 2>&1 &
    echo $! > "$LOGS/governor.pid"
fi

# DEV_MODE=1: run inside a cgroup v2 scope (11G soft / 12G hard cap, nice 10)
# so mmap keeps ~13.4 GiB available for cargo/rustc while holding ~48.3 tok/s.
if [ "${DEV_MODE:-0}" = 1 ]; then
    exec systemd-run --user --scope -p MemoryHigh=11G -p MemoryMax=12G -p Nice=10 -- "$BIN" "${common[@]}" "$@"
fi
exec "$BIN" "${common[@]}" "$@"
