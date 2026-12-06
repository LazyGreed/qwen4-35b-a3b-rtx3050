#!/usr/bin/env bash
# Launch Qwen4-35B-A3B as an OpenAI-compatible API server on this laptop.
#
# Usage: launch.sh [fast|balanced|quality] [extra llama-server args...]
#
# fast     : 7 expert layers in VRAM, 16K context, MTP speculative decoding
# balanced : 5 expert layers in VRAM, 32K context, MTP speculative decoding
# quality  : 3 expert layers in VRAM, 64K context, MTP speculative decoding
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
    -t 8 -tb 8            # 4 P-cores + 4 E-cores, 8 threads beats 12
    -np 1                 # one slot: the model needs all the RAM it can get
    -ctk q8_0 -ctv q8_0    # quantized KV, requires flash attention
    -ub 128               # small ubatch: fewer distinct experts per step
    --jinja
    --alias qwen4
)

case "$PROFILE" in
  fast)
    common+=( -ngl 99 -ncmoe 34 -c 16384 --spec-type draft-mtp --spec-draft-n-max 2 ) ;;
  balanced)
    common+=( -ngl 99 -ncmoe 36 -c 32768 --spec-type draft-mtp --spec-draft-n-max 2 ) ;;
  quality)
    common+=( -ngl 99 -ncmoe 38 -c 65536 --spec-type draft-mtp --spec-draft-n-max 2 ) ;;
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

exec "$BIN" "${common[@]}" "$@"
