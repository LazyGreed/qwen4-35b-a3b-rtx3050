#!/usr/bin/env bash
# KV cache format comparison: one variable, everything else fixed.
# For each format it records what the cache actually costs (the server's own
# allocation report at CTX, plus the VRAM it holds once loaded) and how fast
# the same workload runs (llama-bench, after a warm-up pass so the comparison
# is not measuring page faults).
# Usage: kv_sweep.sh [f16 q8_0 q4_0 ...]
set -u
. "$(dirname "$0")/common.sh"
REPO=$(cd "$(dirname "$0")/.." && pwd)
BIN=$LLAMA_BUILD/bin/llama-bench
SERVER=$LLAMA_BUILD/bin/llama-server
M=$MODEL
ensure_dirs
CTX=${CTX:-32768}     # the balanced profile's context
NCMOE=${NCMOE:-36}    # and its placement
UB=${UB:-128}
THREADS=${THREADS:-8}
formats=${*:-"f16 q8_0 q4_0"}

for kv in $formats; do
    alloc=$LOGS/kv-$kv-alloc.log
    : > "$alloc"
    # 1. the allocation: the server's own report, and the VRAM it holds once up
    "$SERVER" -m "$M" -c "$CTX" -ngl 99 -ncmoe "$NCMOE" -ub "$UB" -t "$THREADS" \
        -fa on -ctk "$kv" -ctv "$kv" --port 18099 --no-webui -v > "$alloc" 2>&1 &
    pid=$!
    for _ in $(seq 1 240); do
        grep -q "listening on" "$alloc" && break
        kill -0 "$pid" 2>/dev/null || break
        sleep 1
    done
    vram=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader 2>/dev/null)
    kill "$pid" 2>/dev/null; wait "$pid" 2>/dev/null
    echo "== $kv allocation (ctx $CTX, vram used while loaded: ${vram:-unknown}) =="
    grep -E "KV buffer size|creating indexer KV cache" "$alloc" | head -6 || true
    grep -qE "listening on" "$alloc" || echo "  !! the server did not come up, see $alloc"

    # 2. the speed, same workload for every format
    "$BIN" -m "$M" -lm mmap -lzm on -fa on -ctk "$kv" -ctv "$kv" \
        -ngl 99 -ncmoe "$NCMOE" -ub "$UB" -t "$THREADS" \
        -p 256 -n 32 -r 1 > "$LOGS/warm-kv-$kv.log" 2>&1
    "$BIN" -m "$M" -lm mmap -lzm on -fa on -ctk "$kv" -ctv "$kv" \
        -ngl 99 -ncmoe "$NCMOE" -ub "$UB" -t "$THREADS" \
        -p 4096 -n 64 -r 3 -o md > "$LOGS/sweep-kv-$kv.log" 2>&1
    cp "$LOGS/sweep-kv-$kv.log" "$REPO/benchmarks/sweeps/sweep-kv-$kv.log"
    echo "== $kv speed =="
    tr '\r' '\n' < "$LOGS/sweep-kv-$kv.log" \
        | grep -E "pp4096|tg64|error|Error|failed|abort" \
        | sed -E 's/^\| qwen4exp[^|]*\|[^|]*\|[^|]*\|[^|]*\|/|/' | sed "s/^/[$kv] /"
done
