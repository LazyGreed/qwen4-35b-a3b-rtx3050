#!/usr/bin/env bash
# Start llama-server with a given config and wait until it answers.
# Usage: serve.sh <tag> [llama-server args...]
set -u
ROOT=$HOME/qwen4
BIN=$ROOT/llama.cpp/build/bin/llama-server
M=$ROOT/models/UD-IQ3_XXS/Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf
tag=$1; shift
log=$ROOT/logs/server-$tag.log
pidfile=$ROOT/logs/server-$tag.pid

# one server at a time on this machine
pkill -x llama-server 2>/dev/null
for _ in $(seq 1 30); do
    pgrep -x llama-server > /dev/null || break
    sleep 1
done

setsid nohup "$BIN" -m "$M" --host 127.0.0.1 --port 8080 \
    -lm mmap -lzm on -fa on --jinja \
    "$@" > "$log" 2>&1 < /dev/null &
echo $! > "$pidfile"
sleep 2
pid=$(pgrep -n -f "$BIN")
[ -n "$pid" ] && echo "$pid" > "$pidfile"

for i in $(seq 1 900); do
    if curl -sf http://127.0.0.1:8080/health > /dev/null; then
        echo "server ready after ${i}s (pid $(cat "$pidfile"))"
        exit 0
    fi
    if ! kill -0 "$(cat "$pidfile")" 2>/dev/null; then
        echo "server died; last log lines:" >&2
        tr '\r' '\n' < "$log" | grep -iE "error|fail" | tail -10 >&2
        exit 1
    fi
    sleep 1
done
echo "server did not become ready" >&2
exit 1
