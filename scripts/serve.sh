#!/usr/bin/env bash
# Start llama-server with a given config and wait until it answers.
# Usage: serve.sh <tag> [llama-server args...]
set -euo pipefail
. "$(dirname "$0")/common.sh"
BIN=$LLAMA_BUILD/bin/llama-server
M=$MODEL
ensure_dirs
tag=$1; shift
log=$LOGS/server-$tag.log
pidfile=$LOGS/server-$tag.pid

# one server at a time on this machine
pkill -x llama-server 2>/dev/null || true
for _ in $(seq 1 30); do
    pgrep -x llama-server > /dev/null || break
    sleep 1
done

setsid nohup "$BIN" -m "$M" --host 127.0.0.1 --port 8080 \
    -lm mmap -lzm on -fa on --jinja \
    "$@" > "$log" 2>&1 < /dev/null &
echo $! > "$pidfile"
# setsid forks, so $! is not the server: wait for the one llama-server we just
# started (all others were killed above) instead of guessing with pgrep -f
for _ in $(seq 1 30); do
    pid=$(pgrep -x llama-server | head -1) && break
    sleep 1
done
[ -n "${pid:-}" ] && echo "$pid" > "$pidfile"

for i in $(seq 1 900); do
    if curl -sf http://127.0.0.1:8080/health > /dev/null; then
        echo "server ready after ${i}s (pid $(cat "$pidfile"))"
        exit 0
    fi
    if [ -s "$pidfile" ] && ! kill -0 "$(cat "$pidfile")" 2>/dev/null; then
        echo "server died; last log lines:" >&2
        tr '\r' '\n' < "$log" | grep -iE "error|fail" | tail -10 >&2
        exit 1
    fi
    sleep 1
done
echo "server did not become ready" >&2
exit 1
