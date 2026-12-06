#!/usr/bin/env bash
# One-shot setup for a machine with the same configuration:
# RTX 3050 Laptop (6 GB, SM 8.6), i5-12450HX class CPU, >= 20 GB RAM, NVMe.
#
#   git clone <this repo> qwen4 && cd qwen4 && scripts/install.sh
#
# Steps: check the machine, build the vendored llama.cpp, download the model, smoke-test the
# API. Everything lands in $QWEN4_ROOT (default $HOME/qwen4).
# Re-running is safe: each step is skipped when already done.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
. "$here/common.sh"

ensure_dirs
echo "== machine =="
miss=0
for c in nvidia-smi nvcc cmake ninja python3 curl git hf; do
    if command -v "$c" >/dev/null; then echo "  ok   $c"; else echo "  MISS $c"; miss=1; fi
done
if command -v nvidia-smi >/dev/null; then
    nvidia-smi --query-gpu=name,memory.total,compute_cap --format=csv,noheader || true
fi
nproc | sed 's/^/  cpus /'
awk '/MemTotal/ {printf "  ram  %.1f GiB\n", $2/1048576}' /proc/meminfo
if [ $miss -eq 1 ]; then
    echo "Install the missing tools first (CachyOS/Arch: pacman -S --needed base-devel cmake ninja cuda curl git python-huggingface-hub)" >&2
    exit 1
fi
free_gib=$(df -BG --output=avail "$QWEN4_ROOT" | tail -1 | tr -dc '0-9')
if [ "${free_gib:-0}" -lt 40 ]; then
    echo "  WARN only ${free_gib} GiB free at $QWEN4_ROOT, the model needs ~27 GiB" >&2
fi

echo "== build vendored llama.cpp =="
if [ -x "$LLAMA_BUILD/bin/llama-server" ]; then
    "$LLAMA_BUILD/bin/llama-server" --version | head -1 | sed 's/^/  /'
else
    "$here/build.sh"
fi

echo "== model =="
if [ -f "$MODEL" ] && [ -f "$ENGRAM" ]; then
    du -sh "$MODELS/$QUANT" | sed 's/^/  /'
else
    "$here/download.sh"
fi

echo "== smoke test =="
port=${SMOKE_PORT:-18099}
if curl -sf -m 2 "http://127.0.0.1:$port/health" >/dev/null; then
    echo "  something already answers on port $port, refusing to benchmark it" >&2
    exit 1
fi
"$here/launch.sh" fast -c 4096 --port "$port" > "$LOGS/install-smoke.log" 2>&1 &
srv=$!
trap 'kill "$srv" 2>/dev/null || true' EXIT
for _ in $(seq 1 600); do
    if curl -sf -m 2 "http://127.0.0.1:$port/health" >/dev/null; then
        echo "  API healthy on http://127.0.0.1:$port/v1"
        curl -s -m 120 "http://127.0.0.1:$port/v1/chat/completions" \
            -H 'Content-Type: application/json' \
            -d '{"model":"qwen4","messages":[{"role":"user","content":"Reply with the single word ok."}],"max_tokens":8,"chat_template_kwargs":{"enable_thinking":false}}' \
            | python3 -c 'import json,sys; print("  reply:", json.load(sys.stdin)["choices"][0]["message"]["content"].strip()[:80])'
        echo "done. start it with: scripts/launch.sh balanced"
        exit 0
    fi
    kill -0 "$srv" 2>/dev/null || { echo "server died, see $LOGS/install-smoke.log" >&2; exit 1; }
    sleep 1
done
echo "server did not become ready, see $LOGS/install-smoke.log" >&2
exit 1
