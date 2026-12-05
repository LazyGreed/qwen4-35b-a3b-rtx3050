#!/usr/bin/env bash
# Warm-state llama-bench measurement.
# The first llama-bench pass faults the expert pages into the page cache; the
# second pass is what a user actually experiences after warmup. Both passes are
# run for every config so the comparison is fair.
# Usage: sweep.sh <tag> [extra llama-bench args...]
set -u
ROOT=$HOME/qwen4
BIN=$ROOT/llama.cpp/build/bin/llama-bench
M=$ROOT/models/UD-IQ3_XXS/Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf
tag=$1; shift
common=(-m "$M" -lm mmap -lzm on -fa on -o md "$@")

warm=$ROOT/logs/warm-$tag.log
out=$ROOT/logs/sweep-$tag.log
"$BIN" "${common[@]}" -p 256 -n 128 -r 1 > "$warm" 2>&1
"$BIN" "${common[@]}" -p 512 -n 256 -r 2 > "$out" 2>&1
tr '\r' '\n' < "$out" | grep -vE "^\s*$|Loading model" \
    | grep -E "pp512|tg256|error|Error|failed|abort" \
    | sed -E 's/\| qwen4exp[^|]*\|[^|]*\|[^|]*\|[^|]*\| *([0-9]+) \|/ ncmoe=\1 |/' \
    | sed "s/^/[$tag] /"
