#!/usr/bin/env bash
# Build llama.cpp for this laptop: RTX 3050 Laptop (Ampere SM 8.6), CUDA 13.5.
# CachyOS / Arch: pacman -S --needed base-devel cmake ninja cuda
set -euo pipefail
. "$(dirname "$0")/common.sh"
SRC=${SRC:-$LLAMA_SRC}
BUILD=${BUILD:-$LLAMA_BUILD}
# Commit all numbers in README.md were measured with (build b13005).
PIN=${PIN:-0a069810e}

if [ ! -d "$SRC/.git" ]; then
    git clone https://github.com/ggml-org/llama.cpp.git "$SRC"
fi
cd "$SRC"
git fetch origin
git checkout "$PIN"   # set PIN=master to track the latest build

cmake -B "$BUILD" -G Ninja \
    -DCMAKE_BUILD_TYPE=Release \
    -DGGML_CUDA=ON \
    -DCMAKE_CUDA_ARCHITECTURES=86 \
    -DLLAMA_CURL=ON \
    -DGGML_NATIVE=ON
# nvcc is memory hungry; 10 parallel jobs can OOM on a 20 GB machine
JOBS=${JOBS:-8}
cmake --build "$BUILD" -j "$JOBS"

"$BUILD/bin/llama-server" --version
