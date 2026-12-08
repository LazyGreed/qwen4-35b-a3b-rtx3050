#!/usr/bin/env bash
# Build the vendored llama.cpp engine for this laptop: RTX 3050 Laptop (Ampere SM 8.6), CUDA 13.5.
# CachyOS / Arch: pacman -S --needed base-devel cmake ninja cuda
set -euo pipefail
. "$(dirname "$0")/common.sh"
SRC=${SRC:-$LLAMA_SRC}
BUILD=${BUILD:-$LLAMA_BUILD}
require_vendored_llama "$SRC"
cd "$SRC"

cmake_args=(
    -B "$BUILD" -G Ninja
    -DCMAKE_BUILD_TYPE=Release
    -DGGML_CUDA=ON
    -DCMAKE_CUDA_ARCHITECTURES=86
    -DLLAMA_CURL=ON
    -DGGML_NATIVE=ON
    -DLLAMA_BUILD_TESTS=OFF
    -DLLAMA_BUILD_EXAMPLES=OFF
    -DLLAMA_BUILD_APP=OFF
    -DLLAMA_BUILD_HTML=OFF
)
# nvcc is memory hungry; 10 parallel jobs can OOM on a 20 GB machine
JOBS=${JOBS:-8}

if [ "${DRYRUN:-0}" = 1 ]; then
    echo "SRC   $SRC"
    echo "BUILD $BUILD"
    echo "cmake ${cmake_args[*]}"
    echo "cmake --build $BUILD -j $JOBS"
    echo "$BUILD/bin/llama-server --version"
    exit 0
fi

cmake "${cmake_args[@]}"
cmake --build "$BUILD" -j "$JOBS"

"$BUILD/bin/llama-server" --version
