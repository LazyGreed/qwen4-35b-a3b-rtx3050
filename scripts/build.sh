#!/usr/bin/env bash
# Build the stripped native Qwen4 CUDA engine (engines/tintero) for RTX 3050 Laptop (sm_86) + i5-12450HX (AVX2/AVX-VNNI).
set -euo pipefail
. "$(dirname "$0")/common.sh"
SRC=${SRC:-$TINTERO_SRC}
BUILD=${BUILD:-$TINTERO_BUILD}
export PATH="/opt/cuda/bin:$PATH"
JOBS=${JOBS:-8}

cd "$SRC"
cmake -B "$BUILD" -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build "$BUILD" --target tintero -j "$JOBS"
ls -lh "$BUILD/tintero"
