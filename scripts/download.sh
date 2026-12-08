#!/usr/bin/env bash
# Download Qwen4-35B-A3B-Cyber-GGUF (pinned revision) + DFlash2 drafter into $MODELS.
set -euo pipefail
. "$(dirname "$0")/common.sh"
ensure_dirs

REV=${REV:-2632aa1e9d49e6f005868d53ce26115cf102750d}
QUANT_NAME=${1:-Q4_K_M}   # Q4_K_M (primary) or IQ4_XS (fallback)
DEST="$MODELS/Cyber-$QUANT_NAME"
mkdir -p "$DEST" "$MODELS/DFlash2"

HF_XET_HIGH_PERFORMANCE=1 hf download sergiogmn/Qwen4-35B-A3B-Cyber-GGUF \
  "Qwen4-35B-A3B-Cyber-${QUANT_NAME}.gguf" SHA256SUMS \
  --revision "$REV" --local-dir "$DEST"

HF_XET_HIGH_PERFORMANCE=1 hf download foobarbif/Qwen4-35B-A3B-DFlash2-GGUF \
  dflash2-Qwen4-35B-A3B-Q8_0.gguf --local-dir "$MODELS/DFlash2"

echo "Verify SHA256:"
(cd "$DEST" && grep "Qwen4-35B-A3B-Cyber-${QUANT_NAME}.gguf" SHA256SUMS | sha256sum -c -)
