#!/usr/bin/env bash
# Launch Qwen4-35B-A3B as an OpenAI-compatible API server on this laptop
# (RTX 3050 Laptop 6 GB SM 8.6, i5-12450HX, 20 GB RAM).
#
# Usage: launch.sh [fast|balanced|quality|128k-dflash2|128k-iq2s-dflash2|mtp-l2a|256k-spill|heretic-l2a|256k|256k-mtp|256k-dflash2|256k-iq2s-dflash2] [extra args...]
#
# fast        : 6 expert layers in VRAM, 16K context, q8_0 KV, MTP speculative decoding
# balanced    : 4 expert layers in VRAM, 32K context, q8_0 KV, MTP speculative decoding
# quality     : 2 expert layers in VRAM, 64K context, q8_0 KV, MTP speculative decoding
# mtp-l2a     : Slim2 + MTP shared-Q4_0, 128K ctx, 16K resident KV, L2-A Lightcone-MoE, mc2816
# 256k-spill  : Slim2 + DFlash2 Q4_0, 256K ctx, 16K resident KV + NVMe spill, L2-A, mc2816
# heretic-l2a : Heretic-v2 IQ2_S + DFlash2 Q4_0, 128K ctx, 16K resident KV, L2-A, mc2816
# 256k        : 2 expert layers in VRAM, 256K context (262144), q4_0 KV (~5.58 GiB VRAM)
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

SLIM2_MOE_WEIGHTS="2.260,1.095,1.339,0.705,1.085,1.001,0.537,0.783,0.787,0.856,0.843,0.877,0.914,0.906,1.204,0.800,0.997,0.839,1.871,0.500,0.772,0.843,0.892,1.015,0.581,0.750,1.295,0.556,0.810,0.788,0.780,0.902,0.748,1.101,0.983,0.769,1.217,0.864,1.676,1.259,1.000"
HERETIC_V2_MOE_WEIGHTS="1.949,0.989,1.158,0.843,0.933,0.839,0.573,0.697,0.899,0.826,0.723,0.710,0.876,0.874,1.370,0.694,0.883,0.897,1.295,0.544,0.827,0.893,0.912,0.933,0.642,0.895,1.300,0.655,0.906,0.886,0.922,0.839,1.085,1.340,1.002,1.180,1.434,0.990,1.898,1.892,1.000"

common=(
    -m "$M"
    --host 127.0.0.1 --port 8080
    # keep the model read-only memory mapped, engram rows read on demand from NVMe
    --load-mode mmap --lazy-mode on
    --flash-attn on
    -t 8 -tb 12           # 8 decode threads, 12 prefill threads (+13-26% pp)
    -np 1                 # one slot: the model needs all the RAM it can get
    -ub 128               # small ubatch: fewer distinct experts per step
    --jinja
    --alias qwen4
)

case "$PROFILE" in
  fast)
    common+=( -ngl 99 -ncmoe 34 -c 16384 -ctk q8_0 -ctv q8_0 --spec-type draft-mtp --spec-draft-n-max 2 ) ;;
  balanced)
    common+=( -ngl 99 -ncmoe 36 -c 32768 -ctk q8_0 -ctv q8_0 --spec-type draft-mtp --spec-draft-n-max 2 ) ;;
  quality)
    common+=( -ngl 99 -ncmoe 38 -c 65536 -ctk q8_0 -ctv q8_0 --spec-type draft-mtp --spec-draft-n-max 2 ) ;;
  128k-dflash2)
    DFLASH2_MODEL=${DFLASH2_MODEL:-$MODELS/DFlash2/dflash2-Qwen4-35B-A3B-Q8_0.gguf}
    common+=( -ngl 99 -ncmoe 40 -c 131072 -b 2048 -ub 512 -ctk q4_0 -ctv q4_0 --spec-type draft-dflash2 -md "$DFLASH2_MODEL" -ngld 99 -otd "selector_(predecessor|successor)\.weight=CPU" -ctkd q4_0 -ctvd q4_0 --spec-draft-n-ubatch 128 --spec-draft-p-min 0.80 --moe-cache-mib 1280 --no-warmup ) ;;
  128k-iq2s-dflash2)
    if [ -f "$MODELS/GSQ-RCO-IQ2_S-Slim2/Qwen4-35B-A3B-GSQ-RCO-IQ2_S-Slim2-00001-of-00002.gguf" ]; then
      IQ2S_DEF="$MODELS/GSQ-RCO-IQ2_S-Slim2/Qwen4-35B-A3B-GSQ-RCO-IQ2_S-Slim2-00001-of-00002.gguf"
    elif [ -f "$MODELS/GSQ-RCO-IQ2_S-Slim/Qwen4-35B-A3B-GSQ-RCO-IQ2_S-Slim-00001-of-00002.gguf" ]; then
      IQ2S_DEF="$MODELS/GSQ-RCO-IQ2_S-Slim/Qwen4-35B-A3B-GSQ-RCO-IQ2_S-Slim-00001-of-00002.gguf"
    else
      IQ2S_DEF="$MODELS/GSQ-RCO-IQ2_S/Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00001-of-00002.gguf"
    fi
    M=${IQ2S_MODEL:-$IQ2S_DEF}
    common[1]="$M"
    [ -f "$MODELS/DFlash2/dflash2-Qwen4-35B-A3B-Q4_0.gguf" ] && DF2_DEF="$MODELS/DFlash2/dflash2-Qwen4-35B-A3B-Q4_0.gguf" || DF2_DEF="$MODELS/DFlash2/dflash2-Qwen4-35B-A3B-Q8_0.gguf"
    DFLASH2_MODEL=${DFLASH2_MODEL:-$DF2_DEF}
    export LLAMA_KV_DYNAMIC=${LLAMA_KV_DYNAMIC:-1}
    export LLAMA_ECOSPEC=${LLAMA_ECOSPEC:-1}
    export LLAMA_DFLASH2_VOCAB=${LLAMA_DFLASH2_VOCAB:-32768}
    export LLAMA_DFLASH2_DYN_ROWS=${LLAMA_DFLASH2_DYN_ROWS:-1024}
    export LLAMA_HYBRID_COPY=${LLAMA_HYBRID_COPY:-1}
    export GGML_CUDA_GRAPH_MULTI_KEY=${GGML_CUDA_GRAPH_MULTI_KEY:-1}
    export GGML_CUDA_ASYNC_SET_TENSOR=${GGML_CUDA_ASYNC_SET_TENSOR:-1}
    export GGML_CUDA_GRAPH_CHUNK_SIZE=${GGML_CUDA_GRAPH_CHUNK_SIZE:-0}
    export GGML_CUDA_GRAPH_FAST_REPLAY=${GGML_CUDA_GRAPH_FAST_REPLAY:-1}
    export LLAMA_MOE_DOORBELL=${LLAMA_MOE_DOORBELL:-1}
    DF2_OTD=()
    case "$M" in
      *Heretic-v2*)
        export LLAMA_MOE_CACHE_WEIGHTS=${LLAMA_MOE_CACHE_WEIGHTS:-"$HERETIC_V2_MOE_WEIGHTS"}
        MC_BASE=${MC_BASE:-2528} ;;
      *GSQ-RCO-IQ2_S-Slim2*)
        export LLAMA_MOE_CACHE_WEIGHTS=${LLAMA_MOE_CACHE_WEIGHTS:-"$SLIM2_MOE_WEIGHTS"}
        if [ -z "${LLAMA_MOE_PROFILE_LOAD+x}" ] && [ -f "$QWEN4_REPO/profiles/slim2_40x256_heat.prof" ]; then
          export LLAMA_MOE_PROFILE_LOAD="$QWEN4_REPO/profiles/slim2_40x256_heat.prof"
        fi
        MC_BASE=${MC_BASE:-2528} ;;
      *GSQ-RCO-IQ2_S-Slim*)
        export LLAMA_MOE_CACHE_WEIGHTS=${LLAMA_MOE_CACHE_WEIGHTS:-"$SLIM2_MOE_WEIGHTS"}
        MC_BASE=${MC_BASE:-2432}
        DF2_OTD=( -otd "selector_(predecessor|successor)\.weight=CPU" ) ;;
      *)
        export LLAMA_MOE_CACHE_WEIGHTS=${LLAMA_MOE_CACHE_WEIGHTS:-"$SLIM2_MOE_WEIGHTS"}
        MC_BASE=${MC_BASE:-1792}
        DF2_OTD=( -otd "selector_(predecessor|successor)\.weight=CPU" ) ;;
    esac
    common+=( -ngl 99 -ncmoe 40 -c 131072 -b 2048 -ub 256 -ctk q4_0 -ctv q4_0 -bs --spec-type draft-dflash2 -md "$DFLASH2_MODEL" -ngld 99 "${DF2_OTD[@]}" -ctkd q4_0 -ctvd q4_0 --spec-draft-n-ubatch 32 --spec-draft-n-max 7 --spec-draft-p-min 0.00 --moe-cache-mib "$MC_BASE" --no-warmup ) ;;
  mtp-l2a)
    M=${SLIM2_MODEL:-$MODELS/GSQ-RCO-IQ2_S-Slim2/Qwen4-35B-A3B-GSQ-RCO-IQ2_S-Slim2-00001-of-00002.gguf}
    common[1]="$M"
    MTP_MODEL=${MTP_MODEL:-$MODELS/MTP/mtp-Qwen4-35B-A3B-shared-Q4_0.gguf}
    export LLAMA_KV_RESIDENT=${LLAMA_KV_RESIDENT:-16384}
    export LLAMA_MTP_N_CTX=${LLAMA_MTP_N_CTX:-8192}
    export LLAMA_LIGHTCONE_MOE=${LLAMA_LIGHTCONE_MOE:-1}
    export LLAMA_LIGHTCONE_MOE_H2D=${LLAMA_LIGHTCONE_MOE_H2D:-0}
    export LLAMA_HYBRID_COPY=${LLAMA_HYBRID_COPY:-1}
    export GGML_CUDA_GRAPH_MULTI_KEY=${GGML_CUDA_GRAPH_MULTI_KEY:-1}
    export GGML_CUDA_ASYNC_SET_TENSOR=${GGML_CUDA_ASYNC_SET_TENSOR:-1}
    export GGML_CUDA_GRAPH_CHUNK_SIZE=${GGML_CUDA_GRAPH_CHUNK_SIZE:-0}
    export GGML_CUDA_GRAPH_FAST_REPLAY=${GGML_CUDA_GRAPH_FAST_REPLAY:-1}
    export LLAMA_MOE_DOORBELL=${LLAMA_MOE_DOORBELL:-1}
    export LLAMA_MOE_CACHE_WEIGHTS=${LLAMA_MOE_CACHE_WEIGHTS:-"$SLIM2_MOE_WEIGHTS"}
    if [ -z "${LLAMA_MOE_PROFILE_LOAD+x}" ] && [ -f "$QWEN4_REPO/profiles/slim2_40x256_heat.prof" ]; then
      export LLAMA_MOE_PROFILE_LOAD="$QWEN4_REPO/profiles/slim2_40x256_heat.prof"
    fi
    MC_BASE=${MC_BASE:-2816}
    common+=( -ngl 99 -ncmoe 41 -c 131072 -b 2048 -ub 256 -ctk q4_0 -ctv q4_0 -bs --spec-type draft-mtp -md "$MTP_MODEL" -ngld 99 -ctkd q4_0 -ctvd q4_0 --spec-draft-n-max 2 --moe-cache-mib "$MC_BASE" --no-warmup ) ;;
  256k-spill)
    M=${SLIM2_MODEL:-$MODELS/GSQ-RCO-IQ2_S-Slim2/Qwen4-35B-A3B-GSQ-RCO-IQ2_S-Slim2-00001-of-00002.gguf}
    common[1]="$M"
    DFLASH2_MODEL=${DFLASH2_MODEL:-$MODELS/DFlash2/dflash2-Qwen4-35B-A3B-Q4_0.gguf}
    export LLAMA_KV_RESIDENT=${LLAMA_KV_RESIDENT:-16384}
    export LLAMA_KV_SPILL_DIR=${LLAMA_KV_SPILL_DIR:-/tmp/qsa_spill}
    mkdir -p "$LLAMA_KV_SPILL_DIR"
    export LLAMA_LIGHTCONE_MOE=${LLAMA_LIGHTCONE_MOE:-1}
    export LLAMA_LIGHTCONE_MOE_H2D=${LLAMA_LIGHTCONE_MOE_H2D:-0}
    export LLAMA_ECOSPEC=${LLAMA_ECOSPEC:-1}
    export LLAMA_DFLASH2_VOCAB=${LLAMA_DFLASH2_VOCAB:-32768}
    export LLAMA_DFLASH2_DYN_ROWS=${LLAMA_DFLASH2_DYN_ROWS:-1024}
    export LLAMA_HYBRID_COPY=${LLAMA_HYBRID_COPY:-1}
    export GGML_CUDA_GRAPH_MULTI_KEY=${GGML_CUDA_GRAPH_MULTI_KEY:-1}
    export GGML_CUDA_ASYNC_SET_TENSOR=${GGML_CUDA_ASYNC_SET_TENSOR:-1}
    export GGML_CUDA_GRAPH_CHUNK_SIZE=${GGML_CUDA_GRAPH_CHUNK_SIZE:-0}
    export GGML_CUDA_GRAPH_FAST_REPLAY=${GGML_CUDA_GRAPH_FAST_REPLAY:-1}
    export LLAMA_MOE_DOORBELL=${LLAMA_MOE_DOORBELL:-1}
    export LLAMA_MOE_CACHE_WEIGHTS=${LLAMA_MOE_CACHE_WEIGHTS:-"$SLIM2_MOE_WEIGHTS"}
    if [ -z "${LLAMA_MOE_PROFILE_LOAD+x}" ] && [ -f "$QWEN4_REPO/profiles/slim2_40x256_heat.prof" ]; then
      export LLAMA_MOE_PROFILE_LOAD="$QWEN4_REPO/profiles/slim2_40x256_heat.prof"
    fi
    MC_BASE=${MC_BASE:-2816}
    common+=( -ngl 99 -ncmoe 41 -c 262144 -b 2048 -ub 256 -ctk q4_0 -ctv q4_0 -bs --spec-type draft-dflash2 -md "$DFLASH2_MODEL" -ngld 99 -ctkd q4_0 -ctvd q4_0 --spec-draft-n-ubatch 32 --spec-draft-n-max 7 --spec-draft-p-min 0.00 --moe-cache-mib "$MC_BASE" --no-warmup ) ;;
  heretic-l2a)
    M=${HERETIC_MODEL:-$MODELS/Heretic-v2-IQ2_S/Qwen4-35B-A3B-Uncensored-Heretic-v2-GSQ-RCO-IQ2_S-00001-of-00002.gguf}
    common[1]="$M"
    DFLASH2_MODEL=${DFLASH2_MODEL:-$MODELS/DFlash2/dflash2-Qwen4-35B-A3B-Q4_0.gguf}
    export LLAMA_KV_RESIDENT=${LLAMA_KV_RESIDENT:-16384}
    export LLAMA_LIGHTCONE_MOE=${LLAMA_LIGHTCONE_MOE:-1}
    export LLAMA_LIGHTCONE_MOE_H2D=${LLAMA_LIGHTCONE_MOE_H2D:-0}
    export LLAMA_ECOSPEC=${LLAMA_ECOSPEC:-1}
    export LLAMA_DFLASH2_VOCAB=${LLAMA_DFLASH2_VOCAB:-32768}
    export LLAMA_DFLASH2_DYN_ROWS=${LLAMA_DFLASH2_DYN_ROWS:-1024}
    export LLAMA_HYBRID_COPY=${LLAMA_HYBRID_COPY:-1}
    export GGML_CUDA_GRAPH_MULTI_KEY=${GGML_CUDA_GRAPH_MULTI_KEY:-1}
    export GGML_CUDA_ASYNC_SET_TENSOR=${GGML_CUDA_ASYNC_SET_TENSOR:-1}
    export GGML_CUDA_GRAPH_CHUNK_SIZE=${GGML_CUDA_GRAPH_CHUNK_SIZE:-0}
    export GGML_CUDA_GRAPH_FAST_REPLAY=${GGML_CUDA_GRAPH_FAST_REPLAY:-1}
    export LLAMA_MOE_DOORBELL=${LLAMA_MOE_DOORBELL:-1}
    export LLAMA_MOE_CACHE_WEIGHTS=${LLAMA_MOE_CACHE_WEIGHTS:-"$HERETIC_V2_MOE_WEIGHTS"}
    MC_BASE=${MC_BASE:-2816}
    common+=( -ngl 99 -ncmoe 41 -c 131072 -b 2048 -ub 256 -ctk q4_0 -ctv q4_0 -bs --spec-type draft-dflash2 -md "$DFLASH2_MODEL" -ngld 99 -ctkd q4_0 -ctvd q4_0 --spec-draft-n-ubatch 32 --spec-draft-n-max 7 --spec-draft-p-min 0.00 --moe-cache-mib "$MC_BASE" --no-warmup ) ;;
  256k)
    common+=( -ngl 99 -ncmoe 38 -c 262144 -ctk q4_0 -ctv q4_0 --no-warmup ) ;;
  256k-mtp)
    common+=( -ngl 99 -ncmoe 41 -c 262144 -ctk q4_0 -ctv q4_0 --spec-type draft-mtp --spec-draft-n-max 2 -ctkd q4_0 -ctvd q4_0 --moe-cache-mib 320 --no-warmup ) ;;
  256k-dflash2)
    DFLASH2_MODEL=${DFLASH2_MODEL:-$MODELS/DFlash2/dflash2-Qwen4-35B-A3B-Q8_0.gguf}
    common+=( -ngl 99 -ncmoe 41 -c 262144 -ctk q4_0 -ctv q4_0 --spec-type draft-dflash2 -md "$DFLASH2_MODEL" -ngld 99 -otd "selector_(predecessor|successor)\.weight=CPU" -ctkd q4_0 -ctvd q4_0 --moe-cache-mib 256 --no-warmup ) ;;
  256k-iq2s-dflash2)
    M=${IQ2S_MODEL:-$MODELS/GSQ-RCO-IQ2_S/Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00001-of-00002.gguf}
    common[1]="$M"
    [ -f "$MODELS/DFlash2/dflash2-Qwen4-35B-A3B-Q4_0.gguf" ] && DF2_DEF="$MODELS/DFlash2/dflash2-Qwen4-35B-A3B-Q4_0.gguf" || DF2_DEF="$MODELS/DFlash2/dflash2-Qwen4-35B-A3B-Q8_0.gguf"
    DFLASH2_MODEL=${DFLASH2_MODEL:-$DF2_DEF}
    common+=( -ngl 99 -ncmoe 40 -c 262144 -ctk q4_0 -ctv q4_0 --spec-type draft-dflash2 -md "$DFLASH2_MODEL" -ngld 99 -otd "selector_(predecessor|successor)\.weight=CPU" -ctkd q4_0 -ctvd q4_0 --spec-draft-p-min 0.80 --moe-cache-mib 512 --no-warmup ) ;;
  *)
    echo "unknown profile: $PROFILE" >&2
    exit 1 ;;
esac

# Optional Phase 3A/Lightcone passthroughs (off by default unless set by profile or caller)
if [ -n "${LLAMA_KV_RESIDENT:-}" ]; then export LLAMA_KV_RESIDENT; fi
if [ -n "${LLAMA_KV_SPILL_DIR:-}" ]; then export LLAMA_KV_SPILL_DIR; fi
if [ -n "${LLAMA_LIGHTCONE_MOE:-}" ]; then export LLAMA_LIGHTCONE_MOE; fi
if [ -n "${LLAMA_LIGHTCONE_MOE_H2D:-}" ]; then export LLAMA_LIGHTCONE_MOE_H2D; fi
if [ -n "${LLAMA_MOE_PROFILE_LOAD:-}" ]; then export LLAMA_MOE_PROFILE_LOAD; fi
if [ -n "${LLAMA_MOE_PROFILE_SAVE:-}" ]; then export LLAMA_MOE_PROFILE_SAVE; fi
if [ -n "${LLAMA_MTP_N_CTX:-}" ]; then export LLAMA_MTP_N_CTX; fi
if [ -n "${GGML_CUDA_ASYNC_SET_TENSOR:-}" ]; then export GGML_CUDA_ASYNC_SET_TENSOR; fi
if [ -n "${GGML_CUDA_GRAPH_CHUNK_SIZE:-}" ]; then export GGML_CUDA_GRAPH_CHUNK_SIZE; fi
if [ -n "${GGML_CUDA_GRAPH_FAST_REPLAY:-}" ]; then export GGML_CUDA_GRAPH_FAST_REPLAY; fi
if [ -n "${GGML_CUDA_MMF_DETERMINISTIC:-}" ]; then export GGML_CUDA_MMF_DETERMINISTIC; fi
if [ -n "${LLAMA_MOE_DOORBELL:-}" ]; then export LLAMA_MOE_DOORBELL; fi

# Drop the engram from the page cache only when memory gets tight. Measured to
# hurt decode when it evicts the table aggressively, so it is off by default.
if [ "${GOVERNOR:-0}" = 1 ]; then
    # one governor at a time: a restart must not leak another daemon
    pkill -f cache-governor.py 2>/dev/null || true
    setsid nohup python3 "$(dirname "$0")/cache-governor.py" \
        "$ENGRAM" --interval 30 --min-avail-gib 3 > "$LOGS/governor.log" 2>&1 &
    echo $! > "$LOGS/governor.pid"
fi

# DEV_MODE=1: run inside a cgroup v2 scope (11G soft / 12G hard cap for mmap, 14G/15G for dio, nice 10)
# with the pinned staging ring so mmap keeps ~14.4 GiB MemAvailable for cargo/rustc while holding ~51+ tok/s.
if [ "${DEV_MODE:-0}" = 1 ]; then
    DEV_MEM_HIGH=${DEV_MEM_HIGH:-11G}
    DEV_MEM_MAX=${DEV_MEM_MAX:-12G}
    if [[ " ${common[*]} $* " == *"--load-mode dio"* ]] || [[ " ${common[*]} $* " == *"--load-mode=dio"* ]]; then
        DEV_MEM_HIGH=${DEV_MEM_HIGH_DIO:-14G}
        DEV_MEM_MAX=${DEV_MEM_MAX_DIO:-15G}
    fi
    exec systemd-run --user --scope -p "MemoryHigh=$DEV_MEM_HIGH" -p "MemoryMax=$DEV_MEM_MAX" -- nice -n 10 "$BIN" "${common[@]}" "$@"
fi
exec "$BIN" "${common[@]}" "$@"
