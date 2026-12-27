#!/usr/bin/env bash
# Launch Strata SYCL (SPIR-V JIT, UMA mode) OpenAI + Anthropic server on ThinkPad
# (Core Ultra 7 255H + Intel Arc 140T 8086:7d51 + 64 GB DDR5-5600).
#
# Uses STRATA_UMA=1 (single shared RAM/GPU pool, zero mirror double-copy) and
# --ple-io direct (keeps the 13.1 GiB Q5_0 PLE table on NVMe instead of RAM).
#
# Usage:
#   ./scripts/serve_strata_thinkpad.sh [qwen4-256k | qwen4-256k-int8 | qwen4-128k | qwen4-512k | qwen4-655k]
#
# Env overrides:
#   HOST=0.0.0.0 PORT=8080 CTX=262144 KV_FMT=q4_0 KV_RESIDENT=20480
#   PREFILL=4096 UMA_HEADROOM_GIB=6 SPEC=3 SPEC_MIN_P=0.5 MTP=1 MTP_Q4=1
#   VERIFY_NO_HOST=1 STAGER_THREADS=6 PLE_IO=direct
set -euo pipefail

REPO_DIR="$(cd "$(dirname "$0")/.." && pwd)"
STRATA_DIR="$REPO_DIR/Strata"
EXEC_WRAPPER="$REPO_DIR/scripts/strata-sycl-exec.sh"
HOST_STRATA_MODELS="/home/temidaradev/models/qwen4-strata"
HOST_TOKENIZER="$HOST_STRATA_MODELS/pack-trunk40/tokenizer"
CACHE_DIR="${STRATA_HOST_CACHE_DIR:-$HOME/.cache/strata-thinkpad}"

PRESET="${1:-qwen4-256k}"
HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-8080}"
MODEL_NAME="${MODEL_NAME:-qwen4-35b-a3b-uncensored}"
PLE_GGUF_IN_CONTAINER="${PLE_GGUF_IN_CONTAINER:-/models/qwen4-35b-a3b/Qwen4-35B-A3B-Uncensored-AD-Q4_K_M.gguf}"
PLE_IO="${PLE_IO:-direct}"
PREFILL="${PREFILL:-4096}"
UMA_HEADROOM_GIB="${UMA_HEADROOM_GIB:-6}"
KV_RESIDENT="${KV_RESIDENT:-}"
SPEC="${SPEC:-3}"
SPEC_MIN_P="${SPEC_MIN_P:-0.5}"
MTP="${MTP:-1}"
MTP_Q4="${MTP_Q4:-1}"
VERIFY_NO_HOST="${VERIFY_NO_HOST:-1}"
STAGER_THREADS="${STAGER_THREADS:-6}"
POOL_AFFINITY="${POOL_AFFINITY:-auto}"
INTEL_GEN="${STRATA_INTEL_GEN:-alchemist}"
WINDOW_SYNC="${STRATA_WINDOW_SYNC:-1}"
DBG_NAN="${DBG_NAN:-0}"

if lspci -k -d 8086:7d51 2>/dev/null | grep -q 'Kernel driver in use: i915'; then
  L0_V2="${SYCL_UR_USE_LEVEL_ZERO_V2:-0}"
  FILL_SERIAL="${STRATA_FILL_SERIAL:-1}"
else
  L0_V2="${SYCL_UR_USE_LEVEL_ZERO_V2:-1}"
  FILL_SERIAL="${STRATA_FILL_SERIAL:-0}"
fi

case "$PRESET" in
  qwen4-128k|qwen4-fast)
    CTX="${CTX:-131072}"
    KV_FMT="${KV_FMT:-int8}"
    ;;
  qwen4-256k-int8)
    CTX="${CTX:-262144}"
    KV_FMT="${KV_FMT:-int8}"
    ;;
  qwen4-256k|qwen4-autolith)
    CTX="${CTX:-262144}"
    KV_FMT="${KV_FMT:-q4_0}"
    ;;
  qwen4-512k)
    CTX="${CTX:-524288}"
    KV_FMT="${KV_FMT:-q4_0}"
    ;;
  qwen4-655k|qwen4-maxctx)
    CTX="${CTX:-655360}"
    KV_FMT="${KV_FMT:-q4_0}"
    ;;
  *)
    echo "Unknown preset: $PRESET" >&2
    echo "Valid presets: qwen4-256k (default), qwen4-256k-int8, qwen4-128k, qwen4-512k, qwen4-655k" >&2
    exit 1
    ;;
esac

BIN_REL="${STRATA_SYCL_BIN:-build-sycl-q4lite-igpu/strata}"
if [[ ! -x "$STRATA_DIR/$BIN_REL" ]]; then
  echo "ERROR: Strata SYCL iGPU binary not found at $STRATA_DIR/$BIN_REL (run ./scripts/build_strata_sycl.sh)" >&2
  exit 1
fi
if [[ ! -d "$HOST_TOKENIZER" ]]; then
  echo "ERROR: Tokenizer not found at $HOST_TOKENIZER (run ./scripts/prepare_qwen4_strata.sh)" >&2
  exit 1
fi

mkdir -p "$CACHE_DIR"
CFG_PATH="$CACHE_DIR/config-${PRESET}.json"

ARGS_LIST=(
  "--pack" "/models/qwen4-strata/pack-trunk40"
  "--native" "/models/qwen4-strata/qwen4-35b-a3b-trunk40.gguf"
  "--native-dense-gguf" "/models/qwen4-strata/qwen4-35b-a3b-trunk40.gguf"
  "--ple-gguf" "$PLE_GGUF_IN_CONTAINER"
  "--ple-io" "$PLE_IO"
  "--expert-profile" "/models/qwen4-strata/expert-profile.bin"
  "--expert-cache" "auto"
  "--stream-experts"
  "--pool-affinity" "$POOL_AFFINITY"
  "--prefill" "$PREFILL"
  "--max-context" "$CTX"
  "--kv" "$KV_FMT"
  "--spec" "$SPEC"
  "--spec-min-p" "$SPEC_MIN_P"
)

if [[ -n "$KV_RESIDENT" && "$KV_RESIDENT" != "0" ]]; then
  ARGS_LIST+=("--kv-resident" "$KV_RESIDENT")
fi

if [[ "$MTP" == "1" ]]; then
  ARGS_LIST+=("--mtp" "/models/qwen4-strata/mtp-rt-blk40")
  if [[ "$MTP_Q4" == "1" ]]; then
    ARGS_LIST+=("--mtp-q4" "proj")
  fi
  DRAFTING_MODE="manual"
else
  DRAFTING_MODE="off"
fi

json_args="["
for i in "${!ARGS_LIST[@]}"; do
  [[ $i -gt 0 ]] && json_args+=", "
  json_args+="\"${ARGS_LIST[$i]}\""
done
json_args+="]"

env_block="{
    \"STRATA_SYCL_BIN\": \"${BIN_REL}\",
    \"STRATA_UMA\": \"1\",
    \"STRATA_UMA_HEADROOM_GIB\": \"${UMA_HEADROOM_GIB}\",
    \"STRATA_UMA_PREFILL_BORROW\": \"0\",
    \"UR_L0_ENABLE_RELAXED_ALLOCATION_LIMITS\": \"1\",
    \"SYCL_UR_USE_LEVEL_ZERO_V2\": \"${L0_V2}\",
    \"SYCL_CACHE_PERSISTENT\": \"1\",
    \"STRATA_WINDOW_SYNC\": \"${WINDOW_SYNC}\",
    \"STRATA_NO_MULTI_GR\": \"1\",
    \"STRATA_VERIFY_DEVICE_PLAN\": \"1\",
    \"STRATA_VERIFY_NO_HOST\": \"${VERIFY_NO_HOST}\",
    \"STRATA_STAGER_THREADS\": \"${STAGER_THREADS}\""
if [[ -n "$INTEL_GEN" ]]; then
  env_block+=",
    \"STRATA_INTEL_GEN\": \"${INTEL_GEN}\""
fi
if [[ "$FILL_SERIAL" == "1" ]]; then
  env_block+=",
    \"STRATA_FILL_SERIAL\": \"1\""
fi
if [[ "$DBG_NAN" == "1" ]]; then
  env_block+=",
    \"STRATA_DBG_NAN\": \"1\""
fi
env_block+="
  }"

cat > "$CFG_PATH" <<EOF
{
  "backend": "sycl",
  "engine": "strata",
  "drafting": "${DRAFTING_MODE}",
  "model_name": "${MODEL_NAME}",
  "log": "${CACHE_DIR}/strata-engine.log",
  "exe": "${EXEC_WRAPPER}",
  "tokenizer": "${HOST_TOKENIZER}",
  "host": "${HOST}",
  "args": ${json_args},
  "env": ${env_block},
  "sampling": {
    "temperature": 1.0,
    "top_p": 0.95,
    "top_k": 20,
    "repetition_penalty": 1.0
  }
}
EOF

echo "[serve_strata_thinkpad.sh] Launching Strata SYCL UMA (Arc 140T 8086:7d51, SPIR-V JIT)"
echo "  Preset     : $PRESET (model: $MODEL_NAME)"
echo "  Bind       : http://$HOST:$PORT (OpenAI /v1/chat/completions, Anthropic /v1/messages)"
echo "  Context    : $CTX tokens (KV: $KV_FMT, resident: $KV_RESIDENT, PLE I/O: $PLE_IO)"
echo "  UMA        : headroom=${UMA_HEADROOM_GIB} GiB | Prefill=${PREFILL} | MTP=${MTP} (--spec ${SPEC})"
echo "  Config     : $CFG_PATH"

exec nix develop "$REPO_DIR" --command python3 "$STRATA_DIR/engine/sycl/serve/server_intel.py" \
  --engine strata \
  --config "$CFG_PATH" \
  --host "$HOST" \
  --port "$PORT" \
  --any-model \
  --no-api-key
