#!/usr/bin/env bash
# Launch Strata SYCL (Battlemage bmg-g21 AOT) OpenAI + Anthropic server for Qwen4-35B-A3B.
# Uses KV streaming (--kv-resident 32768) so the Arc B580 keeps ~4-5 GiB of hot experts
# resident in 456 GB/s GDDR6 even at 256K-655K context!
#
# Usage:
#   ./scripts/serve_strata.sh [qwen4-256k | qwen4-256k-int8 | qwen4-128k | qwen4-512k | qwen4-655k]
#
# Env overrides:
#   HOST=0.0.0.0 PORT=8080 CTX=262144 KV_FMT=q4_0 KV_RESIDENT=20480
#   PREFILL=4096 VRAM_RESERVE_MIB=1280 SPEC=3 SPEC_MIN_P=0.5 MTP=1 MTP_Q4=1
#   VERIFY_NO_HOST=0 ADAPT_EVERY=4 LEND_MIRROR=3000 MIRROR_MIB=""
set -euo pipefail

REPO_DIR="$(cd "$(dirname "$0")/.." && pwd)"
STRATA_DIR="$REPO_DIR/Strata"
EXEC_WRAPPER="$REPO_DIR/scripts/strata-sycl-exec.sh"
HOST_STRATA_MODELS="/home/temidaradev/models/qwen4-strata"
HOST_TOKENIZER="$HOST_STRATA_MODELS/pack-trunk40/tokenizer"
CACHE_DIR="${STRATA_HOST_CACHE_DIR:-$HOME/.cache/strata}"

PRESET="${1:-qwen4-256k}"
HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-8080}"
MODEL_NAME="${MODEL_NAME:-qwen4-35b-a3b}"
PREFILL="${PREFILL:-4096}"
VRAM_RESERVE_MIB="${VRAM_RESERVE_MIB:-1280}"
KV_RESIDENT="${KV_RESIDENT:-20480}"
SPEC="${SPEC:-3}"
SPEC_MIN_P="${SPEC_MIN_P:-0.5}"
MTP="${MTP:-1}"
MTP_Q4="${MTP_Q4:-1}"
VERIFY_NO_HOST="${VERIFY_NO_HOST:-0}"
VERIFY_STEPPED="${VERIFY_STEPPED:-1}"
MIRROR_ADAPT="${MIRROR_ADAPT:-0}"
NO_PREFILL_BORROW="${NO_PREFILL_BORROW:-0}"
DBG_NAN="${DBG_NAN:-0}"
MIRROR_MIB="${MIRROR_MIB:-}"

# Read host MemAvailable (MiB) so full 19.9 GiB adaptive mirroring only enables when safe
MEM_AVAIL_MIB="$(awk '/^MemAvailable:/ {printf "%d", $2/1024}' /proc/meminfo 2>/dev/null || echo 0)"

case "$PRESET" in
  qwen4-128k|qwen4-fast)
    CTX="${CTX:-131072}"
    KV_FMT="${KV_FMT:-int8}"
    ADAPT_EVERY="${ADAPT_EVERY:-0}"
    LEND_MIRROR="${LEND_MIRROR:-}"
    ;;
  qwen4-256k-int8)
    CTX="${CTX:-262144}"
    KV_FMT="${KV_FMT:-int8}"
    ADAPT_EVERY="${ADAPT_EVERY:-0}"
    LEND_MIRROR="${LEND_MIRROR:-}"
    ;;
  qwen4-256k|qwen4-autolith)
    CTX="${CTX:-262144}"
    KV_FMT="${KV_FMT:-q4_0}"
    if [[ -z "${ADAPT_EVERY:-}" && -z "${LEND_MIRROR:-}" ]]; then
      if (( MEM_AVAIL_MIB >= 24576 )); then
        ADAPT_EVERY=4
        LEND_MIRROR=3000
      else
        echo "[serve_strata.sh] Note: MemAvailable=${MEM_AVAIL_MIB} MiB (<24 GiB) -> keeping static mirror (ADAPT_EVERY=0) to avoid xe USM overcommit." >&2
        ADAPT_EVERY=0
        LEND_MIRROR=""
      fi
    else
      ADAPT_EVERY="${ADAPT_EVERY:-4}"
      LEND_MIRROR="${LEND_MIRROR:-3000}"
    fi
    ;;
  qwen4-512k)
    CTX="${CTX:-524288}"
    KV_FMT="${KV_FMT:-q4_0}"
    ADAPT_EVERY="${ADAPT_EVERY:-0}"
    LEND_MIRROR="${LEND_MIRROR:-}"
    ;;
  qwen4-655k|qwen4-maxctx)
    CTX="${CTX:-655360}"
    KV_FMT="${KV_FMT:-q4_0}"
    ADAPT_EVERY="${ADAPT_EVERY:-0}"
    LEND_MIRROR="${LEND_MIRROR:-}"
    ;;
  *)
    echo "Unknown preset: $PRESET" >&2
    echo "Valid presets: qwen4-256k (default), qwen4-256k-int8, qwen4-128k, qwen4-512k, qwen4-655k" >&2
    exit 1
    ;;
esac

if [[ ! -x "$STRATA_DIR/build-sycl-q4lite/strata" ]]; then
  echo "ERROR: Strata SYCL binary not found at $STRATA_DIR/build-sycl-q4lite/strata" >&2
  exit 1
fi
if [[ ! -d "$HOST_TOKENIZER" ]]; then
  echo "ERROR: Tokenizer not found at $HOST_TOKENIZER (run ./scripts/prepare_qwen4_strata.sh)" >&2
  exit 1
fi

mkdir -p "$CACHE_DIR"
CFG_PATH="$CACHE_DIR/config-${PRESET}.json"

# Build container args list as JSON array via python3 inside nix develop or inline jq
ARGS_LIST=(
  "--pack" "/models/qwen4-strata/pack-trunk40"
  "--native" "/models/qwen4-strata/qwen4-35b-a3b-trunk40.gguf"
  "--native-dense-gguf" "/models/qwen4-strata/qwen4-35b-a3b-trunk40.gguf"
  "--ple-gguf" "/models/qwen4/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf"
  "--expert-profile" "/models/qwen4-strata/expert-profile.bin"
  "--expert-cache" "auto"
  "--stream-experts"
  "--prefill" "$PREFILL"
  "--max-context" "$CTX"
  "--kv" "$KV_FMT"
  "--kv-resident" "$KV_RESIDENT"
  "--vram-reserve-mib" "$VRAM_RESERVE_MIB"
  "--adapt-every" "$ADAPT_EVERY"
  "--spec" "$SPEC"
  "--spec-min-p" "$SPEC_MIN_P"
)

if [[ "$NO_PREFILL_BORROW" == "1" ]]; then
  ARGS_LIST+=("--no-prefill-borrow")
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

# Serialize JSON cleanly
json_args="["
for i in "${!ARGS_LIST[@]}"; do
  [[ $i -gt 0 ]] && json_args+=", "
  json_args+="\"${ARGS_LIST[$i]}\""
done
json_args+="]"

env_block="{
    \"STRATA_VERIFY_DEVICE_PLAN\": \"1\",
    \"STRATA_VERIFY_NO_HOST\": \"${VERIFY_NO_HOST}\",
    \"STRATA_STAGER_THREADS\": \"8\",
    \"STRATA_MIRROR_DROP_CACHE\": \"before\""
if [[ "$VERIFY_NO_HOST" == "0" && "$VERIFY_STEPPED" == "1" ]]; then
  env_block+=",
    \"STRATA_VERIFY_STEPPED\": \"1\",
    \"STRATA_PIPE_HELPER_SIBLING\": \"1\""
fi
if [[ "$MIRROR_ADAPT" == "1" ]]; then
  env_block+=",
    \"STRATA_SYCL_MIRROR_ADAPT\": \"1\""
fi
if [[ "$DBG_NAN" == "1" ]]; then
  env_block+=",
    \"STRATA_DBG_NAN\": \"1\""
fi
if [[ -n "$MIRROR_MIB" ]]; then
  env_block+=",
    \"STRATA_MIRROR_MIB\": \"${MIRROR_MIB}\""
fi
if [[ -n "$LEND_MIRROR" ]]; then
  env_block+=",
    \"STRATA_LEND_MIRROR\": \"${LEND_MIRROR}\""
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

echo "[serve_strata.sh] Launching Strata SYCL (Battlemage bmg-g21 AOT)"
echo "  Preset     : $PRESET (model: $MODEL_NAME)"
echo "  Bind       : http://$HOST:$PORT (OpenAI /v1/chat/completions, Anthropic /v1/messages)"
echo "  Context    : $CTX tokens (KV: $KV_FMT, resident in VRAM: $KV_RESIDENT, streamed from RAM)"
echo "  Prefill    : chunk=$PREFILL | VRAM reserve=${VRAM_RESERVE_MIB} MiB | MTP=$MTP (--spec $SPEC)"
echo "  Config     : $CFG_PATH"

exec nix develop "$REPO_DIR" --command python3 "$STRATA_DIR/engine/sycl/serve/server_intel.py" \
  --engine strata \
  --config "$CFG_PATH" \
  --host "$HOST" \
  --port "$PORT" \
  --any-model \
  --no-api-key
