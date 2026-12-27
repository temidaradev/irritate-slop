#!/usr/bin/env bash
set -euo pipefail

# Reproducible LAN OpenAI + Anthropic inference server for ThinkPad E16 Gen 3
# (Core Ultra 7 255H + Intel Arc 140T 8086:7d51 UMA + 64 GB DDR5-5600).
#
# Key ThinkPad invariants (verified by benchmarks/results-thinkpad.md):
#   - GGML_VK_DISABLE_COOPMAT=1: Mesa ANV cooperative_matrix regresses Arc 140T pp by 4.3x
#   - Full GPU offload (-ngl 999 -ot per_layer_token_embd=CPU): hybrid CPU MoE collapses tg to ~1 tok/s
#   - P-core pinning (-t 6 --cpu-range 0-5 --cpu-strict 1): avoids Arrow Lake E/LPE core barrier stalls
#
# Usage:
#   ./scripts/serve_thinkpad.sh                # default: qwen4-256k (Uncensored-AD-Q4_K_M + in-file blk.40 MTP)
#   ./scripts/serve_thinkpad.sh qwen4-dflash2  # Qwen4-35B-A3B 256K with DFlash2 drafter
#   ./scripts/serve_thinkpad.sh qwen4-512k     # Qwen4-35B-A3B 512K with q4_0 KV + MTP
#   ./scripts/serve_thinkpad.sh flint-256k     # Flint-v1.1-F4 (39.8B-A2.5B) 256K
#
# Environment overrides:
#   HOST=0.0.0.0 PORT=8080 CTX=262144 KV_TYPE=q8_0 SPEC=mtp|dflash2|off SPEC_N_MAX=2
#   THREADS=6 BATCH=2048 UBATCH=2048

LAB_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LLAMA_SERVER="${LLAMA_SERVER:-${LAB_DIR}/llama.cpp/build/bin/llama-server}"
if [[ ! -x "${LLAMA_SERVER}" ]] && command -v llama-server >/dev/null 2>&1; then
  LLAMA_SERVER="$(command -v llama-server)"
fi

PRESET="${1:-qwen4-256k}"
HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-8080}"
THREADS="${THREADS:-6}"   # Core Ultra 7 255H: 6 P-cores (0-5) hit peak 80.57 GB/s read BW
SLOTS="${SLOTS:-1}"
BATCH="${BATCH:-2048}"
UBATCH="${UBATCH:-2048}"

QWEN4_MODEL_DEFAULT="/home/temidaradev/models/qwen4-35b-a3b/Qwen4-35B-A3B-Uncensored-AD-Q4_K_M.gguf"
QWEN4_DRAFT_DEFAULT="/home/temidaradev/models/qwen4-35b-a3b/Qwen4-35B-A3B-DFlash2-Q4_K_M.gguf"
FLINT_MODEL_DEFAULT="/home/temidaradev/models/flint-v1.1/Flint-v1.1-F4.gguf"

EXTRA_ARGS=()
export GGML_VK_DISABLE_COOPMAT=1

case "${PRESET}" in
  qwen4-256k|qwen4-mtp)
    MODEL="${MODEL:-${QWEN4_MODEL_DEFAULT}}"
    ALIAS="${ALIAS:-qwen4-35b-a3b-uncensored}"
    CTX="${CTX:-262144}"
    KV_TYPE="${KV_TYPE:-q8_0}"
    SPEC="${SPEC:-mtp}"
    SPEC_N_MAX="${SPEC_N_MAX:-2}"
    EXTRA_ARGS+=(
      --load-mode none
      -ot "per_layer_token_embd=CPU"
      --temp 1.0 --top-p 0.95 --top-k 20 --min-p 0.0
    )
    ;;
  qwen4-dflash2)
    MODEL="${MODEL:-${QWEN4_MODEL_DEFAULT}}"
    DRAFT="${DRAFT:-${QWEN4_DRAFT_DEFAULT}}"
    ALIAS="${ALIAS:-qwen4-35b-a3b-uncensored}"
    CTX="${CTX:-262144}"
    KV_TYPE="${KV_TYPE:-q8_0}"
    SPEC="${SPEC:-dflash2}"
    SPEC_N_MAX="${SPEC_N_MAX:-3}"
    EXTRA_ARGS+=(
      --load-mode none
      -ot "per_layer_token_embd=CPU"
      --temp 1.0 --top-p 0.95 --top-k 20 --min-p 0.0
    )
    ;;
  qwen4-512k)
    MODEL="${MODEL:-${QWEN4_MODEL_DEFAULT}}"
    ALIAS="${ALIAS:-qwen4-35b-a3b-uncensored}"
    CTX="${CTX:-524288}"
    KV_TYPE="${KV_TYPE:-q4_0}"
    SPEC="${SPEC:-mtp}"
    SPEC_N_MAX="${SPEC_N_MAX:-2}"
    EXTRA_ARGS+=(
      --load-mode none
      -ot "per_layer_token_embd=CPU"
      --temp 1.0 --top-p 0.95 --top-k 20 --min-p 0.0
    )
    ;;
  flint-256k|flint)
    MODEL="${MODEL:-${FLINT_MODEL_DEFAULT}}"
    ALIAS="${ALIAS:-flint-v1.1}"
    CTX="${CTX:-262144}"
    KV_TYPE="${KV_TYPE:-q8_0}"
    SPEC="${SPEC:-ngram-mod}"
    export GGML_VK_DISABLE_FUSION=1
    export GGML_VK_DISABLE_CODEGEN=1
    EXTRA_ARGS+=(
      --load-mode none
      --spec-type ngram-mod
      --temp 1.0 --top-p 0.95 --top-k 20 --min-p 0.0
    )
    ;;
  *)
    echo "Unknown preset: ${PRESET}" >&2
    echo "Valid presets: qwen4-256k (default), qwen4-mtp, qwen4-512k, flint-256k" >&2
    exit 1
    ;;
esac

if [[ "${PRESET}" == qwen4* ]]; then
  case "${SPEC}" in
    dflash2)
      if [[ -f "${DRAFT:-}" ]]; then
        EXTRA_ARGS+=(-md "${DRAFT}" -ngld 99 --spec-type draft-dflash2 --spec-draft-n-max "${SPEC_N_MAX}")
      else
        echo "[serve_thinkpad.sh] Warning: DFlash2 draft not found at ${DRAFT:-}, falling back to draft-mtp" >&2
        EXTRA_ARGS+=(--spec-type draft-mtp --spec-draft-n-max 2 -ctkd "${KV_TYPE}" -ctvd "${KV_TYPE}")
      fi
      ;;
    mtp)
      EXTRA_ARGS+=(--spec-type draft-mtp --spec-draft-n-max "${SPEC_N_MAX}" -ctkd "${KV_TYPE}" -ctvd "${KV_TYPE}")
      ;;
    off|none)
      ;;
    *)
      echo "Unknown SPEC=${SPEC} (expected dflash2, mtp, or off)" >&2
      exit 1
      ;;
  esac
fi

if [[ ! -x "${LLAMA_SERVER}" ]]; then
  echo "llama-server not found at ${LLAMA_SERVER}" >&2
  exit 1
fi
if [[ ! -f "${MODEL}" ]]; then
  echo "Model file not found: ${MODEL}" >&2
  exit 1
fi

echo "[serve_thinkpad.sh] Launching llama-server (ThinkPad Arc 140T Vulkan UMA)"
echo "  Preset : ${PRESET} (alias: ${ALIAS}, spec: ${SPEC:-none})"
echo "  Model  : ${MODEL}"
echo "  Bind   : http://${HOST}:${PORT} (OpenAI /v1/chat/completions, Anthropic /v1/messages, /metrics)"
echo "  Flags  : GGML_VK_DISABLE_COOPMAT=1 -ngl 999 -fa on -ctk ${KV_TYPE} -ctv ${KV_TYPE} -c ${CTX} -b ${BATCH} -ub ${UBATCH} -t ${THREADS} (P-cores 0-5)"

exec "${LLAMA_SERVER}" \
  -m "${MODEL}" \
  --alias "${ALIAS}" \
  --host "${HOST}" \
  --port "${PORT}" \
  -dev Vulkan0 \
  -ngl 999 \
  -fit off \
  -fa on \
  -ctk "${KV_TYPE}" \
  -ctv "${KV_TYPE}" \
  -c "${CTX}" \
  -np "${SLOTS}" \
  -b "${BATCH}" \
  -ub "${UBATCH}" \
  -t "${THREADS}" \
  -tb "${THREADS}" \
  --cpu-range 0-5 \
  --cpu-strict 1 \
  --metrics \
  --jinja \
  "${EXTRA_ARGS[@]}"
