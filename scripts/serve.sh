#!/usr/bin/env bash
set -euo pipefail

# Reproducible LAN OpenAI-compatible inference server for Intel Arc B580 + Ryzen 7 7800X3D
# Usage:
#   ./scripts/serve.sh                     # default preset: qwen35-9b (VRAM-resident)
#   ./scripts/serve.sh gemma4-12b          # Gemma-4-12B-QAT-Q4_0 (VRAM-resident)
#   ./scripts/serve.sh qwen4-35b           # Qwen4-35B-A3B 32K fast hybrid (10L GPU + q8_0 KV + MTP)
#   ./scripts/serve.sh qwen4-384k          # Qwen4-35B-A3B 384K max lossless q8_0 KV (Autolith coding)
#   ./scripts/serve.sh qwen4-maxctx        # Qwen4-35B-A3B 640K absolute max safe context (q4_0 KV + MTP)
#   ./scripts/serve.sh moe /path/to/model.gguf 32   # Generic hybrid MoE with --n-cpu-moe 32
#
# Environment overrides:
#   HOST=0.0.0.0 PORT=8080 CTX=32768 THREADS=8 BATCH=2048 UBATCH=2048 RPC_SERVERS=""

LAB_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LLAMA_SERVER="${LAB_DIR}/llama.cpp/build/bin/llama-server"

PRESET="${1:-qwen35-9b}"
HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-8080}"
THREADS="${THREADS:-8}"        # 7800X3D rule: 6 or 8 physical cores only (never 16 SMT)
SLOTS="${SLOTS:-1}"            # Explicit -np avoids default 4-slot KV multiplication on 12 GiB B580
BATCH="${BATCH:-2048}"
KV_TYPE="${KV_TYPE:-q8_0}"
RPC_SERVERS="${RPC_SERVERS:-}" # e.g. "192.168.1.50:50052" for MacBook M4 Pro sharding

EXTRA_ARGS=()

case "${PRESET}" in
  qwen35-9b)
    MODEL="${MODEL:-/home/temidaradev/.lmstudio/models/lmstudio-community/Qwen3.5-9B-GGUF/Qwen3.5-9B-Q4_K_M.gguf}"
    ALIAS="${ALIAS:-qwen3.5-9b}"
    CTX="${CTX:-32768}"
    UBATCH="${UBATCH:-512}"
    ;;
  gemma4-12b)
    MODEL="${MODEL:-/home/temidaradev/.lmstudio/models/lmstudio-community/gemma-4-12B-it-QAT-GGUF/gemma-4-12B-it-QAT-Q4_0.gguf}"
    ALIAS="${ALIAS:-gemma-4-12b}"
    # Gemma-4 12B weights take ~6.5 GiB VRAM; keep ctx modest on active desktop to stay <=10.5 GiB total VRAM
    CTX="${CTX:-16384}"
    UBATCH="${UBATCH:-512}"
    ;;
  qwen4-35b)
    MODEL="${MODEL:-/home/temidaradev/models/qwen4/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf}"
    ALIAS="${ALIAS:-qwen4-35b-a3b}"
    CTX="${CTX:-32768}"
    UBATCH="${UBATCH:-2048}"
    MTP="${MTP:-on}"
    # Tuned for Arc B580 (<=10.5 GiB total VRAM w/ active desktop):
    # Offload 10 smaller lower Q4_K expert layers (blk.0..9, 464 MiB/L) to Vulkan0,
    # keep blk.10..40 experts and 10.7 GiB per_layer_token_embd lookup table on CPU mmap.
    EXTRA_ARGS+=(
      --load-mode mmap
      -ot "per_layer_token_embd=CPU,blk\.([123][0-9]|40)\.ffn_.*exps=CPU"
      --temp 1.0 --top-p 0.95 --top-k 20 --min-p 0.0
    )
    if [[ "${MTP}" == "on" ]]; then
      EXTRA_ARGS+=(--spec-type draft-mtp --spec-draft-n-max "${MTP_N_MAX:-2}" -ctkd "${KV_TYPE}" -ctvd "${KV_TYPE}")
    fi
    ;;
  qwen4-384k)
    MODEL="${MODEL:-/home/temidaradev/models/qwen4/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf}"
    ALIAS="${ALIAS:-qwen4-35b-a3b}"
    CTX="${CTX:-393216}"
    UBATCH="${UBATCH:-512}"
    KV_TYPE="${KV_TYPE:-q8_0}"
    MTP="${MTP:-on}"
    # Max safe lossless q8_0 KV context on 12 GiB Arc B580 (~10.43 GiB total VRAM, ~1.5 GiB free).
    # Keeps all routed MoE experts + PLE on CPU mmap so VRAM goes to 384K KV cache + attention.
    EXTRA_ARGS+=(
      --load-mode mmap
      -ot "per_layer_token_embd=CPU,blk\..*\.ffn_.*exps=CPU"
      --temp 1.0 --top-p 0.95 --top-k 20 --min-p 0.0
    )
    if [[ "${MTP}" == "on" ]]; then
      EXTRA_ARGS+=(--spec-type draft-mtp --spec-draft-n-max "${MTP_N_MAX:-2}" -ctkd "${KV_TYPE}" -ctvd "${KV_TYPE}")
    fi
    ;;
  qwen4-maxctx)
    MODEL="${MODEL:-/home/temidaradev/models/qwen4/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf}"
    ALIAS="${ALIAS:-qwen4-35b-a3b}"
    CTX="${CTX:-655360}"
    UBATCH="${UBATCH:-512}"
    KV_TYPE="q4_0"
    MTP="${MTP:-on}"
    # Absolute max safe context on 12 GiB Arc B580: 640K tokens (~10.13 GiB total VRAM, ~1.8 GiB free).
    # Pass CTX=524288 for 512K with ~3.0 GiB free headroom (~42.9 tok/s warm decode).
    EXTRA_ARGS+=(
      --load-mode mmap
      -ot "per_layer_token_embd=CPU,blk\..*\.ffn_.*exps=CPU"
      --temp 1.0 --top-p 0.95 --top-k 20 --min-p 0.0
    )
    if [[ "${MTP}" == "on" ]]; then
      EXTRA_ARGS+=(--spec-type draft-mtp --spec-draft-n-max "${MTP_N_MAX:-2}" -ctkd "${KV_TYPE}" -ctvd "${KV_TYPE}")
    fi
    ;;
  moe)
    MODEL="${2:-${MODEL:-}}"
    N_CPU_MOE="${3:-${N_CPU_MOE:-}}"
    ALIAS="${ALIAS:-moe-hybrid}"
    CTX="${CTX:-32768}"
    UBATCH="${UBATCH:-2048}"
    if [[ -z "${MODEL}" ]]; then
      echo "Usage: $0 moe /path/to/model.gguf [n_cpu_moe | all]" >&2
      exit 1
    fi
    if [[ -z "${N_CPU_MOE}" || "${N_CPU_MOE}" == "all" ]]; then
      EXTRA_ARGS+=(--cpu-moe)
    else
      EXTRA_ARGS+=(--n-cpu-moe "${N_CPU_MOE}")
    fi
    ;;
  *)
    # Allow passing a direct GGUF path as $1
    if [[ -f "${PRESET}" ]]; then
      MODEL="${PRESET}"
      ALIAS="${ALIAS:-$(basename "${MODEL}" .gguf)}"
      CTX="${CTX:-32768}"
      UBATCH="${UBATCH:-512}"
    else
      echo "Unknown preset or missing file: ${PRESET}" >&2
      echo "Valid presets: qwen35-9b | gemma4-12b | moe </path/to/model.gguf> [n_cpu_moe]" >&2
      exit 1
    fi
    ;;
esac

if [[ ! -x "${LLAMA_SERVER}" ]]; then
  echo "llama-server not found at ${LLAMA_SERVER}. Build Phase 3 first." >&2
  exit 1
fi

if [[ ! -f "${MODEL}" ]]; then
  echo "Model file not found: ${MODEL}" >&2
  exit 1
fi

if [[ -n "${RPC_SERVERS}" ]]; then
  EXTRA_ARGS+=(--rpc "${RPC_SERVERS}")
fi

echo "[serve.sh] Launching llama-server"
echo "  Preset : ${PRESET} (alias: ${ALIAS})"
echo "  Model  : ${MODEL}"
echo "  Bind   : http://${HOST}:${PORT} (OpenAI API: /v1/chat/completions, Telemetry: /metrics)"
echo "  Device : Vulkan0 (Arc B580) | Threads: ${THREADS} (pinned to physical cores 0-7) | Slots: ${SLOTS}"
echo "  Flags  : -ngl 999 -fit off -fa on -ctk ${KV_TYPE} -ctv ${KV_TYPE} -c ${CTX} -np ${SLOTS} -b ${BATCH} -ub ${UBATCH}"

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
  --cpu-range 0-7 \
  --cpu-strict 1 \
  --metrics \
  --jinja \
  "${EXTRA_ARGS[@]}"
