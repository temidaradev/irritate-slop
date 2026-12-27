#!/usr/bin/env bash
set -euo pipefail

# Phase 4 Hybrid 30B-35B MoE Tuning Sweep (Arc B580 Vulkan + Ryzen 7 7800X3D AVX-512)
#
# Usage:
#   ./scripts/sweep_moe.sh /path/to/model.gguf <total_moe_layers> [fine_start_n]
#
# Example (40-layer 30B-A3B or 35B-A3B Q4_K_M):
#   ./scripts/sweep_moe.sh ~/models/Qwen3-30B-A3B-Q4_K_M.gguf 48
#
# Method:
#   1. Baseline all routed experts on CPU (--n-cpu-moe <total_layers>), comparing -t 6 vs -t 8.
#   2. Coarse sweep --n-cpu-moe downward in steps of 4 while logging Vulkan0 VRAM & host RAM/swap.
#   3. Optional fine sweep in steps of 2 around the safe <=10-10.5 GiB total B580 VRAM knee.

if [[ $# -lt 2 ]]; then
  echo "Usage: $0 <model.gguf> <total_layers> [min_ncmoe]" >&2
  exit 1
fi

MODEL="$1"
TOTAL_LAYERS="$2"
MIN_NCMOE="${3:-16}"
STEP="${STEP:-4}"
REPS="${REPS:-3}"

LAB_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LLAMA_BENCH="${LAB_DIR}/llama.cpp/build/bin/llama-bench"

if [[ ! -x "${LLAMA_BENCH}" ]]; then
  echo "llama-bench not found at ${LLAMA_BENCH}" >&2
  exit 1
fi

echo "=== Hybrid MoE Sweep: $(basename "${MODEL}") ==="
echo "Host free memory snapshot:"
free -h
echo "B580 free VRAM snapshot:"
"${LLAMA_BENCH}" --list-devices 2>&1 | grep -E 'Vulkan0'

echo ""
echo "=== Stage 1: All Routed Experts on CPU (ncmoe=${TOTAL_LAYERS}), Thread Sweep (-t 6 vs -t 8) ==="
# Note: Never use -t 16 on Ryzen 7 7800X3D (SMT contention degrades single-CCD GMI3 bandwidth).
"${LLAMA_BENCH}" \
  -m "${MODEL}" \
  -dev Vulkan0 \
  -ngl 999 \
  -fa 1 \
  -ctk q8_0 \
  -ctv q8_0 \
  -b 2048 \
  -ub 2048 \
  -ncmoe "${TOTAL_LAYERS}" \
  -t 6,8 \
  -p 512 \
  -n 128 \
  -r "${REPS}"

echo ""
echo "=== Stage 2: Coarse --n-cpu-moe Sweep (step -${STEP}, target total GPU VRAM <= 10-10.5 GiB) ==="
echo "Watch for a sudden tg128 cliff — Battlemage silently spills VRAM >12 GiB over PCIe into RAM!"
BEST_THREADS="${BEST_THREADS:-8}"

for (( n = TOTAL_LAYERS - STEP; n >= MIN_NCMOE; n -= STEP )); do
  echo ""
  echo "--- Testing --n-cpu-moe ${n} (t=${BEST_THREADS}) ---"
  free -m | awk 'NR==1 || NR==2 || NR==3 {print "  [RAM/Swap]", $0}'
  "${LLAMA_BENCH}" \
    -m "${MODEL}" \
    -dev Vulkan0 \
    -ngl 999 \
    -fa 1 \
    -ctk q8_0 \
    -ctv q8_0 \
    -b 2048 \
    -ub 2048 \
    -ncmoe "${n}" \
    -t "${BEST_THREADS}" \
    -p 512 \
    -n 128 \
    -r "${REPS}" \
    -v 2>&1 | grep -E '^\||using device|model buffer size|KV buffer size|compute buffer size|t/s'
done

echo ""
echo "Sweep complete. To refine around your best knee N_BEST with step 2, run:"
echo "  STEP=2 $0 \"${MODEL}\" \$((N_BEST + 4)) \$((N_BEST - 4))"
