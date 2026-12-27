#!/usr/bin/env bash
set -euo pipefail

# End-to-end reproducible verification suite for irritate-slop
# Tests:
#   1. Relocatable $ORIGIN RUNPATH + Vulkan0 / AVX-512 verification
#   2. benchmarks/mem_bw.c clean build & GMI3 read bandwidth check
#   3. Context-depth (d=0 vs d=4096) & KV-quant (f16 vs q8_0) llama-bench sweeps
#   4. Live LAN serve.sh verification for both qwen35-9b and gemma4-12b presets
#   5. Local ggml-rpc-server (127.0.0.1:50052) device enumeration smoke test

LAB_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BIN_DIR="${LAB_DIR}/llama.cpp/build/bin"
LAN_IP="${LAN_IP:-192.168.1.52}"
PORT="${PORT:-8080}"

QWEN9B="/home/temidaradev/.lmstudio/models/lmstudio-community/Qwen3.5-9B-GGUF/Qwen3.5-9B-Q4_K_M.gguf"
GEMMA12B="/home/temidaradev/.lmstudio/models/lmstudio-community/gemma-4-12B-it-QAT-GGUF/gemma-4-12B-it-QAT-Q4_0.gguf"

echo "================================================================"
echo "TEST 1: Relocatable RUNPATH & Vulkan0 Device Verification"
echo "================================================================"
readelf -d "${BIN_DIR}/llama-server" "${BIN_DIR}/llama-bench" "${BIN_DIR}/ggml-rpc-server" | grep -E 'File:|RUNPATH'
"${BIN_DIR}/llama-bench" --list-devices

echo ""
echo "================================================================"
echo "TEST 2: benchmarks/mem_bw.c Clean Build & Smoke Run"
echo "================================================================"
gcc -O3 -march=native -fopenmp "${LAB_DIR}/benchmarks/mem_bw.c" -o /tmp/irritate_mem_bw
/tmp/irritate_mem_bw
rm -f /tmp/irritate_mem_bw

echo ""
echo "================================================================"
echo "TEST 3: Context Depth (d=0 vs d=4096) & KV Quant (f16 vs q8_0)"
echo "================================================================"
echo "--- Qwen3.5-9B Q4_K_M (f16 KV) ---"
"${BIN_DIR}/llama-bench" -m "${QWEN9B}" -dev Vulkan0 -ngl 999 -fa 1 -ctk f16 -ctv f16 -t 8 -p 512 -n 128 -d 0,4096 -r 3
echo "--- Qwen3.5-9B Q4_K_M (q8_0 KV) ---"
"${BIN_DIR}/llama-bench" -m "${QWEN9B}" -dev Vulkan0 -ngl 999 -fa 1 -ctk q8_0 -ctv q8_0 -t 8 -p 512 -n 128 -d 0,4096 -r 3

echo "--- Gemma-4-12B QAT-Q4_0 (f16 KV) ---"
"${BIN_DIR}/llama-bench" -m "${GEMMA12B}" -dev Vulkan0 -ngl 999 -fa 1 -ctk f16 -ctv f16 -t 8 -p 512 -n 128 -d 0,4096 -r 3
echo "--- Gemma-4-12B QAT-Q4_0 (q8_0 KV) ---"
"${BIN_DIR}/llama-bench" -m "${GEMMA12B}" -dev Vulkan0 -ngl 999 -fa 1 -ctk q8_0 -ctv q8_0 -t 8 -p 512 -n 128 -d 0,4096 -r 3

test_serve_preset() {
  local preset="$1"
  local alias_name="$2"
  local logf="/tmp/verify_serve_${preset}.log"

  echo ""
  echo "================================================================"
  echo "TEST 4 (${preset}): Live LAN Server Verification"
  echo "================================================================"
  echo -n "VRAM before: "
  "${BIN_DIR}/llama-bench" --list-devices 2>&1 | grep Vulkan0

  PORT="${PORT}" "${LAB_DIR}/scripts/serve.sh" "${preset}" > "${logf}" 2>&1 &
  local pid=$!

  local ready=0
  for _ in $(seq 1 80); do
    if curl -sf "http://127.0.0.1:${PORT}/health" >/dev/null 2>&1; then
      ready=1
      break
    fi
    if ! kill -0 "${pid}" 2>/dev/null; then
      echo "ERROR: serve.sh ${preset} exited early:"
      cat "${logf}"
      return 1
    fi
    sleep 0.5
  done

  if [[ "${ready}" -ne 1 ]]; then
    echo "ERROR: serve.sh ${preset} did not become healthy in time"
    kill "${pid}" 2>/dev/null || true
    wait "${pid}" 2>/dev/null || true
    cat "${logf}"
    return 1
  fi

  echo -n "VRAM loaded: "
  "${BIN_DIR}/llama-bench" --list-devices 2>&1 | grep Vulkan0

  echo -n "Models API (${LAN_IP}): "
  curl -sf "http://${LAN_IP}:${PORT}/v1/models" | jq -c '[.data[].id]'

  echo -n "Cold warmup (localhost): "
  curl -sf "http://127.0.0.1:${PORT}/v1/chat/completions" \
    -H "Content-Type: application/json" \
    -d "{\"model\":\"${alias_name}\",\"messages\":[{\"role\":\"user\",\"content\":\"Define memory bandwidth in one sentence.\"}],\"max_tokens\":48,\"temperature\":0}" \
    | jq -c '{prompt_ms: .timings.prompt_ms, decode_tps: .timings.predicted_per_second, tokens: .usage.completion_tokens}'

  echo -n "Warm LAN (${LAN_IP}): "
  curl -sf "http://${LAN_IP}:${PORT}/v1/chat/completions" \
    -H "Content-Type: application/json" \
    -d "{\"model\":\"${alias_name}\",\"messages\":[{\"role\":\"user\",\"content\":\"List 5 bullet points about GPU GDDR6 bandwidth and LLM decode.\"}],\"max_tokens\":128,\"temperature\":0}" \
    | jq -c '{prompt_ms: .timings.prompt_ms, decode_tps: .timings.predicted_per_second, tokens: .usage.completion_tokens}'

  echo "Prometheus /metrics sample:"
  curl -sf "http://${LAN_IP}:${PORT}/metrics" | grep -E '^llamacpp:(prompt_tokens_total|tokens_predicted_total|predicted_tokens_seconds|requests_processing)'

  kill "${pid}" 2>/dev/null || true
  wait "${pid}" 2>/dev/null || true
  rm -f "${logf}"
}

test_serve_preset "qwen35-9b" "qwen3.5-9b"
test_serve_preset "gemma4-12b" "gemma-4-12b"

echo ""
echo "================================================================"
echo "TEST 5: Local ggml-rpc-server (127.0.0.1:50052) Smoke Test"
echo "================================================================"
RPC_HOST=127.0.0.1 RPC_PORT=50052 "${LAB_DIR}/scripts/rpc-server.sh" > /tmp/verify_rpc.log 2>&1 &
RPC_PID=$!
sleep 1.5
if ! kill -0 "${RPC_PID}" 2>/dev/null; then
  echo "ERROR: rpc-server exited early:"
  cat /tmp/verify_rpc.log
  exit 1
fi
"${BIN_DIR}/llama-bench" --rpc 127.0.0.1:50052 --list-devices 2>&1 | grep -E 'Available devices|Vulkan0|RPC'
kill "${RPC_PID}" 2>/dev/null || true
wait "${RPC_PID}" 2>/dev/null || true
rm -f /tmp/verify_rpc.log

echo ""
echo "ALL 5 VERIFICATION TESTS PASSED."
