#!/usr/bin/env bash
set -euo pipefail

# Optional Phase 5 Template: ggml-rpc-server for heterogeneous sharding across LAN
# Exposes this desktop's Intel Arc B580 (Vulkan0) on TCP port 50052 so another host
# (e.g. Apple M4 Pro MacBook Pro) can offload layers here via:
#   llama-server --rpc 192.168.1.52:50052 ...
#
# SECURITY NOTE: ggml-rpc-server has NO built-in authentication. Only run on a trusted LAN
# or restrict TCP port 50052 to your lab subnet / WireGuard interface in NixOS firewall.

LAB_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
RPC_SERVER="${LAB_DIR}/llama.cpp/build/bin/ggml-rpc-server"

HOST="${RPC_HOST:-0.0.0.0}"
PORT="${RPC_PORT:-50052}"
DEVICE="${RPC_DEVICE:-Vulkan0}"
THREADS="${RPC_THREADS:-8}"

if [[ ! -x "${RPC_SERVER}" ]]; then
  echo "ggml-rpc-server not found at ${RPC_SERVER}. Rebuild llama.cpp with -DGGML_RPC=ON." >&2
  exit 1
fi

echo "[rpc-server.sh] Starting ggml-rpc-server on ${HOST}:${PORT} (device=${DEVICE}, threads=${THREADS})"
exec "${RPC_SERVER}" \
  -H "${HOST}" \
  -p "${PORT}" \
  -d "${DEVICE}" \
  -t "${THREADS}" \
  -c
