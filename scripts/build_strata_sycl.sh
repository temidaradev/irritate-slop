#!/usr/bin/env bash
# Build the isolated Intel oneAPI SYCL Docker dev image and compile Strata
# with Qwen4-35B-A3B geometry (`q4_lite`).
# Auto-detects Intel GPU target:
#   - Arc B580 (`8086:e20b` / Battlemage): AOT=bmg-g21, I8_ESIMD=AUTO, build-sycl-q4lite
#   - Arc 140T (`8086:7d51` / Xe-LPG+ UMA): AOT="" (SPIR-V JIT), I8_ESIMD=OFF, build-sycl-q4lite-igpu
set -euo pipefail

REPO_DIR="$(cd "$(dirname "$0")/.." && pwd)"
STRATA_DIR="$REPO_DIR/Strata"
IMAGE="${STRATA_SYCL_IMAGE:-strata-sycl-dev}"
GEOMETRY="${STRATA_GEOMETRY:-q4_lite}"

IS_IGPU=0
if lspci -n 2>/dev/null | grep -qiE '8086:(7d51|7d55|7dd5|64a0|64b0)'; then
  IS_IGPU=1
fi

if (( IS_IGPU )); then
  AOT="${AOT-}"
  I8_ESIMD="${I8_ESIMD:-OFF}"
  BUILD_SUBDIR="${STRATA_BUILD_SUBDIR:-build-sycl-q4lite-igpu}"
  JOBS="${JOBS:-10}"
else
  AOT="${AOT-bmg-g21}"
  I8_ESIMD="${I8_ESIMD:-AUTO}"
  BUILD_SUBDIR="${STRATA_BUILD_SUBDIR:-build-sycl-q4lite}"
  JOBS="${JOBS:-8}"
fi

if [[ ! -d "$STRATA_DIR/engine/sycl" ]]; then
  echo "ERROR: Strata checkout missing at $STRATA_DIR" >&2
  echo "Clone it first: git clone --depth 1 https://github.com/Niko1221/Strata.git $STRATA_DIR" >&2
  exit 1
fi

echo "[1/2] Building Docker image $IMAGE (Intel oneAPI + Level Zero + Ninja)"
docker build --network=host -t "$IMAGE" "$STRATA_DIR/engine/sycl/tools"

echo "[2/2] Compiling Strata SYCL AOT='${AOT}' I8_ESIMD=${I8_ESIMD} STRATA_GEOMETRY=${GEOMETRY} BUILD=${BUILD_SUBDIR} (jobs=${JOBS})"
docker run --rm \
  -u "$(id -u):$(id -g)" \
  -v "$REPO_DIR:/work" \
  -e AOT="$AOT" \
  -e I8_ESIMD="$I8_ESIMD" \
  -e STRATA_GEOMETRY="$GEOMETRY" \
  -e REPO=/work/Strata \
  -e BUILD_DIR="/work/Strata/$BUILD_SUBDIR" \
  -e JOBS="$JOBS" \
  "$IMAGE" \
  "cd /work/Strata && bash engine/sycl/tools/build.sh strata"

ls -lh "$STRATA_DIR/$BUILD_SUBDIR/strata"
