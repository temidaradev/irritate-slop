#!/usr/bin/env bash
# Build the isolated Intel oneAPI SYCL Docker dev image and compile Strata
# with Qwen4-35B-A3B geometry (`q4_lite`) ahead-of-time for Arc B580 (`bmg-g21`).
set -euo pipefail

REPO_DIR="$(cd "$(dirname "$0")/.." && pwd)"
STRATA_DIR="$REPO_DIR/Strata"
IMAGE="${STRATA_SYCL_IMAGE:-strata-sycl-dev}"
AOT="${AOT:-bmg-g21}"
GEOMETRY="${STRATA_GEOMETRY:-q4_lite}"
BUILD_SUBDIR="${STRATA_BUILD_SUBDIR:-build-sycl-q4lite}"
JOBS="${JOBS:-8}"

if [[ ! -d "$STRATA_DIR/engine/sycl" ]]; then
  echo "ERROR: Strata checkout missing at $STRATA_DIR" >&2
  echo "Clone it first: git clone --depth 1 https://github.com/Niko1221/Strata.git $STRATA_DIR" >&2
  exit 1
fi

echo "[1/2] Building Docker image $IMAGE (Intel oneAPI 2026.1 + Level Zero + Ninja)"
docker build -t "$IMAGE" "$STRATA_DIR/engine/sycl/tools"

echo "[2/2] Compiling Strata SYCL AOT=$AOT STRATA_GEOMETRY=$GEOMETRY (jobs=$JOBS)"
docker run --rm \
  -u "$(id -u):$(id -g)" \
  -v "$REPO_DIR:/work" \
  -e AOT="$AOT" \
  -e STRATA_GEOMETRY="$GEOMETRY" \
  -e REPO=/work/Strata \
  -e BUILD_DIR="/work/Strata/$BUILD_SUBDIR" \
  -e JOBS="$JOBS" \
  "$IMAGE" \
  "cd /work/Strata && bash engine/sycl/tools/build.sh strata"

ls -lh "$STRATA_DIR/$BUILD_SUBDIR/strata"
