#!/usr/bin/env bash
# Drop-in non-root `exe` wrapper for Strata's server_intel.py on NixOS + Arc B580 (xe).
# Isolates Intel oneAPI 2026.1 / Level Zero runtime inside `strata-sycl-dev` while
# keeping host files user-owned and mounting models read-only.
set -euo pipefail

REPO_DIR="$(cd "$(dirname "$0")/.." && pwd)"
STRATA_DIR="${STRATA_DIR:-$REPO_DIR/Strata}"
MODELS_DIR="${MODELS_DIR:-/home/temidaradev/models}"
CACHE_DIR="${STRATA_HOST_CACHE_DIR:-$HOME/.cache/strata}"
IMAGE="${STRATA_SYCL_IMAGE:-strata-sycl-dev}"
BIN_REL="${STRATA_SYCL_BIN:-build-sycl-q4lite/strata}"
NAME="${STRATA_SYCL_NAME:-strata-sycl-serve}"

mkdir -p "$CACHE_DIR"

# Detect host DRM group IDs dynamically so non-root container user has /dev/dri access
group_args=()
for dev in /dev/dri/card0 /dev/dri/renderD128; do
  if [[ -e "$dev" ]]; then
    gid="$(stat -c '%g' "$dev")"
    group_args+=(--group-add "$gid")
  fi
done

args=""
for a in "$@"; do
  args+=" $(printf '%q' "$a")"
done

# Default runtime invariants for Intel Arc B580 (xe) + Ryzen 7 7800X3D (8 physical cores):
# - STRATA_VERIFY_DEVICE_PLAN=1 & STRATA_VERIFY_NO_HOST=1: required on `xe` when experts stream
# - STRATA_STAGER_THREADS=8: match 8 physical cores (avoid SMT contention)
# - STRATA_MIRROR_DROP_CACHE=before: release Linux GGUF page cache before pinning RAM mirror
# - SYCL_CACHE_PERSISTENT=0: avoids Xe2 persistent JIT cache segfault
declare -A setting=(
  [STRATA_VERIFY_DEVICE_PLAN]=1
  [STRATA_VERIFY_NO_HOST]=1
  [STRATA_STAGER_THREADS]=8
  [STRATA_MIRROR_DROP_CACHE]=before
  [STRATA_CACHE_DIR]=/work/.strata-cache
  [SYCL_CACHE_PERSISTENT]=0
  [ONEAPI_DEVICE_SELECTOR]=level_zero:0
  [ZES_ENABLE_SYSMAN]=1
  [HOME]=/work/.strata-cache
)

while IFS='=' read -r -d '' k v; do
  case "$k" in
    STRATA_SYCL_ROOT|STRATA_SYCL_IMAGE|STRATA_SYCL_BIN|STRATA_SYCL_NAME|STRATA_SYCL_SHM|STRATA_SYCL_RUNNER|STRATA_HOST_CACHE_DIR|STRATA_DIR) ;;
    STRATA_*|ONEAPI_*|UR_*|IGC_*|SYCL_*|ZES_*|NEOReadDebugKeys|OverrideDefaultFP64Settings)
      setting[$k]="$v"
      ;;
  esac
done < <(env -0)

envs=()
for k in "${!setting[@]}"; do
  v="${setting[$k]}"
  # Treat STRATA_VERIFY_NO_HOST=0 as unset so both presence-checks and value-checks disable it
  if [[ "$k" == "STRATA_VERIFY_NO_HOST" && ( "$v" == "0" || -z "$v" ) ]]; then
    continue
  fi
  case "$v" in
    "") ;;
    *) envs+=(-e "$k=$v") ;;
  esac
done

shm_args=()
if [[ "${STRATA_SYCL_SHM:-1}" != "0" ]] && [[ -d /dev/shm ]]; then
  shm_args=(-v /dev/shm:/dev/shm)
fi

run_cmd="cd /work/Strata && exec ${BIN_REL}${args}"

docker rm -f "$NAME" >/dev/null 2>&1 || true

exec docker run --rm -i \
  --name "$NAME" \
  -u "$(id -u):$(id -g)" \
  "${group_args[@]}" \
  --device /dev/dri \
  --ipc=host \
  --ulimit memlock=-1 \
  --oom-score-adj 1000 \
  --stop-timeout 30 \
  --no-healthcheck \
  -v "$STRATA_DIR:/work/Strata" \
  -v "$MODELS_DIR:/models:ro" \
  -v "$CACHE_DIR:/work/.strata-cache" \
  "${shm_args[@]}" \
  "${envs[@]}" \
  "$IMAGE" \
  "$run_cmd"
