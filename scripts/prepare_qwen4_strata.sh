#!/usr/bin/env bash
# Prepare a local Qwen4-35B-A3B GGUF (single-file or multi-shard) for Strata SYCL
# with zero extra model downloads:
#   1. Split 41-layer GGUF into 40-layer trunk view (byte-exact tensor slices)
#   2. Pack dense weights + tokenizer + native expert index into pack-trunk40/
#   3. Install calibrated 40x256 expert ranking profile (expert-profile.bin)
#   4. Pack blk.40 MTP speculative draft layer into mtp-rt-blk40/ (native quants)
set -euo pipefail

REPO_DIR="$(cd "$(dirname "$0")/.." && pwd)"
STRATA_TOOLS="$REPO_DIR/Strata/terminal/tools"
STRATA_DATA="$REPO_DIR/Strata/terminal/data"

if [[ -n "${1:-}" ]]; then
  SRC_GGUF="$1"
elif [[ -f "/home/temidaradev/models/qwen4-35b-a3b/Qwen4-35B-A3B-Uncensored-AD-Q4_K_M.gguf" ]]; then
  SRC_GGUF="/home/temidaradev/models/qwen4-35b-a3b/Qwen4-35B-A3B-Uncensored-AD-Q4_K_M.gguf"
else
  SRC_GGUF="/home/temidaradev/models/qwen4/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf"
fi

OUT_DIR="${2:-/home/temidaradev/models/qwen4-strata}"

if [[ ! -f "$SRC_GGUF" ]]; then
  echo "ERROR: Source Qwen4 GGUF not found: $SRC_GGUF" >&2
  exit 1
fi

mkdir -p "$OUT_DIR"

TRUNK_GGUF="$OUT_DIR/qwen4-35b-a3b-trunk40.gguf"
PACK_DIR="$OUT_DIR/pack-trunk40"
PROFILE_BIN="$OUT_DIR/expert-profile.bin"
MTP_DIR="$OUT_DIR/mtp-rt-blk40"

if [[ ! -f "$TRUNK_GGUF" ]]; then
  echo "[1/4] Splitting 40-layer trunk GGUF -> $TRUNK_GGUF"
  python3 "$STRATA_TOOLS/qwen4_split_gguf.py" \
    --gguf "$SRC_GGUF" \
    --out "$TRUNK_GGUF"
else
  echo "[1/4] Trunk GGUF already exists: $TRUNK_GGUF"
fi

echo "[2/4] Packing trunk + tokenizer -> $PACK_DIR"
python3 "$STRATA_TOOLS/iq_pack.py" \
  --gguf "$TRUNK_GGUF" \
  --out "$PACK_DIR" \
  --compat-bf16

if [[ -f "$STRATA_DATA/qwen4_strp_ranks.bin" ]]; then
  echo "[3/4] Installing calibrated Qwen4 40x256 expert profile -> $PROFILE_BIN"
  cp -f "$STRATA_DATA/qwen4_strp_ranks.bin" "$PROFILE_BIN"
else
  echo "[3/4] Generating uniform 40x256 expert profile -> $PROFILE_BIN"
  python3 "$STRATA_TOOLS/make_profile.py" \
    --no-base \
    --n-layer 40 \
    --n-expert 256 \
    --out "$PROFILE_BIN"
fi

echo "[4/4] Packing in-file blk.40 MTP drafter (native quants) -> $MTP_DIR"
python3 "$STRATA_TOOLS/qwen4_mtp_rt.py" \
  --gguf "$SRC_GGUF" \
  --out "$MTP_DIR" \
  --experts native

if [[ -f "$STRATA_DATA/draft_vocab.bin" ]]; then
  cp -f "$STRATA_DATA/draft_vocab.bin" "$MTP_DIR/draft_vocab.bin"
  echo "      Copied draft_vocab.bin -> $MTP_DIR/draft_vocab.bin"
fi

echo "[done] Qwen4 Strata artifacts ready in $OUT_DIR:"
ls -lh "$OUT_DIR" "$PACK_DIR" "$MTP_DIR"
