#!/usr/bin/env bash
set -euo pipefail

# ------------------------------------------------------------
# Run single-WSI tokenization (prob|mean|cov) at 3 scales
# Uses per-scale prototype discovery by naming rule or explicit overrides.
# Expects wsi_single_demo.py in the SAME directory.
# ------------------------------------------------------------
# Usage (positional args):
#   ./run_wsi_single.sh <ENCODER> <VERSION> <DATA_PATH> <OUT_PATH> [<PROTO_ROOT>]
# Example:
#   ./run_wsi_single.sh \
#     MUSK more_version \
#     /data/mycase/ONE_WSI_DIR \
#     /data/mycase_out \
#     /path/to/protos_dir
#
# Environment overrides (optional):
#   TAU=1.0 BATCH_SIZE=4096 SCALE_ORDER=0_1024,1_512,1_1024 FLATTEN=1 \
#   PROJECT_HINT=<project-tag-substring>  # e.g. a TCGA project code if your protos are split per-project
#   PROTO_1024=/abs/path/prototypes_c32_*_1024_*.pkl \
#   PROTO_2048=/abs/path/prototypes_c16_*_2048_*.pkl \
#   PROTO_4096=/abs/path/prototypes_c8_*_4096_*.pkl \
#   ./run_wsi_single.sh ...
# ------------------------------------------------------------

ENCODER="${1:-MUSK}"
VERSION="${2:-more_version}"
DATA_PATH="${3:-/data/mycase/ONE_WSI_DIR}"
OUT_PATH="${4:-/data/mycase_out}"
PROTO_ROOT="${5:-}"  # optional

# Optional env vars with sane defaults
TAU="${TAU:-1.0}"
BATCH_SIZE="${BATCH_SIZE:-4096}"
SCALE_ORDER="${SCALE_ORDER:-0_1024,1_512,1_1024}"
FLATTEN="${FLATTEN:-1}"
PROJECT_HINT="${PROJECT_HINT:-}"
# Per-scale explicit paths (optional)
PROTO_1024="${PROTO_1024:-}"
PROTO_2048="${PROTO_2048:-}"
PROTO_4096="${PROTO_4096:-}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PY="${SCRIPT_DIR}/wsi_single_demo.py"

if [[ ! -f "$PY" ]]; then
  echo "[ERROR] Python script not found: $PY" >&2
  exit 1
fi

cmd=(
  python "$PY"
  --encoder "$ENCODER"
  --version "$VERSION"
  --data_path "$DATA_PATH"
  --out_path "$OUT_PATH"
  --tau "$TAU"
  --batch_size "$BATCH_SIZE"
  --scale_order "$SCALE_ORDER"
)

if [[ -n "$PROTO_ROOT" ]]; then
  cmd+=(--prototype_root "$PROTO_ROOT")
fi

if [[ -n "$PROJECT_HINT" ]]; then
  cmd+=(--project_hint "$PROJECT_HINT")
fi

if [[ -n "$PROTO_1024" ]]; then
  cmd+=(--proto_1024 "$PROTO_1024")
fi
if [[ -n "$PROTO_2048" ]]; then
  cmd+=(--proto_2048 "$PROTO_2048")
fi
if [[ -n "$PROTO_4096" ]]; then
  cmd+=(--proto_4096 "$PROTO_4096")
fi

# FLATTEN is on by default (FLATTEN=1); set FLATTEN=0 to disable.
if [[ "$FLATTEN" != "0" ]]; then
  cmd+=(--flatten)
fi

echo "[RUN] ${cmd[@]}"
"${cmd[@]}"
