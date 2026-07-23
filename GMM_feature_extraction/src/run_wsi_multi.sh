#!/usr/bin/env bash
# Tokenize private datasets (Renal / Gastric / Ov04) at all encoders in parallel.
# Configure paths via env vars before running.

PRIVATE_FEA_ROOT="${PRIVATE_FEA_ROOT:-/path/to/Private}"     # contains {Gastric,Renal,Ov04}/<encoder> input dirs
PROTOTYPE_ROOT="${PROTOTYPE_ROOT:-../GTEx-TCGA-prototypes/GTEx_TCGA_merged_output_more/}"
TISSUE="${TISSUE:-Gastric}"                                   # one of Gastric / Renal / Ov04
VERSION="${VERSION:-more_version}"

for ENC in conch; do
    # Vision-encoder source dirs are lowercased on disk; PathGen_CLIP keeps original casing.
    case "$ENC" in
        conch)        SUBDIR=conch ;;
        MUSK)         SUBDIR=musk ;;
        uni_v1)       SUBDIR=uni ;;
        PathGen_CLIP) SUBDIR=PathGen_CLIP ;;
    esac

    python wsi_single_demo.py --encoder "$ENC" --version "$VERSION" \
        --data_path "${PRIVATE_FEA_ROOT}/${TISSUE}/${SUBDIR}" \
        --out_path "${PRIVATE_FEA_ROOT}/${TISSUE}/${SUBDIR}_gmm" \
        --batch_size 4096 --scale_order "0_1024,1_512,1_1024" \
        --prototype_root "$PROTOTYPE_ROOT" &
done

wait
