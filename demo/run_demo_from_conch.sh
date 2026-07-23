#!/bin/bash
#SBATCH -A <your-slurm-account>
#SBATCH -J alpaca_demo_from_conch
#SBATCH -o ./logs/log.%x.job_%j
#SBATCH --nodes=1
#SBATCH --cpus-per-task=16
#SBATCH --time=0-04:00:00
#SBATCH -p ampere
#SBATCH --gres=gpu:1

# Batch demo starting from CONCH features:
#   1. randomly sample slide/question pairs from a full-test CSV
#   2. generate per-slide GMM token features into WORK_DIR/gmm_features
#   3. run WPathVLM inference using the newly generated GMM features

module purge
module load cuda/11.8
module load cudnn/8.9_cuda-11.8

source /path/to/miniconda/etc/profile.d/conda.sh
conda activate pathllm

set -e

# ---------------------------------------------------------------------------
# Config — all paths overridable via env vars
# ---------------------------------------------------------------------------
CKPT_DIR=${CKPT_DIR:-/path/to/ckpt_dir}
CKPT=${CKPT:-${CKPT_DIR}/ckpt.bin}

# Open demo by default. For close QA, switch to a *_close.csv and
# DEMO_MODE=close-mc; Yes/No rows will be written as close-tf automatically.
FULLTEST_CSV=${FULLTEST_CSV:-${CKPT_DIR}/fulltest_open.csv}
DEMO_MODE=${DEMO_MODE:-open}
N_SAMPLES=${N_SAMPLES:-20}

CONCH_ROOT=${CONCH_ROOT:-/path/to/CONCH_features}
PROTO_ROOT=${PROTO_ROOT:-GMM_feature_extraction/GTEx-TCGA-prototypes/GTEx_TCGA_merged_output_more}
DATA_CACHE_DIR=${DATA_CACHE_DIR:-~/.cache}

WORK_DIR=${WORK_DIR:-${CKPT_DIR}/demo_compare_generate_gmm}
GMM_OUT_DIR=${GMM_OUT_DIR:-${WORK_DIR}/gmm_features}
mkdir -p ./logs
mkdir -p "${GMM_OUT_DIR}"

SLIDES_CSV=${WORK_DIR}/slides_demo.csv
DEMO_OUT_CSV=${WORK_DIR}/demo_results.csv

# ---------------------------------------------------------------------------
# 1. Randomly sample demo rows
# ---------------------------------------------------------------------------
python - <<PYEOF
import pandas as pd

df = pd.read_csv("${FULLTEST_CSV}")
n = min(${N_SAMPLES}, len(df))
sample = df.sample(n=n).reset_index(drop=True)

out = sample[["slide_id", "question"]].copy()
if "${DEMO_MODE}" == "close-mc" and "answer" in sample.columns:
    answers = sample["answer"].astype(str).str.strip().str.lower()
    out["mode"] = ["close-tf" if a in {"yes", "no"} else "close-mc"
                   for a in answers]
else:
    out["mode"] = "${DEMO_MODE}"

out.to_csv("${SLIDES_CSV}", index=False)
print(f"[sample] wrote {n} rows to ${SLIDES_CSV}")
PYEOF

# ---------------------------------------------------------------------------
# 2. Generate GMM features per sampled slide, then infer
# ---------------------------------------------------------------------------
python demo/single_wsi_demo.py \
    --conch-dir      "${CONCH_ROOT}" \
    --proto-root     "${PROTO_ROOT}" \
    --slides-csv     "${SLIDES_CSV}" \
    --results-csv    "${DEMO_OUT_CSV}" \
    --out-dir        "${GMM_OUT_DIR}" \
    --vlm-ckpt       "${CKPT}" \
    --llm-name       meta-llama/Llama-3.1-8B-Instruct \
    --data-cache-dir "${DATA_CACHE_DIR}" \
    --mode           "${DEMO_MODE}"

echo "Done."
echo "  Demo input list       : ${SLIDES_CSV}"
echo "  Generated GMM features: ${GMM_OUT_DIR}"
echo "  Demo predictions      : ${DEMO_OUT_CSV}"
