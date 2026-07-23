#!/bin/bash
#SBATCH -A <your-slurm-account>
#SBATCH -J alpaca_demo_from_gmm_conch
#SBATCH -o ./logs/log.%x.job_%j
#SBATCH --nodes=1
#SBATCH --cpus-per-task=16
#SBATCH --time=0-04:00:00
#SBATCH -p ampere
#SBATCH --gres=gpu:1

# Batch-predict a list of (slide, question) pairs with demo/single_wsi_demo.py
# using pre-computed GMM features plus CONCH features for the LongNet branch.
# The list comes from sampling rows of an existing full-test CSV, so you can
# later compare demo predictions against the production pipeline's predictions
# on the same rows (post-processing is a separate step, not run here).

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

# Source full-test CSV to sample slide/question pairs from.
# Pick one of:
#   fulltest_open.csv     → DEMO_MODE=open
#   fulltest_close.csv    → DEMO_MODE=close-mc   (or close-tf for yes/no)
FULLTEST_CSV=${FULLTEST_CSV:-${CKPT_DIR}/fulltest_open.csv}
DEMO_MODE=${DEMO_MODE:-open}
N_SAMPLES=${N_SAMPLES:-20}

CONCH_ROOT=${CONCH_ROOT:-/path/to/CONCH_features}
GMM_ROOT=${GMM_ROOT:-/path/to/GMM_features}
DATA_CACHE_DIR=${DATA_CACHE_DIR:-~/.cache}

WORK_DIR=${WORK_DIR:-${CKPT_DIR}/demo_compare}
mkdir -p ./logs
mkdir -p "${WORK_DIR}"

SLIDES_CSV=${WORK_DIR}/slides_demo.csv
DEMO_OUT_CSV=${WORK_DIR}/demo_results.csv

# ---------------------------------------------------------------------------
# 1. Build the demo input list (CSV with slide_id, question, mode) by sampling
#    rows of the full-test CSV. Replace this block with your own CSV if you
#    want a hand-curated list.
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
# 2. Run the demo on those rows (one model load, N inferences)
# ---------------------------------------------------------------------------
python demo/single_wsi_demo.py \
    --conch-dir   "${CONCH_ROOT}" \
    --gmm-root    "${GMM_ROOT}" \
    --slides-csv  "${SLIDES_CSV}" \
    --results-csv "${DEMO_OUT_CSV}" \
    --out-dir     "${WORK_DIR}" \
    --vlm-ckpt    "${CKPT}" \
    --llm-name    meta-llama/Llama-3.1-8B-Instruct \
    --data-cache-dir "${DATA_CACHE_DIR}" \
    --mode        "${DEMO_MODE}"

echo "Done."
echo "  Demo input list  : ${SLIDES_CSV}"
echo "  Demo predictions : ${DEMO_OUT_CSV}"
