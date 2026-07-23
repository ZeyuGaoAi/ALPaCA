#!/bin/bash
#SBATCH -A <your-slurm-account>
#SBATCH -J alpaca_test_s2
#SBATCH -o ./logs/log.%x.job_%j
#SBATCH --nodes=1
#SBATCH --cpus-per-task=32
#SBATCH --time=0-24:00:00
#SBATCH -p ampere
#SBATCH --gres=gpu:1

module purge
module load cuda/11.8
module load cudnn/8.9_cuda-11.8

source /path/to/miniconda/etc/profile.d/conda.sh
conda activate pathllm

export WANDB_DIR=/path/to/project/wandb
export WANDB_MODE=offline

# Stage 3 evaluation examples.
# The two blocks below share the same evaluation recipe; only datasets,
# GPU selection, checkpoints, and result paths differ.

# ---------------------------------------------------------------------------
# BRCA details dataset
# ---------------------------------------------------------------------------
python test_wsi.py \
    --max_seq_length 128 --batch_size 8 --select_data_num -1 --eval_sample_size -1 \
    --n_heads 32,16,8 --llm_name /path/to/llama3.1-8b-instruct \
    --hierachical_token True --hierachical_adaptor True \
    --shuffle False --data_cache_dir /path/to/cache \
    --dataset_name_list CNX-PathLLM/TCGA-BRCA-Details-CloseQA,CNX-PathLLM/TCGA-BRCA-Details-OpenQA \
    --agg_strategy gmm,longnet --embed_dim 512 \
    --fea_root /path/to/CNX-PathLLM/GTEx-TCGA-Embeddings \
    --gmm_root /path/to/GMM_Embeddings \
    --ckpt_path /path/to/ckpt.bin/of/stage3_brca \
    --results_save_path /path/to/output/of/stage3_brca/results.csv \
    --use_peft False

# ---------------------------------------------------------------------------
# PathChat dataset
# ---------------------------------------------------------------------------
python test_wsi.py \
    --max_seq_length 128 --batch_size 8 --select_data_num -1 --eval_sample_size -1 \
    --n_heads 32,16,8 --llm_name /path/to/llama3.1-8b-instruct \
    --hierachical_token True --hierachical_adaptor True \
    --shuffle False --data_cache_dir /path/to/cache \
    --dataset_name_list CNX-PathLLM/PathChat_CloseQA_Balanced,CNX-PathLLM/PathChat_OpenQA \
    --agg_strategy gmm,longnet --embed_dim 512 \
    --fea_root /path/to/CNX-PathLLM/GTEx-TCGA-Embeddings \
    --gmm_root /path/to/GMM_Embeddings \
    --ckpt_path /path/to/ckpt.bin/of/stage3_pathchat \
    --results_save_path /path/to/output/of/stage3_pathchat/results.csv \
    --use_peft False
