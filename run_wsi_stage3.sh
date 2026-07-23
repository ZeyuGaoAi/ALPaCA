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

# Stage 3 fine-tuning examples.
# The two blocks below share the same training recipe; only datasets, save steps,
# GPU selection, and output paths differ.

# ---------------------------------------------------------------------------
# BRCA details dataset
# ---------------------------------------------------------------------------
accelerate launch --config_file=./accelerate_configs/deepspeed_zero2.yaml run_wsi.py \
        --num_train_epochs 5 --warmup_steps 10 \
        --gpu 2 --train_batch_size 8 --eval_batch_size 2 --max_seq_length 256 --save_steps 116 \
        --agg_strategy gmm,longnet --embed_dim 512 --hierachical_token True --hierachical_adaptor True \
        --n_heads 32,16,8 --llm_requires_grad True --resume_from_checkpoint False \
        --llm_name /path/to/llama3.1-8b-instruct \
        --dataset_name_list CNX-PathLLM/TCGA-BRCA-Details-CloseQA,CNX-PathLLM/TCGA-BRCA-Details-OpenQA \
        --data_cache_dir /path/to/cache \
        --fea_root /path/to/CNX-PathLLM/GTEx-TCGA-Embeddings \
        --gmm_root /path/to/GMM_Embeddings \
        --output_dir /path/to/output/of/stage3_brca \
        --ckpt_path /path/to/ckpt.bin/of/stage2

# ---------------------------------------------------------------------------
# PathChat dataset
# ---------------------------------------------------------------------------
accelerate launch --config_file=./accelerate_configs/deepspeed_zero2.yaml run_wsi.py \
        --num_train_epochs 5 --warmup_steps 10 \
        --gpu 2 --train_batch_size 8 --eval_batch_size 2 --max_seq_length 256 --save_steps 65 \
        --agg_strategy gmm,longnet --embed_dim 512 --hierachical_token True --hierachical_adaptor True \
        --n_heads 32,16,8 --llm_requires_grad True --resume_from_checkpoint False \
        --llm_name /path/to/llama3.1-8b-instruct \
        --dataset_name_list CNX-PathLLM/PathChat_CloseQA_Balanced,CNX-PathLLM/PathChat_OpenQA \
        --data_cache_dir /path/to/cache \
        --fea_root /path/to/CNX-PathLLM/GTEx-TCGA-Embeddings \
        --gmm_root /path/to/GMM_Embeddings \
        --output_dir /path/to/output/of/stage3_pathchat \
        --ckpt_path /path/to/ckpt.bin/of/stage2
