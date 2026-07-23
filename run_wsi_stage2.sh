#!/bin/bash
#SBATCH -A <your-slurm-account>
#SBATCH -J alpaca_conch_s2_longgmm1
#SBATCH -o ./logs/log.%x.job_%j
#SBATCH --nodes=1
#SBATCH --cpus-per-task=32
#SBATCH --time=0-24:00:00
#SBATCH -p ampere
#SBATCH --gres=gpu:4

module purge
module load cuda/11.8
module load cudnn/8.9_cuda-11.8

source /path/to/miniconda/etc/profile.d/conda.sh
conda activate pathllm

export WANDB_MODE=online
export WANDB_DIR=/path/to/project/wandb

# Conch

accelerate launch --config_file=./accelerate_configs/deepspeed_zero2.yaml run_wsi.py \
        --max_steps 20_000 --warmup_steps 100 --save_steps 300\
        --gpu 2 --train_batch_size 8 --eval_batch_size 2 --max_seq_length 256 \
        --agg_strategy longnet,gmm --embed_dim 512 \
        --hierachical_token True --hierachical_adaptor True --gmm_need_query True --att_loss_weight 1\
        --n_heads 32,16,8 \
        --llm_name meta-llama/Llama-3.1-8B-Instruct --venc_name Conch\
        --dataset_name_list CNX-PathLLM/TCGA-WSI-CloseQA-Balanced,CNX-PathLLM/GTEx-WSI-CloseQA-Balanced,CNX-PathLLM/TCGA-WSI-OpenQA,CNX-PathLLM/GTEx-WSI-OpenQA \
        --data_cache_dir /path/to/cache \
        --fea_root /path/to/Conch_features,/path/to/GMM_Conch_features \
        --output_dir /path/to/output/Conch_Llama3.1_longnetgmm_QA_Stage2 \
        --ckpt_path /path/to/output/Conch_Llama3.1_longnetgmm_QA_Stage1/ckpt20000.bin \
        --llm_requires_grad True --resume_from_checkpoint False