#!/bin/bash
#SBATCH -A <your-slurm-account>
#SBATCH -J alpaca_pathgen_s1_longmm1
#SBATCH -o ./logs/log.%x.job_%j
#SBATCH --nodes=1
#SBATCH --cpus-per-task=32
#SBATCH --time=0-24:00:00
#SBATCH -p ampere
#SBATCH --gres=gpu:2

module purge
module load cuda/11.8
module load cudnn/8.9_cuda-11.8

source /path/to/miniconda/etc/profile.d/conda.sh
conda activate pathllm

export WANDB_MODE=offline
export WANDB_DIR=/path/to/project/wandb

# LONGNET + GMM

accelerate launch --config_file=./accelerate_configs/deepspeed_zero2.yaml run_wsi.py \
        --max_steps 20_000 --warmup_steps 1000 \
        --gpu 2 --train_batch_size 4 --eval_batch_size 2 --max_seq_length 512 \
        --agg_strategy longnet,gmm --embed_dim 512 --att_loss_weight 1\
        --n_heads 32,16,8  --hierachical_token True --hierachical_adaptor True --gmm_need_query True \
        --llm_name meta-llama/Llama-3.1-8B-Instruct --venc_name Conch \
        --dataset_name_list CNX-PathLLM/TCGA-WSI-Description-4o,CNX-PathLLM/TCGA-WSI-Description-4omini,CNX-PathLLM/GTEx-WSI-Description \
        --data_cache_dir /path/to/cache \
        --fea_root /path/to/Conch_features,/path/to/GMM_Conch_features \
        --output_dir /path/to/output/Conch_Llama3.1_longnetgmm_QA_Stage1 \
        --llm_requires_grad False --resume_from_checkpoint True