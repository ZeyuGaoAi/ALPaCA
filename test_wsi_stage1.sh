#!/bin/bash
#SBATCH -A <your-slurm-account>
#SBATCH -J alpaca_conch_s1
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
 
# Conch
python test_wsi.py --max_seq_length 512 --batch_size 8 --select_data_num -1 --eval_sample_size -1 \
                    --n_heads 32,16,8 --llm_name meta-llama/Llama-3.1-8B-Instruct --venc_name Conch \
                    --hierachical_token True --hierachical_adaptor True --gmm_need_query True\
                    --shuffle False --data_cache_dir /path/to/cache \
                    --dataset_name_list CNX-PathLLM/TCGA-WSI-Description-4o,CNX-PathLLM/TCGA-WSI-Description-4omini,CNX-PathLLM/GTEx-WSI-Description \
                    --agg_strategy longnet,gmm --embed_dim 512 \
                    --fea_root /path/to/Conch_features,/path/to/GMM_Conch_features \
                    --ckpt_path /path/to/output/Conch_Llama3.1_longnetgmm_QA_Stage1/ckpt20000.bin\
                    --results_save_path /path/to/output/Conch_Llama3.1_longnetgmm_QA_Stage1/ckpt20000.csv