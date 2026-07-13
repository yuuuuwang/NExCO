#!/bin/bash
#SBATCH --job-name=t500
#SBATCH --output=output_train_tsp500_train_no_consistency.log
#SBATCH --error=error_train_tsp500__train_no_consistency.log
#SBATCH --nodes=1                           # This needs to match Trainer(num_nodes=...)
#SBATCH --ntasks-per-node=4               # This needs to match Trainer(devices=...)
#SBATCH --cpus-per-task=12      # 每个任务使用 12 个 CPU 核⼼  max 72
#SBATCH --mem=400G                # 每个节点使⽤128G内存       max 500
#SBATCH --partition=gpujl     # 队列名称为gpujl
#SBATCH --gres=gpu:4              # 请求 4 块 GPU（如果需要）   max 4

## **确保 Slurm 能找到 conda**
#source /home/wangyu/anaconda3/etc/profile.d/conda.sh
#
## **激活 conda 虚拟环境**
#conda activate /home/wangyu/anaconda3/envs/t2tco

# **检查 Python 环境是否正确**
which python
python --version
#nvidia-smi

# 你的任务命令
echo "Starting job on `hostname`"


srun python train.py \
  --task "tsp" \
  --project_name "consistency_co" \
  --wandb_logger_name "tsp_500_alpha_0.5_bz6_pretrain" \
  --do_train \
  --learning_rate 0.0002 \
  --weight_decay 0.0001 \
  --lr_scheduler "cosine-decay" \
  --storage_path "results" \
  --training_split "../Edge-T2T-main/data/tsp_train/tsp500_uniform_train_lkh5w.txt" \
  --validation_split "../Edge-T2T-main/data/tsp_test/tsp500_lkh_50000_16.54811.txt" \
  --test_split "../Edge-T2T-main/data/tsp_test/tsp500_lkh_50000_16.54811.txt" \
  --sparse_factor 50 \
  --batch_size 6 \
  --num_epochs 50 \
  --hidden_dim 256 \
  --validation_examples 128 \
  --inference_schedule "cosine" \
  --two_opt_iterations 0 \
  --boundary_func truncate\
  --rewrite_steps 0 \
  --offline \
  --ckpt_path "results/tsp_consistency_100_alpha_0.5_pretrain/lp8s9684/checkpoints/epoch=78-step=926986.ckpt" \
  --resume_weight_only

  #rck81mru gap3  b3ep2yi0 gap1