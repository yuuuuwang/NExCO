#!/bin/bash
#SBATCH --job-name=t50    # 任务名称
#SBATCH --output=output_train_tsp50_1.log       # 标准输出日志文件
#SBATCH --error=error_train_tsp50_1.log         # 错误日志文件
#SBATCH --nodes=1                           # This needs to match Trainer(num_nodes=...)
#SBATCH --ntasks-per-node=4               # This needs to match Trainer(devices=...)
#SBATCH --cpus-per-task=14       # 每个任务使用 4 个 CPU 核⼼
#SBATCH --mem=400G                # 每个任务使⽤4G内存
#SBATCH --partition=gpujl     # 队列名称为gpujl
#SBATCH --gres=gpu:4              # 请求 1 块 GPU（如果需要）

## **确保 Slurm 能找到 conda**
#source /home/wangyu/anaconda3/etc/profile.d/conda.sh
#
## **激活 conda 虚拟环境**
#conda activate /home/wangyu/anaconda3/envs/t2tco

# **检查 Python 环境是否正确**
which python
python --version

# 你的任务命令
echo "Starting job on `hostname`"

export CUDA_VISIBLE_DEVICES=0,1,2,3
#
python train.py \
  --task "cvrp" \
  --project_name "consistency_co" \
  --wandb_logger_name "cvrp_consistency_100_alpha_0.5_not_same_trial_pretrain" \
  --do_train \
  --learning_rate 0.0002 \
  --weight_decay 0.0001 \
  --lr_scheduler "cosine-decay" \
  --storage_path "results/" \
  --training_split "../Edge-T2T-main/data/cvrp/cvrp_100/cvrp100_uniform_train.txt" \
  --validation_split "data/test_dataset/cvrp/cvrp100_hgs-20s_15.563.txt" \
  --test_split "data/test_dataset/cvrp/cvrp100_hgs-20s_15.563.txt" \
  --batch_size 12 \
  --num_epochs 50 \
  --hidden_dim 256 \
  --validation_examples 10000 \
  --diffusion_schedule "linear" \
  --inference_schedule "cosine" \
  --inference_diffusion_steps 1 \
  --two_opt_iterations 0 \
  --alpha 0.5 \
  --boundary_func truncate \
  --consistency \
  --ckpt_path "results/cvrp_consistency_50_alpha_0.5_not_same_trial_pretrain/3njxo580/checkpoints/epoch=31-step=320000.ckpt" \
  --resume_weight_only \
  --offline