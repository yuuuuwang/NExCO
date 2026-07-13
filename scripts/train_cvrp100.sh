#!/bin/bash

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