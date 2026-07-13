#!/bin/bash

which python
python --version

# 你的任务命令
echo "Starting job on `hostname`"
#
export CUDA_VISIBLE_DEVICES=0,1,2,3
#
python train.py \
  --task "cvrp" \
  --project_name "consistency_co" \
  --wandb_logger_name "cvrp_consistency_50_alpha_0.5_not_same_trial_pretrain" \
  --do_train \
  --learning_rate 0.0002 \
  --weight_decay 0.0001 \
  --lr_scheduler "cosine-decay" \
  --storage_path "results/" \
  --training_split "../Edge-T2T-main/data/cvrp/cvrp_50/cvrp50_uniform_train.txt" \
  --validation_split "data/test_dataset/cvrp/cvrp50_hgs-1s_10.366.txt" \
  --test_split "data/test_dataset/cvrp/cvrp50_hgs-1s_10.366.txt" \
  --batch_size 32 \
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
  --offline