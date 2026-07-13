#!/bin/bash

which python
python --version

echo "Starting job on `hostname`"
#
#export CUDA_VISIBLE_DEVICES=2,3,1,0
#
srun python train.py \
  --task "tsp" \
  --project_name "consistency_co" \
  --wandb_logger_name "tsp_consistency_50_alpha_0.5_not_same_trial_pretrain" \
  --do_train \
  --learning_rate 0.0002 \
  --weight_decay 0.0001 \
  --lr_scheduler "cosine-decay" \
  --storage_path "results/" \
  --training_split "../Edge-T2T-main/data/tsp_train/tsp50_uniform_1.28m.txt" \
  --validation_split "../Edge-T2T-main/data/tsp_test/tsp50_lkh_500_5.68759.txt" \
  --test_split "../Edge-T2T-main/data/tsp_test/tsp50_lkh_500_5.68759.txt" \
  --batch_size 32 \
  --num_epochs 50 \
  --hidden_dim 256 \
  --validation_examples 1280 \
  --diffusion_schedule "linear" \
  --inference_schedule "cosine" \
  --inference_diffusion_steps 1 \
  --two_opt_iterations 0 \
  --alpha 0.5 \
  --boundary_func truncate \
  --consistency \
  --offline
#  --ckpt_path "results/tsp_consistency_50_alpha_0.5_not_same_trial_pretrain/3pjo8hwd/checkpoints/last.ckpt" \
#  --resume_weight_only