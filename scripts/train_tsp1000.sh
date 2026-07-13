#!/bin/bash

which python
python --version
#nvidia-smi

echo "Starting job on `hostname`"


srun python train.py \
  --task "tsp" \
  --project_name "consistency_co" \
  --wandb_logger_name "tsp_consistency_1000_alpha_0.5_bz4_occupy" \
  --do_train \
  --learning_rate 0.0002 \
  --weight_decay 0.0001 \
  --lr_scheduler "cosine-decay" \
  --storage_path "results" \
  --training_split "../Edge-T2T-main/data/tsp_train/tsp1000_train_concorde.txt" \
  --validation_split "../Edge-T2T-main/data/tsp/tsp1000_concorde.txt" \
  --test_split "../Edge-T2T-main/data/tsp_test/tsp1000_concorde_23.11812.txt" \
  --use_activation_checkpoint \
  --sparse_factor 100 \
  --batch_size 4 \
  --num_epochs 50 \
  --hidden_dim 256 \
  --validation_examples 128 \
  --inference_schedule "cosine" \
  --two_opt_iterations 0 \
  --boundary_func truncate\
  --rewrite_steps 0 \
  --alpha 0.5 \
  --offline  \
  --ckpt_path "results/tsp_consistency_500_alpha_0.5_bz6_pretrain/cl5rxy23/checkpoints/last.ckpt" \
  --resume_weight_only