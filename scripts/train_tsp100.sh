#!/bin/bash

which python
python --version
#nvidia-smi

echo "Starting job on `hostname`"


srun python train.py \
  --task "tsp" \
  --project_name "consistency_co" \
  --wandb_logger_name "tsp_consistency_100_alpha_0.5_pretrain" \
  --do_train \
  --learning_rate 0.001 \
  --weight_decay 0.0001 \
  --lr_scheduler "cosine-decay" \
  --storage_path "results/" \
  --training_split "../Edge-T2T-main/data/tsp_train/tsp100_train_concorde.txt" \
  --validation_split "../Edge-T2T-main/data/tsp_test/tsp100_concorde_7.75585.txt" \
  --test_split "../Edge-T2T-main/data/tsp_test/tsp100_concorde_7.75585.txt" \
  --batch_size 12 \
  --num_epochs 50 \
  --validation_examples 1280 \
  --inference_schedule "cosine" \
  --inference_diffusion_steps 1 \
  --two_opt_iterations 0 \
  --alpha 0.5 \
  --boundary_func truncate \
  --consistency \
  --offline
