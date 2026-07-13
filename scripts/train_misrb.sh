#!/bin/bash

which python
python --version
#nvidia-smi

echo "Starting job on `hostname`"


python train.py \
  --task "mis" \
  --project_name "consistency_co" \
  --wandb_logger_name "mis_consistency_rb" \
  --do_train \
  --learning_rate 0.0002 \
  --weight_decay 0.0001 \
  --lr_scheduler "cosine-decay" \
  --storage_path "results" \
  --training_split "../Edge-T2T-main/data//mis-benchmark-framework/rb/rb200_300_train/*gpickle" \
  --training_split_label_dir "../Edge-T2T-main/data//mis-benchmark-framework/rb/rb200_300_train_label" \
  --validation_split "../Edge-T2T-main/data/mis/rb/rb200_300_test/*gpickle" \
  --validation_split_label_dir "../Edge-T2T-main/data/mis/rb/rb200_300_test_label" \
  --validation_examples 128 \
  --batch_size 4 \
  --num_epochs 50 \
  --inference_schedule "cosine" \
  --inference_diffusion_steps 1 \
  --num_workers 64 \
  --boundary_func truncate\
  --alpha 0.3 \
  --consistency \
  --offline \
  --ckpt_path "results/mis_consistency_rb/i9ntkuyk/checkpoints/epoch=33-step=191250.ckpt" \
  --resume_weight_only

