#!/bin/bash

export CUDA_VISIBLE_DEVICES=0,1,2,3

which python
python --version
# nvidia-smi

echo "Starting MIS ER evaluation job on $(hostname)"

python train.py \
  --task "mis" \
  --project_name "consistency_co_test" \
  --wandb_logger_name "mis_rb" \
  --do_test \
  --storage_path "./" \
  --test_split "../Edge-T2T-main/data/mis/er/er_700_800_test/*gpickle" \
  --inference_schedule "cosine" \
  --inference_diffusion_steps 1 \
  --ckpt_path "ckpts/mis_er.ckpt" \
  --resume_weight_only \
  --parallel_sampling 1 \
  --sequential_sampling 1 \
  --consistency \
  --hidden_dim 128 \
  --rewrite \
  --rewrite_steps 5 \
  --rewrite_ratio 0.2 \
  --rewrite_iterations 20 \
  --m1 0.3 \
  --m2 0.3 \
  --offline 

