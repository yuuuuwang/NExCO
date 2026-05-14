#!/bin/bash

python train.py \
  --task "tsp" \
  --project_name "consistency_co_test" \
  --wandb_logger_name "tsp_500" \
  --do_test --storage_path "./" \
  --test_split "data/tsp_test/tsp500_lkh_50000_16.54811.txt" \
  --inference_schedule "cosine" \
  --inference_diffusion_steps 1 \
  --two_opt_iterations 5000 \
  --ckpt_path "results/tsp_consistency_500_alpha_0.5_bz6_pretrain/cl5rxy23/checkpoints/last.ckpt" \
  --consistency --sparse_factor 50 --resume_weight_only --parallel_sampling 1 --sequential_sampling 1 \
  --rewrite --rewrite_steps 3 --rewrite_ratio 0.5 --m1 0.5 --m2 0.7 --offline