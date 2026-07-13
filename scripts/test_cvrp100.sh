#!/bin/bash

python train.py \
  --task "cvrp" \
  --project_name "consistency_co_test" \
  --wandb_logger_name "cvrp_100" \
  --do_test --storage_path "./" \
  --test_split "data/test_dataset/cvrp/cvrp100_hgs-20s_15.563.txt" \
  --inference_schedule "cosine" \
  --inference_diffusion_steps 1 \
  --two_opt_iterations 1 \
  --ckpt_path "ckpts/cvrp100.ckpt" \
  --consistency --resume_weight_only --parallel_sampling 1 --sequential_sampling 1 \
  --rewrite --rewrite_steps 1 --rewrite_ratio 0.4 --m1 0.4 --m2 0.5 --offline --rewrite_iterations 5