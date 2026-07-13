#!/bin/bash

python train.py \
  --task "cvrp" \
  --project_name "consistency_co_test" \
  --wandb_logger_name "cvrp_200" \
  --do_test --storage_path "./" \
  --test_split "data/test_dataset/cvrp/cvrp200_hgs-60s_19.630.txt" \
  --inference_schedule "cosine" \
  --inference_diffusion_steps 1 \
  --two_opt_iterations 1 \
  --ckpt_path "ckpts/cvrp200.ckpt" \
  --consistency --resume_weight_only --parallel_sampling 1 --sequential_sampling 1 \
  --rewrite --rewrite_steps 5 --rewrite_ratio 0.7 --m1 0.7 --m2 0.6 --offline --rewrite_iterations 5
