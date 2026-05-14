#!/bin/bash

python train.py \
  --task "tsp" --project_name "consistency_co_test" \
  --wandb_logger_name "tsp_1000" --do_test --storage_path "./" \
  --test_split "data/tsp_test/tsp1000_concorde_23.11812.txt" \
  --inference_schedule "cosine" --inference_diffusion_steps 1 \
  --two_opt_iterations 5000 \
  --ckpt_path "results/tsp_consistency_1000_alpha_0.5_bz4_occupy/dxrwhkys/checkpoints//last.ckpt" \
  --consistency --sparse_factor 100 --resume_weight_only --parallel_sampling 1 --sequential_sampling 1 \
  --rewrite --rewrite_steps 3 --rewrite_ratio 0.6 --m1 0.6 --m2 0.6 --offline