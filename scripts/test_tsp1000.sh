#!/bin/bash

TASK="tsp"
PROJECT_NAME="consistency_co_test_grid_tsp1000"
TEST_SPLIT="data/tsp_test/tsp1000_concorde_23.11812.txt"
CKPT_PATH="ckpts/tsp1000.ckpt"

python train.py \
  --task "${TASK}" \
  --project_name "${PROJECT_NAME}" \
  --wandb_logger_name "${PARAM_TAG}" \
  --do_test \
  --storage_path "./" \
  --test_split "${TEST_SPLIT}" \
  --two_opt_iterations 5000 \
  --ckpt_path "${CKPT_PATH}" \
  --consistency \
  --sparse_factor 100 \
  --resume_weight_only \
  --parallel_sampling 1 \
  --sequential_sampling 1 \
  --rewrite \
  --rewrite_steps 5 \
  --rewrite_iterations 5 \
  --rewrite_ratio 0.2 \
  --m1 0.8 \
  --m2 0.6 \
  --offline \
