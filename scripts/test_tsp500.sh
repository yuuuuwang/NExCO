#!/bin/bash

TASK="tsp"
PROJECT_NAME="consistency_co_budget300_tsp500"
TEST_SPLIT="data/tsp_test/tsp500_lkh_50000_16.54811.txt"
CKPT_PATH="ckpts/tso500.ckpt"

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
  --sparse_factor 50 \
  --resume_weight_only \
  --parallel_sampling 1 \
  --sequential_sampling 1 \
  --rewrite \
  --rewrite_steps 5 \
  --rewrite_iterations 5 \
  --rewrite_ratio 0.2 \
  --m1 0.9 \
  --m2 0.7 \
  --offline \


