#!/bin/bash

TASK="tsp"
PROJECT_NAME="consistency_co_test_grid_tsp100"
TEST_SPLIT="data/tsp_test/tsp100_concorde_7.75585.txt"
CKPT_PATH="ckpts/tsp100.ckpt" 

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
  --resume_weight_only \
  --parallel_sampling 1 \
  --sequential_sampling 1 \
  --rewrite \
  --save_tsp_rewrite_trace \
  --tsp_rewrite_trace_dir "trace_dir" \
  --rewrite_steps 5 \
  --rewrite_iterations 5 \
  --rewrite_ratio 0.1 \
  --m1 0.9 \
  --m2 0.7 \
  --offline \
