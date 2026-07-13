#!/bin/bash

TASK="tsp"
PROJECT_NAME="consistency_co_budget300_tsp500"
TEST_SPLIT="data/tsp_test/tsp500_lkh_50000_16.54811.txt"
CKPT_PATH="ckpts/tso500.ckpt"

SAVE_DIR="./trace_dir"
mkdir -p "${SAVE_DIR}"

BEST_GAMMA=0.2
BEST_M1=0.9

BUDGET=300

PAIR_LIST=(
  "5:5"
  # "1:300"
  # "2:150"
  # "4:75"
  # "5:60"
  # "10:30"
  # "20:15"
  # "25:12"
  # "50:6"
  # "100:3"
  # "300:1"
)

EXP_ID=0

for pair in "${PAIR_LIST[@]}"; do

  IFS=":" read -r rewrite_steps rewrite_iterations <<< "${pair}"

  python train.py \
    --task "${TASK}" \
    --project_name "${PROJECT_NAME}" \
    --wandb_logger_name "${PARAM_TAG}" \
    --do_test \
    --storage_path "${SAVE_DIR}" \
    --test_split "${TEST_SPLIT}" \
    --two_opt_iterations 5000 \
    --ckpt_path "${CKPT_PATH}" \
    --consistency \
    --sparse_factor 50 \
    --resume_weight_only \
    --parallel_sampling 1 \
    --sequential_sampling 1 \
    --rewrite \
    --rewrite_steps "${rewrite_steps}" \
    --rewrite_iterations "${rewrite_iterations}" \
    --rewrite_ratio "${BEST_GAMMA}" \
    --m1 "${BEST_M1}" \
    --m2 0.7 \
    --offline \


done
