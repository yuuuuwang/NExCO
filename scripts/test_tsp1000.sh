#!/bin/bash

TASK="tsp"
PROJECT_NAME="consistency_co_test_grid_tsp1000"
TEST_SPLIT="data/tsp_test/tsp1000_concorde_23.11812.txt"
CKPT_PATH="ckpts/tsp1000.ckpt"

SAVE_DIR="./budge100_results_tsp1000_rewrite"
mkdir -p "${SAVE_DIR}"

BEST_GAMMA=0.2
BEST_M1=0.8

# =========================
# Same-budget settings
# rewrite_steps * rewrite_iterations = 100
# =========================

BUDGET=100

PAIR_LIST=(
  "5:0"
  # "1:100"
  # "2:50"
  # "4:25"
  # "5:20"
  # "10:10"
  # "20:5"
  # "25:4"
  # "50:2"
  # "100:1"
)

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
    --sparse_factor 100 \
    --resume_weight_only \
    --parallel_sampling 1 \
    --sequential_sampling 1 \
    --rewrite \
    --rewrite_steps "${rewrite_steps}" \
    --rewrite_iterations "${rewrite_iterations}" \
    --rewrite_ratio "${BEST_GAMMA}" \
    --m1 "${BEST_M1}" \
    --m2 0.6 \
    --offline \


done
