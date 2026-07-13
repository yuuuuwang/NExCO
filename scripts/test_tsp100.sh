#!/bin/bash


export WANDB_MODE=disabled

export WANDB_DISABLED=true

TASK="tsp"
PROJECT_NAME="consistency_co_test_grid_tsp100"
TEST_SPLIT="data/tsp_test/tsp100_concorde_7.75585.txt"
CKPT_PATH="ckpts/tsp100.ckpt" 

SAVE_DIR="./trace_dir"
mkdir -p "${SAVE_DIR}"

BEST_GAMMA=0.1
BEST_M1=0.9

BUDGET=100

PAIR_LIST=(
  # "1:100"
  # "2:50"
  # "4:25"
  "5:0"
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
    --resume_weight_only \
    --parallel_sampling 1 \
    --sequential_sampling 1 \
    --rewrite \
    --save_tsp_rewrite_trace \
    --tsp_rewrite_trace_dir "trace_dir" \
    --rewrite_steps "${rewrite_steps}" \
    --rewrite_iterations "${rewrite_iterations}" \
    --rewrite_ratio "${BEST_GAMMA}" \
    --m1 "${BEST_M1}" \
    --m2 0.7 \
    --offline \
    # > "${STDOUT_FILE}" 2> "${STDERR_FILE}"


done