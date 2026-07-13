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

# =========================
# Logs
# =========================

# SUCCESS_LOG="${SAVE_DIR}/success.log"
# FAIL_LOG="${SAVE_DIR}/failed.log"
# RUN_LOG="${SAVE_DIR}/all_runs.log"

# : > "${SUCCESS_LOG}"
# : > "${FAIL_LOG}"
# : > "${RUN_LOG}"

# =========================
# Run grid search
# =========================

# EXP_ID=0

for pair in "${PAIR_LIST[@]}"; do

  IFS=":" read -r rewrite_steps rewrite_iterations <<< "${pair}"

  # EXP_ID=$((EXP_ID + 1))

  # PARAM_TAG="budget${BUDGET}_steps${rewrite_steps}_iter${rewrite_iterations}_gamma${BEST_GAMMA}_m1${BEST_M1}"

  # STDOUT_FILE="${SAVE_DIR}/stdout_${PARAM_TAG}.log"
  # STDERR_FILE="${SAVE_DIR}/stderr_${PARAM_TAG}.log"

  # echo "============================================================"
  # echo "[${EXP_ID}] Running ${PARAM_TAG}"
  # echo "rewrite_steps=${rewrite_steps}, rewrite_iterations=${rewrite_iterations}"
  # echo "rewrite_ratio=${BEST_GAMMA}, m1=${BEST_M1}"
  # echo "stdout: ${STDOUT_FILE}"
  # echo "stderr: ${STDERR_FILE}"
  # echo "============================================================"

  # echo "[${EXP_ID}] ${PARAM_TAG}" >> "${RUN_LOG}"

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
    # > "${STDOUT_FILE}" 2> "${STDERR_FILE}"

  # EXIT_CODE=$?

  # if [ ${EXIT_CODE} -eq 0 ]; then
  #   echo "[SUCCESS] ${PARAM_TAG}" | tee -a "${SUCCESS_LOG}"
  # else
  #   echo "[FAILED] ${PARAM_TAG}, exit code=${EXIT_CODE}" | tee -a "${FAIL_LOG}"
  # fi

done


# echo "All budget-100 allocation experiments finished."
# echo "Logs saved to: ${SAVE_DIR}"
# echo "Success log: ${SUCCESS_LOG}"
# echo "Failed log: ${FAIL_LOG}"

# python train.py \
#   --task "tsp" --project_name "consistency_co_test" \
#   --wandb_logger_name "tsp_1000" --do_test --storage_path "./" \
#   --test_split "data/tsp_test/tsp1000_concorde_23.11812.txt" \
#   --inference_schedule "cosine" --inference_diffusion_steps 1 \
#   --two_opt_iterations 5000 \
#   --ckpt_path "results/tsp_consistency_1000_alpha_0.5_bz4_occupy/dxrwhkys/checkpoints//last.ckpt" \
#  --consistency --sparse_factor 100 --resume_weight_only --parallel_sampling 1 --sequential_sampling 1 \
#   --rewrite --rewrite_steps 7 --rewrite_ratio 0.6 --m1 0.6 --m2 0.6 --offline

# python train.py \
#   --task "tsp" --project_name "consistency_co_test" \
#   --wandb_logger_name "tsp_1000" --do_test --storage_path "./" \
#   --test_split "data/tsp_test/tsp1000_concorde_23.11812.txt" \
#   --inference_schedule "cosine" --inference_diffusion_steps 1 \
#   --two_opt_iterations 5000 \
#   --ckpt_path "results/tsp_consistency_1000_alpha_0.5_bz4_occupy/oh7inh54/checkpoints//last.ckpt" \
#   --consistency --sparse_factor 100 --resume_weight_only --parallel_sampling 1 --sequential_sampling 1 \
#   --rewrite --rewrite_steps 7 --rewrite_ratio 0.6 --m1 0.6 --m2 0.6 --offline
