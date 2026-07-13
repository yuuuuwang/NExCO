#!/bin/bash
#SBATCH --job-name=t500_b100
#SBATCH --output=output_test_tsp500_budget100.log
#SBATCH --error=error_test_tsp500_budget100.log
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=4
#SBATCH --cpus-per-task=12
#SBATCH --mem=400G
#SBATCH --partition=gpujl
#SBATCH --gres=gpu:4

# =========================
# Conda environment
# =========================
# source /home/wangyu/anaconda3/etc/profile.d/conda.sh
# conda activate /home/wangyu/anaconda3/envs/t2tco

# set +e

# =========================
# Basic settings
# =========================

TASK="tsp"
PROJECT_NAME="consistency_co_budget300_tsp500"
TEST_SPLIT="data/tsp_test/tsp500_lkh_50000_16.54811.txt"
CKPT_PATH="ckpts/tso500.ckpt"

SAVE_DIR="./trace_dir"
mkdir -p "${SAVE_DIR}"

# =========================
# Fixed best inner parameters
# =========================
# Replace these values if your previous grid search gives different best gamma / m1.

BEST_GAMMA=0.2
BEST_M1=0.9

# =========================
# Same-budget settings
# rewrite_steps * rewrite_iterations = 100
# =========================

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
# Run budget allocation search
# =========================

EXP_ID=0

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
    # > "${STDOUT_FILE}" 2> "${STDERR_FILE}"

  # EXIT_CODE=$?

  # if [ ${EXIT_CODE} -eq 0 ]; then
  #   echo "[SUCCESS] ${PARAM_TAG}" | tee -a "${SUCCESS_LOG}"
  # else
  #   echo "[FAILED] ${PARAM_TAG}, exit code=${EXIT_CODE}" | tee -a "${FAIL_LOG}"
  # fi

done

# echo "All budget-300 allocation experiments finished."
# echo "Logs saved to: ${SAVE_DIR}"
# echo "Success log: ${SUCCESS_LOG}"
# echo "Failed log: ${FAIL_LOG}"