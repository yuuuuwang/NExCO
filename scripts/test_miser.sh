#!/bin/bash
#SBATCH --job-name=eval_mis_er
#SBATCH --output=output_eval_mis_er.log
#SBATCH --error=error_eval_mis_er.log
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=12
#SBATCH --mem=400G
#SBATCH --partition=gpujl
#SBATCH --gres=gpu:1

# source /home/wangyu/anaconda3/etc/profile.d/conda.sh
# conda activate /home/wangyu/anaconda3/envs/t2tco

export CUDA_VISIBLE_DEVICES=0,1,2,3

which python
python --version
# nvidia-smi

echo "Starting MIS ER evaluation job on $(hostname)"

python train.py \
  --task "mis" \
  --project_name "consistency_co_test" \
  --wandb_logger_name "mis_rb" \
  --do_test \
  --storage_path "./" \
  --test_split "../Edge-T2T-main/data/mis/er/er_700_800_test/*gpickle" \
  --inference_schedule "cosine" \
  --inference_diffusion_steps 1 \
  --ckpt_path "ckpts/mis_er.ckpt" \
  --resume_weight_only \
  --parallel_sampling 1 \
  --sequential_sampling 1 \
  --consistency \
  --hidden_dim 128 \
  --rewrite \
  --rewrite_steps 5 \
  --rewrite_ratio 0.2 \
  --rewrite_iterations 20 \
  --m1 0.3 \
  --m2 0.3 \
  --offline 

