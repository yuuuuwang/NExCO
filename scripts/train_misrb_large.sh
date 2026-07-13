export CUDA_VISIBLE_DEVICES=0,2,3,1


which python
python --version
# nvidia-smi

echo "Starting job on $(hostname)"

python train.py \
  --task "mis" \
  --project_name "consistency_co_test" \
  --wandb_logger_name "mis_rb" \
  --do_test \
  --storage_path "./" \
  --test_split "../Edge-T2T-main/data/mis-benchmark-framework/rb/rb800_1200_test/*gpickle" \
  --test_split_label_dir "../Edge-T2T-main/data/mis-benchmark-framework/rb/rb800_1200_test_label" \
  --inference_schedule "cosine" \
  --inference_diffusion_steps 1 \
  --ckpt_path "ckpts/mis_rb_large.ckpt" \
  --consistency \
  --resume_weight_only \
  --parallel_sampling 1 \
  --sequential_sampling 1 \
  --rewrite \
  --rewrite_steps 1 \
  --rewrite_ratio 0.3 \
  --rewrite_iterations 100 \
  --m1 0.2 \
  --offline 

