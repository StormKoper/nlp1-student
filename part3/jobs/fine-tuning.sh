#!/bin/bash
#SBATCH --time=01:30:00
#SBATCH --partition=gpu_a100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --gpus=1

date '+[%H:%M:%S-%d/%m/%y]'

uv run python -m part3.utils.fine_tuning \
  --model_name "qwen-0.5b-instruct" \
  --output_dir "part3/lora-models" \
  --per_device_train_batch_size 64 \
  --per_device_eval_batch_size 64 \
  --fold-size 1000 \
  --save_strategy no

date '+[%H:%M:%S-%d/%m/%y]'
