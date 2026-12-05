#!/bin/bash
#SBATCH --time=01:00:00
#SBATCH --partition=gpu_a100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --gpus=1

date '+[%H:%M:%S-%d/%m/%y]'

uv run python -m part3.utils.generate \
  --instruction_type "0-shot" \
  --model_name "qwen-0.5b-instruct" \
  --input_path "part3/data/cross_validation_sets.pkl" \
  --input-format "cv" \
  --shots 0 \
  --fold-size 1000 \
  --output_path "part3/predictions/id"

date '+[%H:%M:%S-%d/%m/%y]'
