#!/bin/bash
#SBATCH --time=00:30:00
#SBATCH --partition=gpu_a100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --gpus=1

date '+[%H:%M:%S-%d/%m/%y]'

echo "Executing python script"
uv run python -m part3.main \
  --shots 3 \
  --fold-size 1000

date '+[%H:%M:%S-%d/%m/%y]'
