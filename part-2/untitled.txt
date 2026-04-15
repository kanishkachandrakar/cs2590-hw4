#!/bin/bash
#SBATCH --job-name=t5_finetune
#SBATCH --output=t5_train_%j.out
#SBATCH --error=t5_train_%j.err
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32GB
#SBATCH --time=08:00:00
#SBATCH --gres=gpu:1

module purge

source ~/.bashrc
conda activate nlp_hw4

cd $SCRATCH/release/part-2

# Clean old checkpoints and results
rm -rf checkpoints/ft_experiments/experiment
rm -rf results/*
rm -rf records/t5_*

# Train
python train_t5.py \
  --finetune \
  --experiment_name experiment \
  --learning_rate 3e-4 \
  --weight_decay 0.01 \
  --scheduler_type cosine \
  --num_warmup_epochs 1 \
  --max_n_epochs 20 \
  --patience_epochs 5 \
  --batch_size 16 \
  --test_batch_size 16

echo "Training complete. Checking output files..."
ls -la results/t5_ft_experiment_test.sql
ls -la records/t5_ft_experiment_test.pkl
wc -l results/t5_ft_experiment_test.sql