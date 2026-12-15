#!/bin/bash
#SBATCH -J cf-rr4-v3
#SBATCH -A cip001
#SBATCH -p a100x4q,gpu2dq
#SBATCH --gres=gpu:1
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 16
#SBATCH --mem=120G
#SBATCH --time=12:00:00
#SBATCH -o logs/rerank4_v3_%j.out
# Qwen3-Reranker-4B on the v3 selected pool (1a), reusing every (topic, document) score from the
# fixed pool and the v1/v2 selected pools; then the reports.
source slurm/env.sh
python -m chronofuse.bench stage --split dev train --subtrack 1a --stage q3rr4@sel --force
python -m chronofuse.bench report --split dev
python -m chronofuse.bench report --split train
echo "rerank4_v3 done $(date)"
