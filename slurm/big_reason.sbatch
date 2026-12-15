#!/bin/bash
#SBATCH -J cf-big-reason
#SBATCH -A cip001
#SBATCH -p a100x4q,gpu2dq
#SBATCH --gres=gpu:1
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 16
#SBATCH --mem=120G
#SBATCH --time=12:00:00
#SBATCH -o logs/big_reason_%j.out
# Reasoning for ReasonIR from a large open LLM (BF16 / A100-compatible int4 weights, sharded
# over the node's A100s with transformers; see src/chronofuse/llm/hf_chat.py). Runs in env2
# (transformers 5, torch cu126: the driver supports CUDA <= 12.5), then ReasonIR in the main env.
# usage: sbatch --export=ALL,TAG=gemma4 slurm/big_reason.sbatch   (TAG in q4 gemma4 muse)
#        Qwen4 BF16 (114 GB) needs two A100s: sbatch -p a100x4q --gres=gpu:2 --export=ALL,TAG=q4 ...
source slurm/env.sh
TAG=${TAG:-q4}
ALL="--split dev --subtrack 1a 1b"  # dev only: a comparison row, not a pool channel
export CF_MODELS=$CF/models CF_BIG_BS=${CF_BIG_BS:-48} HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
PYTHONPATH=$CF/proj/src $CF/env2/bin/python -m chronofuse.bench stage $ALL --stage reason_$TAG
source slurm/rir_env.sh
[ "$RIR_PY" != FAIL ] && PYTHONPATH=$RIR_PY python -m chronofuse.bench stage $ALL --stage rir_reason_$TAG
echo "big_reason $TAG done $(date)"
