#!/bin/bash
#SBATCH -J cf-final-v3
#SBATCH -A cip001
#SBATCH -p a100x4q,gpu2dq
#SBATCH --gres=gpu:1
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 16
#SBATCH --mem=120G
#SBATCH --time=24:00:00
#SBATCH -o logs/final_v3.out
# After rag_v3 and big_reason: forward selection over all channels (v2 kept as *_v2), the
# selected pool, both rerankers on its top-100, reports.
source slurm/env.sh
ALL="--split train dev --subtrack 1a 1b"
M=results/metrics
for f in bench_dev bench_train bench_dev_perquery bench_train_perquery pool_selection; do
  [ -f $M/$f.json ] && [ ! -f $M/${f}_v2.json ] && cp $M/$f.json $M/${f}_v2.json
done
python -m chronofuse.bench select
python -m chronofuse.bench stage $ALL --stage pool_sel --force
python -m chronofuse.bench stage --split train dev --subtrack 1a 1b --stage q3rr06@sel --force
python -m chronofuse.bench stage --split train dev --subtrack 1a --stage q3rr4@sel --force
python -m chronofuse.bench report --split dev
python -m chronofuse.bench report --split train
echo "final_v3 done $(date)"
