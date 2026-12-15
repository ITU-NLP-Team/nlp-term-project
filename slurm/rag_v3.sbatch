#!/bin/bash
#SBATCH -J cf-rag-v3
#SBATCH -A cip001
#SBATCH -p a100x4q,gpu2dq
#SBATCH --gres=gpu:1
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 32
#SBATCH --time=36:00:00
#SBATCH -o logs/rag_v3.out
# RAG paradigms over the same corpus (all resumable):
#   1. LLM wiki: Qwen3-8B compiles every domain into an Obsidian vault (data/wiki/<domain>)
#   2. wiki / wiki_graph / graph / graph_nbr channels
#   3. agentic RAG (Qwen3-8B, two read-reflect-search rounds)
source slurm/env.sh
ALL="--split train dev --subtrack 1a 1b"
python -m chronofuse.wiki.kb ingest
python -m chronofuse.wiki.kb lint
python -m chronofuse.bench stage $ALL --stage wiki wiki_graph graph graph_nbr
python -m chronofuse.bench stage --split train dev --subtrack 1a --stage agentic
python -m chronofuse.bench stage --split train dev --subtrack 1b --stage agentic
echo "rag_v3 done $(date)"
