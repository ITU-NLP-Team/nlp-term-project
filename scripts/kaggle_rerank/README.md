# Qwen3-Reranker-4B on the selected pool, on a free GPU (Kaggle)

The cluster allocation ran out before Qwen3-Reranker-4B could rescore the top-100 of the
pool that includes agentic RAG (`q3rr4@sel`, Sub-track 1a, train + dev). Scores from earlier
pools are reused, so only the new (question, document) pairs are exported and scored on a
GPU elsewhere, then merged back into the stage cache.

1. **Export** (on the machine with the caches, CPU only):
   `python scripts/kaggle_rerank/export_pairs.py --out kaggle_pairs` → `kaggle_pairs/pairs.jsonl`
2. **Score** on Kaggle (or any GPU): upload `pairs.jsonl` and `score_pairs.py` as a dataset,
   open `rerank_4b_kaggle.ipynb`, set *Accelerator: GPU T4 x2* and *Internet: On*, Run All,
   download `scores.zip`. The script uses the exact prompt, instruction, truncation
   (`max_length=1024`) and P("yes") score of `chronofuse.rerank.llm_pointwise`; checked against
   the cluster's Qwen3-Reranker-0.6B scores on the same pairs.
3. **Import**: unzip into `kaggle_scores/`, then
   `PYTHONPATH=scripts/kaggle_rerank python scripts/kaggle_rerank/import_scores.py --pairs kaggle_pairs/pairs.jsonl --scores kaggle_scores`
   writes `results/cache/<domain>/{train,dev}_1a/q3rr4@sel.json`; then
   `python -m chronofuse.bench report --split dev`, `--split train` and `python scripts/make_tables.py`.

On a T4 the model runs in fp16 (bf16 on Ampere and newer); scores differ from the cluster's bf16
ones only in the last digits.
