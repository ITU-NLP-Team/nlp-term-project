# ChronoFuse

**Hybrid retrieval and LLM reranking for RETECO, SemEval-2027 Task 1, Track 1 (TEMPO).**

ChronoFuse ranks evidence for time-sensitive StackExchange questions (Sub-track 1a) and for
their reasoning steps (1b). It retrieves 200-word passages with BM25, a dense embedder and
ReasonIR-8B, expands each question with an LLM (hypothetical answer, sub-queries, neighbouring
events, reasoning), lets an LLM agent search again for missing evidence, fuses the channels
chosen on train and reranks the top-100. Evaluated on the complete RETECO v1.1 data (13 domains, 1.17M documents); it also shows
that matching dates, from rules or from an LLM, does not help.

| | |
|---|---|
| Task | [RETECO](https://datascienceuibk.github.io/RETECO/), Sub-tracks **1a** (whole query) and **1b** (step-wise) |
| Data | [`DataScience-UIBK/RETECO-SemEval2027`](https://huggingface.co/datasets/DataScience-UIBK/RETECO-SemEval2027) **v1.1** (latest): 13 domains, 1.17M docs (2.41M passages), 1,730 queries, 3,976 steps |
| Metric | nDCG@10 (`pytrec_eval`), mean per domain, macro-averaged over the 13 domains |
| Result (dev) | **1a 0.387**, **1b 0.365** nDCG@10 (official BM25: 0.115 / 0.118) |
| TEMPO leaderboard | **33.4** on all 1,730 questions (best published retriever: DiVeR 32.0), **33.4** on the 3,976 steps (ReasonIR 35.0) |
| Paper | ACL format, [`paper/main.pdf`](paper/main.pdf) |

## Results (dev, macro nDCG@10, all 13 domains)

Every choice (RM3 α, prior λ, pool channels and weights, final reranker) is selected on
**train**; dev is only evaluated. Full table with recall@100 and significance:
[`paper/tables/full.tex`](paper/tables/full.tex), raw numbers: `results/metrics/bench_dev.json`.

| System | 1a | 1b |
|---|---:|---:|
| BM25, document level (official baseline) | .115 | .118 |
| BM25, 200-word passages + MaxP | .197 | .223 |
| + year prior / year filter / temporal graph / LLM period filter (ablations) | ≤ .197 | ≤ .223 |
| query2doc with BM25 feedback (Qwen3-8B) | .242 | .223 |
| Dense, Qwen3-Embedding-0.6B | .297 | .314 |
| Neighbouring events + sub-queries (BM25 ⊕ dense) | .278 | .269 |
| ReasonIR-8B (full question; 1b: question + step) | .315 | .326 |
| ReasonIR-8B + Qwen3-8B reasoning | .336 | .321 |
| *RAG paradigms (same corpus, top-100):* metadata-enriched BM25 | .184 | .196 |
| Graph RAG over LLM entities / events (personalised PageRank) | .048 | .043 |
| Obsidian-style LLM wiki (40.8k pages) → cited documents | .123 | .143 |
| LLM wiki + one `[[link]]` hop | .151 | .169 |
| Agentic RAG (Qwen3-8B, 2 read–reflect–search rounds) | .359 | .359 |
| Train-selected hybrid pool without / with agentic RAG | .346 / .368 | .349 / .364 |
| Same pools, top-100 rescored by Qwen3-Reranker-4B (w/o / with agentic) | .387 / .377 | – |
| BM25 ⊕ dense top-100 → Qwen3-Reranker-4B (cross-decoder) | .352 | – |
| **ChronoFuse** (train-selected final: 1a 4B rerank of the pool w/o agentic; 1b agentic pool ⊕ BGE) | **.387** | **.365** |

Main findings: retrieval granularity (passages) explains most of the gap to the official
baseline; matching dates does not help, even with periods inferred by an LLM, because gold
documents mention the query's years *less* often than BM25's non-relevant top-10; LLM
feedback beats RM3; LLM-generated neighbouring events and ReasonIR-8B add complementary
candidates; agentic RAG is the strongest single channel, while an LLM wiki and graph RAG over
LLM-extracted entities fall far below vector retrieval (their pages / nodes cite the right
documents but cannot rank them); decoder LLM rerankers clearly beat encoder cross-encoders on
the same candidates.

RETECO's train + dev questions are exactly the 1,730 TEMPO questions, so the system can be
placed on the [TEMPO leaderboard](https://tempo-bench.github.io/leaderboard.html) (paper,
Table 3; our corpora are the deduplicated v1.1 ones and train was used for selection).

## Architecture

```
OFFLINE (per domain)                          ONLINE (per question / step)
documents.jsonl                               question ──► Qwen3-8B (vLLM, top-5 BM25 as feedback):
 ├─ 200-word passages (+ title), MaxP           │   query2doc, sub-queries, neighbouring events, reasoning
 │   ├─ BM25 (bm25s, streaming builder)         ▼
 │   ├─ Qwen3-Embedding-0.6B                  channels: BM25 / dense / ReasonIR with the expanded queries,
 │   └─ ReasonIR-8B                                     metadata index
 └─ Qwen3-1.7B metadata (period, events,      ├─► pool = weighted RRF of channels (forward selection on train)
     entities) → metadata BM25 index          └─► pool top-100 → Qwen3-Reranker (4B for 1a, 0.6B for 1b)
                                                         final = RRF(pool, reranked top-100) → top-10
```

## Project layout

```
.
├── src/chronofuse/
│   ├── bench.py              # staged benchmark: every stage cached per domain/split/sub-track
│   ├── systems.py            # systems over cached stages, train-side selection, reports, significance
│   ├── data/                 # RETECO loaders (queries, steps, guidance, qrels, corpus)
│   ├── metadata/             # temporal extraction, chunking, profiles, year index, LLM metadata
│   ├── indexing/             # BM25 (weighted queries, masks, streaming build), dense (FAISS)
│   ├── kg/                   # temporal knowledge graph (personalised PageRank)
│   ├── wiki/                 # LLM wiki: Obsidian vault (ingest / lint / query) + page index
│   ├── query/                # rule analyzer, LLM query planner (event chain, multi-query, q2d)
│   ├── llm/                  # vLLM, transformers (multi-GPU), llama.cpp and OpenAI-compatible clients
│   ├── retrieval/            # RRF, RM3 / temporal PRF, temporal prior, temporal RAPTOR, ReasonIR
│   ├── rerank/               # cross-encoder, Qwen3-Reranker (cross-decoder), listwise
│   ├── eval/                 # official nDCG@10 scoring, TREC I/O
│   ├── pipeline.py, cli.py   # `chronofuse build | run | evaluate` (index building, E0 runs)
├── slurm/                    # SLURM jobs used on the UHeM Altay A100 cluster
├── scripts/                  # data download, data analysis, paper tables/figures, official scorer
├── tests/                    # pytest unit tests
├── paper/                    # ACL paper (sections/, tables/ and figures/ are generated)
└── results/                  # cache/ (stages), metrics/ (JSON) — git-ignored
```

## Setup

```bash
conda env create -f environment.yml && conda activate reteco && pip install -e .
python scripts/download_data.py                      # RETECO v1.1, all 13 Track 1 domains
```

GPU stages (dense, rerankers, LLM planner) need `torch` with CUDA, `sentence-transformers`,
`transformers` and `vllm==0.8.5.post1`. On a CPU-only machine the same code falls back to
`bge-small`, MiniLM and a local Qwen2.5-1.5B GGUF via `llama-cpp-python`.

## Reproducing the benchmark

```bash
# 1) per domain: BM25 index + temporal profiles + doc store
chronofuse build --config configs/base.yaml --domains all
# 2) stages (each cached under results/cache/<domain>/<split>_<sub>/<stage>.json)
python -m chronofuse.bench stage --split train dev --subtrack 1a 1b \
  --stage bm25 bm25_full bm25_y0 bm25_y05 rm3_a03 rm3_a05 rm3_a07 tprf timefilter kg
python -m chronofuse.bench stage --split train dev --subtrack 1a 1b --stage dense dense_doc raptor raptor_t
python -m chronofuse.bench stage --split train dev --subtrack 1a 1b \
  --stage plan plan_fb llm_kw llm_q2d llm_multi llm_kw_fb llm_q2d_fb llm_multi_fb
python -m chronofuse.bench stage --split train dev --subtrack 1a 1b --stage pool ce_minilm ce_bge q3rr06 q3rr4
# LLM metadata (all documents, one worker per GPU) and ReasonIR vectors (all passages)
python -m chronofuse.metadata.llm_meta docs --worker 0 --workers 1
python -m chronofuse.retrieval.reasonir embed --worker 0 --workers 1
python -m chronofuse.bench stage --split train dev --subtrack 1a 1b --stage qmeta   # own process
python -m chronofuse.bench stage --split train dev --subtrack 1a 1b --stage nbr reason
python -m chronofuse.bench stage --split train dev --subtrack 1a 1b \
  --stage meta_kw meta_field meta_tf_bm25 meta_tf_dense nbr_bm25 nbr_hybrid rir rir_reason
# RAG paradigms: Obsidian-style LLM wiki per domain (data/wiki/<domain>), graph RAG, agentic RAG
python -m chronofuse.wiki.kb ingest && python -m chronofuse.wiki.kb lint   # all 13 domains
python -m chronofuse.bench stage --split train dev --subtrack 1a 1b \
  --stage wiki wiki_graph graph graph_nbr agentic
# reasoning from larger open LLMs (transformers 5 env, sharded over A100s; dev only)
CF_MODELS=/path/to/models python -m chronofuse.bench stage --split dev --subtrack 1a 1b \
  --stage reason_q4 reason_gemma4 reason_muse rir_reason_q4 rir_reason_gemma4 rir_reason_muse
# 4B reranker on the selected pool without a cluster GPU: export pairs, score them on Kaggle,
# import (scripts/kaggle_rerank/README.md)
# 3) train-side selection, selected pool, reports, paper tables
python -m chronofuse.bench select
python -m chronofuse.bench stage --split train dev --subtrack 1a 1b --stage pool_sel
python -m chronofuse.bench stage --split train dev --subtrack 1a 1b --stage ce_bge@sel q3rr06@sel q3rr4@sel
python -m chronofuse.bench report --split dev && python -m chronofuse.bench report --split train
python scripts/analyze_data.py --split train && python scripts/make_tables.py
```

On the cluster the same steps are the jobs in `slurm/` (`domain.sbatch` per domain, then
`llm2.sbatch`, `rerank.sbatch`, `mega.sbatch`; the metadata / ReasonIR round is
`submit_meta.sh`, `rir_embed.sbatch` and `final_v2.sbatch`; the RAG-paradigm round is
`rag_v3.sbatch`, `big_reason.sbatch` and `final_v3.sbatch`).

## Tests

```bash
make test
```

## Licence and attribution

Code: MIT. RETECO text is CC BY-SA 4.0 (Stack Exchange); annotations are CC BY 4.0.
Please cite TEMPO and RECOR (see `paper/reteco_refs.bib`).
