"""Export the (topic, document) pairs Qwen3-Reranker-4B still has to score on the selected
pool (Sub-track 1a, train + dev), with the exact reranker inputs, for scoring on a GPU
elsewhere (``score_pairs.py``, e.g. on Kaggle). Scores computed on earlier pools are reused.

    python scripts/kaggle_rerank/export_pairs.py --out kaggle_pairs   # on the machine with the caches

Writes ``<out>/pairs.jsonl``: one line per pair with its id, query and rendered candidate
text. Resumable per domain/split (``<out>/parts``).
"""

from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path

from chronofuse.bench import (
    DEPTH,
    DomainContext,
    load_stage,
    load_topics,
    rerank_query,
)
from chronofuse.data.reteco import TRACK1_DOMAINS

NAME, POOL = "q3rr4", "pool_sel"
PREVIOUS = (NAME, f"{NAME}@sel", f"{NAME}@sel_v1", f"{NAME}@sel_v2")


def known_scores(domain: str, split: str, sub: str) -> dict[str, dict[str, float]]:
    known: dict[str, dict[str, float]] = {}
    for name in PREVIOUS:
        for q, r in (load_stage(domain, split, sub, name) or {}).items():
            known.setdefault(q, {}).update(map(tuple, r))
    return known


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="kaggle_pairs")
    ap.add_argument("--splits", nargs="+", default=["dev", "train"])
    ap.add_argument("--sub", default="1a")
    a = ap.parse_args()
    out = Path(a.out)
    (out / "parts").mkdir(parents=True, exist_ok=True)
    for dom in TRACK1_DOMAINS:
        for split in a.splits:
            part = out / "parts" / f"{dom}__{split}_{a.sub}.jsonl"
            if part.exists():
                continue
            ctx = DomainContext(dom)
            pool = load_stage(dom, split, a.sub, POOL) or {}
            known = known_scores(dom, split, a.sub)
            rows = []
            for t in load_topics(dom, split, a.sub):
                docs = [d for d, _ in pool.get(t.qid, [])[:DEPTH]]
                todo = [d for d in docs if d not in known.get(t.qid, {})]
                if not todo:
                    continue
                q = rerank_query(t)
                for d, text in zip(todo, ctx.candidate_texts(t, todo)):
                    rows.append(
                        {
                            "domain": dom,
                            "split": split,
                            "sub": a.sub,
                            "qid": t.qid,
                            "doc": d,
                            "query": q,
                            "text": text,
                        }
                    )
            tmp = part.with_suffix(".tmp")
            tmp.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
            tmp.rename(part)
            print(dom, split, len(rows), flush=True)
            del ctx
            gc.collect()
    # one file, ids in a fixed order
    n = 0
    with (out / "pairs.jsonl").open("w") as f:
        for part in sorted((out / "parts").glob("*.jsonl")):
            for line in part.open():
                r = json.loads(line)
                r["id"] = n
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
                n += 1
    print("pairs", n, flush=True)


if __name__ == "__main__":
    main()
