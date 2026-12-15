"""Merge scores computed elsewhere (``score_pairs.py``) into the ``q3rr4@sel`` stage cache.

For every topic of the exported splits, the selected pool's top-100 is scored with the new
scores plus those reused from earlier pools, exactly as the ``q3rr4@sel`` stage would do.

    python scripts/kaggle_rerank/import_scores.py --pairs kaggle_pairs/pairs.jsonl \
        --scores kaggle_scores/            # directory with scores_*.jsonl
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

from export_pairs import NAME, POOL, known_scores  # same directory

from chronofuse.bench import DEPTH, load_stage, save_stage
from chronofuse.data.reteco import TRACK1_DOMAINS


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", required=True)
    ap.add_argument("--scores", required=True)
    ap.add_argument("--splits", nargs="+", default=["dev", "train"])
    ap.add_argument("--sub", default="1a")
    a = ap.parse_args()
    score = {}
    for f in Path(a.scores).glob("scores_*.jsonl"):
        for line in f.open():
            try:
                r = json.loads(line)
            except ValueError:  # a line cut off when the session stopped
                continue
            score[r["id"]] = r["s"]
    new: dict[tuple, dict[str, dict[str, float]]] = defaultdict(lambda: defaultdict(dict))
    missing = nan = 0
    for line in open(a.pairs):
        r = json.loads(line)
        s = score.get(r["id"], "missing")
        if s == "missing":
            missing += 1
            continue
        if s is None:
            nan += 1
            s = 0.0
        new[(r["domain"], r["split"], r["sub"])][r["qid"]][r["doc"]] = s
    if missing:
        raise SystemExit(f"{missing} pairs have no score yet: finish the scoring run first")
    for dom in TRACK1_DOMAINS:
        for split in a.splits:
            sub, by_q = a.sub, new.get((dom, split, a.sub), {})
            pool = load_stage(dom, split, sub, POOL) or {}
            known = known_scores(dom, split, sub)
            out = {}
            for qid, ranked in pool.items():
                have = {**known.get(qid, {}), **by_q.get(qid, {})}
                docs = [d for d, _ in ranked[:DEPTH]]
                lost = [d for d in docs if d not in have]
                if lost:
                    raise SystemExit(f"{dom}/{split}_{sub} {qid}: {len(lost)} documents unscored")
                out[qid] = sorted(([d, round(have[d], 6)] for d in docs), key=lambda x: -x[1])
            save_stage(dom, split, sub, f"{NAME}@sel", out)
            print(dom, split, sub, len(out), "topics", flush=True)
    print(f"imported {len(score)} scores ({nan} non-finite set to 0)", flush=True)


if __name__ == "__main__":
    main()
