"""Score exported (query, candidate) pairs with Qwen3-Reranker-4B on one or more GPUs.

Standalone (torch + transformers only), for a Kaggle / Colab notebook. The prompt, instruction,
truncation and score (P("yes") from the yes/no logits) are those of
``chronofuse.rerank.llm_pointwise.LLMPointwiseReranker`` with ``max_length=1024``.

    python score_pairs.py --pairs pairs.jsonl --out scores            # all visible GPUs
    python score_pairs.py --pairs pairs.jsonl --out scores --shard 0 --nshards 2 --gpu 0

Each shard appends ``{"id": ..., "s": ...}`` lines to ``<out>/scores_<shard>.jsonl`` and skips
ids already there, so an interrupted run resumes where it stopped.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

MODEL = "Qwen/Qwen3-Reranker-4B"
MAX_LENGTH = 1024
INSTRUCTION = (
    "Given a time-sensitive question from a StackExchange forum, judge whether the document "
    "contains evidence that helps answer it, including information about the relevant events "
    "and time period"
)
PREFIX = (
    "<|im_start|>system\nJudge whether the Document meets the requirements based on the Query "
    'and the Instruct provided. Note that the answer can only be "yes" or "no".<|im_end|>\n'
    "<|im_start|>user\n"
)
SUFFIX = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"


def p_yes(model, batch, yes: int, no: int) -> list[float]:
    import torch

    logits = model(**batch, logits_to_keep=1).logits[:, -1, :].float()
    two = torch.stack([logits[:, no], logits[:, yes]], dim=1)
    return torch.log_softmax(two, dim=1)[:, 1].exp().tolist()


def run_shard(a) -> None:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if torch.cuda.is_available():
        dev = f"cuda:{a.gpu}"
        major = torch.cuda.get_device_capability(a.gpu)[0]
        dtype = torch.bfloat16 if major >= 8 else torch.float16  # T4 / P100: no fast bf16
    else:  # CPU, for a quick check with a small model
        dev, dtype = "cpu", torch.float32
    tok = AutoTokenizer.from_pretrained(a.model, padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=dtype).to(dev).eval()
    yes, no = tok.convert_tokens_to_ids("yes"), tok.convert_tokens_to_ids("no")
    pre = tok.encode(PREFIX, add_special_tokens=False)
    suf = tok.encode(SUFFIX, add_special_tokens=False)

    def encode(query: str, doc: str) -> list[int]:
        q = tok.encode(f"<Instruct>: {INSTRUCTION}\n<Query>: {query}\n", add_special_tokens=False)
        q = q[: MAX_LENGTH // 3]
        budget = MAX_LENGTH - len(pre) - len(suf) - len(q)
        d = tok.encode(f"<Document>: {doc}", add_special_tokens=False)[: max(16, budget)]
        return pre + q + d + suf

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"scores_{a.shard}.jsonl"
    done = set()
    if path.exists():
        for line in path.open():
            try:
                done.add(json.loads(line)["id"])
            except (ValueError, KeyError):
                pass
    rows = []
    for i, line in enumerate(open(a.pairs)):
        if a.limit is not None and i >= a.limit:
            break
        if i % a.nshards != a.shard:
            continue
        r = json.loads(line)
        if r["id"] not in done:
            rows.append((r["id"], encode(r["query"], r["text"])))
    rows.sort(key=lambda x: len(x[1]))  # similar lengths per batch
    print(f"shard {a.shard}: {len(rows)} to score ({len(done)} done), {dtype}", flush=True)
    t0, n = time.time(), 0
    with path.open("a") as f, torch.inference_mode():
        for b in range(0, len(rows), a.batch_size):
            chunk = rows[b : b + a.batch_size]
            batch = tok.pad(
                {"input_ids": [ids for _, ids in chunk]}, padding=True, return_tensors="pt"
            )
            batch = {k: v.to(dev) for k, v in batch.items()}
            vals = p_yes(model, batch, yes, no)
            for j, v in enumerate(vals):
                if v != v:  # NaN (fp16 overflow): retry alone, without padding
                    one = tok.pad({"input_ids": [chunk[j][1]]}, return_tensors="pt")
                    vals[j] = p_yes(model, {k: x.to(dev) for k, x in one.items()}, yes, no)[0]
            for (i, _), v in zip(chunk, vals):
                f.write(json.dumps({"id": i, "s": None if v != v else round(v, 6)}) + "\n")
            f.flush()
            n += len(chunk)
            if (b // a.batch_size) % 50 == 0:
                el = time.time() - t0
                print(
                    f"shard {a.shard}: {n}/{len(rows)} in {el / 60:.1f} min, "
                    f"eta {(len(rows) - n) * el / max(n, 1) / 60:.0f} min",
                    flush=True,
                )
    print(f"shard {a.shard}: done, {n} pairs in {(time.time() - t0) / 60:.1f} min", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", required=True)
    ap.add_argument("--out", default="scores")
    ap.add_argument("--shard", type=int, default=None)
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--limit", type=int, default=None, help="score only the first N pairs")
    a = ap.parse_args()
    if a.shard is not None:
        run_shard(a)
        return
    import torch

    n = max(1, torch.cuda.device_count())
    procs = [
        subprocess.Popen(
            [
                sys.executable,
                __file__,
                "--pairs",
                a.pairs,
                "--out",
                a.out,
                "--shard",
                str(i),
                "--nshards",
                str(n),
                "--gpu",
                str(i),
                "--batch-size",
                str(a.batch_size),
                "--model",
                a.model,
            ]
            + (["--limit", str(a.limit)] if a.limit else []),
            env=os.environ.copy(),
        )
        for i in range(n)
    ]
    codes = [p.wait() for p in procs]
    print("exit codes", codes, flush=True)
    if any(codes):
        sys.exit(1)


if __name__ == "__main__":
    main()
