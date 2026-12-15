"""Build, lint and query an Obsidian-style LLM wiki for one RETECO domain.

Layout (one knowledge base per domain, ``data/wiki/<domain>/``)::

    AGENTS.md                 conventions for the LLM that maintains the wiki
    raw/{papers,websites,documents}/   sources; the domain corpus stays in docs.sqlite
    wiki/{concepts,entities,technologies,summaries}/*.md
    wiki/index.md, wiki/log.md
    wiki/_pages.jsonl         machine index: page -> type, summary, links, source documents
    scripts/{ingest,query,lint}.py

**Ingest.** Candidate pages are the entities, events and keywords that the small LLM
extracted from every document (:mod:`chronofuse.metadata.llm_meta`), kept when they occur in
at least ``MIN_DF`` documents and are not generic; subtopic labels become summary pages. For
each page an LLM reads excerpts of its source documents (spread over time) and writes the page:
type, a summary, the period it is about, aliases and links to related pages chosen among the
pages that co-occur with it. Every page cites all of its source documents.

**Query.** A question is matched against the pages (BM25 over title/aliases/summary/links and
dense page vectors, fused with RRF); the top pages vote for the documents they cite, and those
documents are ranked by RRF of the page votes with BM25 and dense retrieval restricted to them.
``hops=1`` also follows the [[links]] of the top pages (a graph walk over the wiki).
"""

from __future__ import annotations

import json
import logging
import os
import re
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import orjson

from ..config import resolve_path

log = logging.getLogger("chronofuse.wiki")

MIN_DF = 3  # a page needs at least this many source documents
MAX_DF_FRAC = 0.03  # ... and at most this share of the corpus (else it is too generic to route)
MAX_PAGES = int(os.getenv("CF_WIKI_PAGES", "3000"))  # concept/entity/technology/event pages
MAX_SUMMARIES = int(os.getenv("CF_WIKI_SUMMARIES", "300"))  # subtopic summary pages
N_EXCERPTS = 6
FOLDERS = {
    "concept": "concepts",
    "event": "concepts",
    "entity": "entities",
    "technology": "technologies",
    "summary": "summaries",
}

PAGE_SYSTEM = """You maintain an Obsidian-style wiki that a search engine uses to route \
questions to source documents from a StackExchange forum. Write ONE wiki page about the \
subject, using only the source excerpts. Return ONLY a JSON object with these keys:
"type": one of "concept", "entity", "technology", "event"
"summary": 60-120 words: what the subject is and what the sources say about it, naming the \
key dates, people, products and related events
"period": [first_year, last_year] the subject is about, or null
"aliases": up to 4 other names or spellings
"related": up to 6 names copied exactly from the candidate list that are most closely connected"""

SUMMARY_SYSTEM = """You maintain an Obsidian-style wiki that a search engine uses to route \
questions to source documents from a StackExchange forum. Write the SUMMARY page of one \
subtopic from the source excerpts. Return ONLY a JSON object with these keys:
"type": "summary"
"summary": 80-150 words: the questions, events and periods the sources on this subtopic cover
"period": [first_year, last_year] or null
"aliases": up to 4 other names for the subtopic
"related": up to 6 names copied exactly from the candidate list that are most closely connected"""

_STRS = {"type": "array", "items": {"type": "string"}}
PAGE_SCHEMA = {
    "type": "object",
    "properties": {
        "type": {"type": "string"},
        "summary": {"type": "string"},
        "period": {"anyOf": [{"type": "array", "items": {"type": "integer"}}, {"type": "null"}]},
        "aliases": _STRS,
        "related": _STRS,
    },
    "required": ["type", "summary", "period", "aliases", "related"],
}

AGENTS_MD = """# AGENTS.md — conventions for the LLM that maintains this wiki

This knowledge base compiles the **{domain}** StackExchange corpus of RETECO Track 1
({n_docs:,} documents) into an Obsidian wiki. The LLM writes and updates the pages; people
and the retriever read them.

## Layout
- `raw/` — sources. `raw/documents/` points to the domain corpus (`docs.sqlite`); `papers/`
  and `websites/` are for added sources.
- `wiki/concepts/` — ideas, mechanisms and **events** (frontmatter `type: event`, with a period)
- `wiki/entities/` — people, organisations, places, laws, coins
- `wiki/technologies/` — software, protocols, products, standards
- `wiki/summaries/` — one page per subtopic, summarising what its sources cover
- `wiki/index.md` — every page with a one-line summary; `wiki/log.md` — append-only ingest log
- `wiki/_pages.jsonl` — machine index (page, type, links, cited documents) used by `query.py`

## Page format
YAML frontmatter (`title`, `type`, `period`, `aliases`, `sources`), a summary written only
from the sources, `## Related` with `[[wikilinks]]` to existing pages, and `## Sources` citing
documents as `doc:<id>`. Never invent facts or links; prefer updating a page to creating a
near-duplicate.

## Scripts
- `python scripts/ingest.py` — (re)build pages from the corpus metadata with an LLM
- `python scripts/query.py "question"` — top pages and the documents they cite
- `python scripts/lint.py` — broken links, orphans, pages without sources, duplicates
"""

SCRIPT = """#!/usr/bin/env python
\"\"\"{doc}\"\"\"
import sys

from chronofuse.wiki.kb import cli

sys.exit(cli(["{cmd}", "--domain", "{domain}", *sys.argv[1:]]))
"""


# ---------------------------------------------------------------- paths ----
def kb_dir(domain: str) -> Path:
    return resolve_path(os.getenv("CF_WIKI", "data/wiki")) / domain


def norm(s: str) -> str:
    s = re.sub(r"[^\w\s\-.+#&']", " ", s.lower())
    return re.sub(r"\s+", " ", s).strip(" .-'")


def slug(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", norm(s)).strip("-")[:80] or "page"


def _ok_key(k: str) -> bool:
    return 2 < len(k) <= 60 and not k.replace(" ", "").isdigit()


# ----------------------------------------------------------------- plan ----
def plan(domain: str, meta: dict[str, dict], titles: dict[str, str]) -> list[dict]:
    """Candidate pages with their source documents and related-page candidates."""
    n = len(meta)
    max_df = max(30, int(MAX_DF_FRAC * n))
    docs_of: dict[str, set[str]] = defaultdict(set)
    surface: dict[str, Counter] = defaultdict(Counter)
    kind: dict[str, Counter] = defaultdict(Counter)
    topic_docs: dict[str, set[str]] = defaultdict(set)
    topic_surface: dict[str, Counter] = defaultdict(Counter)
    for d, m in meta.items():
        for field, k in (("en", "entity"), ("ev", "event"), ("kw", "concept")):
            for s in m.get(field, []):
                key = norm(s)
                if _ok_key(key):
                    docs_of[key].add(d)
                    surface[key][s.strip()] += 1
                    kind[key][k] += 1
        tp = norm(m.get("tp") or "")
        if _ok_key(tp):
            topic_docs[tp].add(d)
            topic_surface[tp][(m.get("tp") or "").strip()] += 1
    keys = [k for k, ds in docs_of.items() if MIN_DF <= len(ds) <= max_df]
    keys.sort(key=lambda k: -len(docs_of[k]))
    keys = keys[:MAX_PAGES]
    tkeys = [k for k, ds in topic_docs.items() if 5 <= len(ds) <= max(200, 10 * max_df)]
    tkeys.sort(key=lambda k: -len(topic_docs[k]))
    tkeys = tkeys[:MAX_SUMMARIES]

    page_keys = set(keys)
    keys_of_doc: dict[str, list[str]] = defaultdict(list)
    for k in keys:
        for d in docs_of[k]:
            keys_of_doc[d].append(k)
    pages = []
    for k, ds_map, surf, hint in [(k, docs_of, surface, None) for k in keys] + [
        (k, topic_docs, topic_surface, "summary") for k in tkeys
    ]:
        ds = ds_map[k]
        co = Counter(o for d in ds for o in keys_of_doc.get(d, ()) if o != k and o in page_keys)
        pages.append(
            {
                "key": k,
                "title": surf[k].most_common(1)[0][0],
                "hint": hint or kind[k].most_common(1)[0][0],
                "sources": sorted(ds),
                "candidates": [o for o, _ in co.most_common(12)],
            }
        )
    log.info("[%s] plan: %d pages + %d summaries (%d docs)", domain, len(keys), len(tkeys), n)
    return pages


def _excerpt_docs(sources: list[str], meta: dict[str, dict], k: int = N_EXCERPTS) -> list[str]:
    """Up to ``k`` source documents spread over time (sorted by LLM period)."""
    ds = sorted(sources, key=lambda d: ((meta.get(d) or {}).get("sy") or 9999, d))
    if len(ds) <= k:
        return ds
    return [ds[round(i * (len(ds) - 1) / (k - 1))] for i in range(k)]


def page_messages(p: dict, titles: dict, texts: dict, meta: dict, names: dict) -> list[dict]:
    lines = []
    for i, d in enumerate(_excerpt_docs(p["sources"], meta), 1):
        m = meta.get(d) or {}
        per = f"{m['sy']}-{m['ey']}" if m.get("sy") else "undated"
        body = " ".join(w[:40] for w in (texts.get(d) or "").split()[:70])[:600]
        lines.append(f"[{i}] ({per}) {titles.get(d, '')[:120]}\n{body}")
    user = (
        f"Subject: {p['title']}\n"
        + ("" if p["hint"] == "summary" else f"Extracted as: {p['hint']}\n")
        + f"Cited by {len(p['sources'])} documents.\n"
        + "Candidate related pages: "
        + "; ".join(names[c] for c in p["candidates"])
        + "\n\nSource excerpts:\n"
        + "\n\n".join(lines)
    )
    system = SUMMARY_SYSTEM if p["hint"] == "summary" else PAGE_SYSTEM
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def _parse(text: str) -> dict:
    from ..metadata.llm_meta import _loads

    try:
        d = _loads(text)
    except Exception:  # noqa: BLE001
        d = {}
    return d if isinstance(d, dict) else {}


def _period(x) -> list[int] | None:
    if isinstance(x, list) and len(x) == 2 and all(isinstance(v, int) for v in x):
        a, b = sorted(x)
        if 1000 <= a <= 2035 and 1000 <= b <= 2035:
            return [a, b]
    return None


# --------------------------------------------------------------- ingest ----
def ingest(domain: str, llm, limit: int | None = None) -> dict:
    """Plan the pages, let the LLM write them and save the Obsidian vault + machine index."""
    from ..bench import DomainContext
    from ..metadata.llm_meta import load_doc_meta

    t0 = time.time()
    ctx = DomainContext(domain)
    meta = load_doc_meta(domain)
    titles = {d: p.title for d, p in ctx.profiles.items()}
    pages = plan(domain, meta, titles)
    if limit:
        pages = pages[:limit]
    names = {p["key"]: p["title"] for p in pages}
    for p in pages:  # link candidates must be pages of this wiki
        p["candidates"] = [c for c in p["candidates"] if c in names]
    need = sorted({d for p in pages for d in _excerpt_docs(p["sources"], meta)})
    texts = ctx.store.get_many(need)
    convs = [page_messages(p, titles, texts, meta, names) for p in pages]
    log.info("[%s] writing %d pages with %s", domain, len(convs), getattr(llm, "model", "llm"))
    outs = llm.chat_many(convs, max_tokens=320, schema=PAGE_SCHEMA, cache=False)

    root = kb_dir(domain)
    for sub in ("raw/papers", "raw/websites", "raw/documents", "scripts"):
        (root / sub).mkdir(parents=True, exist_ok=True)
    for f in set(FOLDERS.values()):
        (root / "wiki" / f).mkdir(parents=True, exist_ok=True)
    by_key = {p["key"]: p for p in pages}
    pid_of = {}
    used: set[str] = set()
    recs = []
    for p, raw in zip(pages, outs):
        d = _parse(raw)
        typ = p["hint"] if p["hint"] == "summary" else str(d.get("type", p["hint"])).lower()
        typ = typ if typ in FOLDERS else p["hint"]
        s = slug(p["title"])
        while f"{FOLDERS[typ]}/{s}" in used:
            s += "-x"
        pid = f"{FOLDERS[typ]}/{s}"
        used.add(pid)
        pid_of[p["key"]] = pid
        recs.append(
            {
                "id": pid,
                "key": p["key"],
                "title": p["title"],
                "type": typ,
                "summary": " ".join(str(d.get("summary", "")).split())[:1500],
                "period": _period(d.get("period")),
                "aliases": [str(a)[:80] for a in (d.get("aliases") or [])][:4],
                "related_names": [str(r) for r in (d.get("related") or [])][:6],
                "sources": p["sources"],
            }
        )
    # resolve links: names the LLM chose among the candidates -> page ids
    by_norm = {norm(by_key[k]["title"]): k for k in by_key}
    by_norm.update({k: k for k in by_key})
    for r in recs:
        cands = by_key[r["key"]]["candidates"]
        links = []
        for name in r.pop("related_names"):
            k = by_norm.get(norm(name))
            if k and k in pid_of and k != r["key"] and (k in cands or len(links) < 2):
                links.append(pid_of[k])
        if not links:  # fall back to the strongest co-occurrence links
            links = [pid_of[c] for c in cands[:3] if c in pid_of]
        r["links"] = list(dict.fromkeys(links))
    _write_vault(domain, root, recs, titles, meta, len(meta), getattr(llm, "model", "llm"))
    log.info("[%s] wiki: %d pages in %.0fs", domain, len(recs), time.time() - t0)
    return {"pages": len(recs), "seconds": round(time.time() - t0)}


def _md(r: dict, title_of: dict, titles: dict, meta: dict) -> str:
    per = f"{r['period'][0]}–{r['period'][1]}" if r["period"] else "unknown"
    fm = [
        "---",
        f"title: {json.dumps(r['title'], ensure_ascii=False)}",
        f"type: {r['type']}",
        f"period: {json.dumps(r['period'])}",
        f"aliases: {json.dumps(r['aliases'], ensure_ascii=False)}",
        f"sources: {len(r['sources'])}",
        "---",
        "",
        f"# {r['title']}",
        "",
        f"*{r['type'].capitalize()} · period: {per}*",
        "",
        r["summary"] or "_(no summary)_",
        "",
        "## Related",
    ]
    fm += [f"- [[{lk}|{title_of.get(lk, lk)}]]" for lk in r["links"]] or ["- (none)"]
    fm += ["", "## Sources"]
    for d in r["sources"][:15]:
        m = meta.get(d) or {}
        yrs = f" ({m['sy']}–{m['ey']})" if m.get("sy") else ""
        fm.append(f"- doc:{d} — {titles.get(d, '')[:100]}{yrs}")
    if len(r["sources"]) > 15:
        fm.append(f"- … and {len(r['sources']) - 15} more (see `_pages.jsonl`)")
    return "\n".join(fm) + "\n"


def _write_vault(domain, root, recs, titles, meta, n_docs, model_name) -> None:
    title_of = {r["id"]: r["title"] for r in recs}
    for r in recs:
        (root / "wiki" / f"{r['id']}.md").write_text(_md(r, title_of, titles, meta))
    with open(root / "wiki" / "_pages.jsonl", "wb") as f:
        for r in recs:
            f.write(orjson.dumps(r) + b"\n")
    idx = [
        f"# {domain} wiki — index",
        "",
        f"{len(recs)} pages compiled from {n_docs:,} documents.",
        "",
    ]
    for typ in (
        "summary",
        "event",
        "concept",
        "entity",
        "technology",
    ):
        rs = sorted((r for r in recs if r["type"] == typ), key=lambda r: r["title"].lower())
        if not rs:
            continue
        idx += [f"## {typ.capitalize()} pages ({len(rs)})", ""]
        for r in rs:
            first = re.split(r"(?<=[.!?])\s", r["summary"], maxsplit=1)[0][:160]
            idx.append(f"- [[{r['id']}|{r['title']}]] — {first}")
        idx.append("")
    (root / "wiki" / "index.md").write_text("\n".join(idx))
    log_path = root / "wiki" / "log.md"
    head = "" if log_path.exists() else f"# {domain} wiki — log\n\n"
    with open(log_path, "a") as f:
        f.write(
            f"{head}- {time.strftime('%Y-%m-%d %H:%M')} ingest: {len(recs)} pages from "
            f"{n_docs:,} documents (metadata: Qwen3-1.7B; pages: {Path(model_name).name})\n"
        )
    (root / "AGENTS.md").write_text(AGENTS_MD.format(domain=domain, n_docs=n_docs))
    (root / "raw" / "documents" / "README.md").write_text(
        f"Source documents: `data/indexes/{domain}/docs.sqlite` ({n_docs:,} documents), "
        "cited in the wiki as `doc:<id>`.\n"
    )
    for cmd, doc in (
        ("ingest", "Rebuild the wiki pages from the corpus metadata with an LLM."),
        ("query", "Show the wiki pages and source documents for a question."),
        ("lint", "Check links, orphans, sources and duplicates."),
    ):
        (root / "scripts" / f"{cmd}.py").write_text(SCRIPT.format(doc=doc, cmd=cmd, domain=domain))


# ----------------------------------------------------------------- load ----
def load_pages(domain: str) -> list[dict]:
    p = kb_dir(domain) / "wiki" / "_pages.jsonl"
    if not p.exists():
        raise RuntimeError(f"no wiki for {domain}: run `python -m chronofuse.wiki.kb ingest`")
    with open(p, "rb") as f:
        return [orjson.loads(line) for line in f]


def page_text(r: dict, title_of: dict) -> str:
    rel = " ".join(title_of.get(lk, "") for lk in r["links"])
    return f"{r['title']} {r['title']} {' '.join(r['aliases'])} {r['summary']} {rel}"


# ----------------------------------------------------------------- lint ----
def lint(domain: str) -> dict:
    recs = load_pages(domain)
    ids = {r["id"] for r in recs}
    inbound = Counter(lk for r in recs for lk in r["links"])
    titles = Counter(norm(r["title"]) for r in recs)
    rep = {
        "pages": len(recs),
        "broken_links": sum(lk not in ids for r in recs for lk in r["links"]),
        "orphans": sum(1 for r in recs if inbound[r["id"]] == 0),
        "no_sources": sum(1 for r in recs if not r["sources"]),
        "empty_summary": sum(1 for r in recs if not r["summary"]),
        "duplicate_titles": sum(c - 1 for c in titles.values() if c > 1),
        "mean_links": round(sum(len(r["links"]) for r in recs) / max(len(recs), 1), 2),
        "mean_sources": round(sum(len(r["sources"]) for r in recs) / max(len(recs), 1), 1),
        "types": dict(Counter(r["type"] for r in recs)),
    }
    (kb_dir(domain) / "wiki" / "lint.json").write_text(json.dumps(rep, indent=1))
    return rep


# ---------------------------------------------------------------- query ----
class WikiIndex:
    """Page-level BM25 + dense index of one domain's wiki."""

    def __init__(self, domain: str, embedder=None):
        from ..indexing.bm25_index import BM25Index

        self.domain = domain
        self.recs = load_pages(domain)
        self.by_id = {r["id"]: r for r in self.recs}
        title_of = {r["id"]: r["title"] for r in self.recs}
        texts = [page_text(r, title_of) for r in self.recs]
        self.bm25 = BM25Index().build([f"{r['id']}#0" for r in self.recs], texts)
        self.vec = None
        if embedder is not None:
            path = kb_dir(domain) / "wiki" / "_page_emb.npy"
            if path.exists() and np.load(path, mmap_mode="r").shape[0] == len(self.recs):
                self.vec = np.load(path).astype(np.float32)
            else:
                self.vec = embedder.docs(texts).astype(np.float32)
                np.save(path, self.vec.astype(np.float16))

    def pages(self, text: str, qv: np.ndarray | None, k: int = 10) -> list[tuple[str, float]]:
        from ..retrieval.fusion import rrf

        runs = {"bm25": self.bm25.search_weighted(self.bm25.query_weights(text), 30)}
        if qv is not None and self.vec is not None:
            s = self.vec @ qv.astype(np.float32)
            top = np.argsort(-s)[:30]
            runs["dense"] = [(self.recs[i]["id"], float(s[i])) for i in top]
        return rrf(runs, top=k)

    def expand(self, pages: list[tuple[str, float]], hops: int) -> list[tuple[str, float]]:
        """Add the [[links]] of the given pages (weight 0.5 per hop)."""
        out = dict(pages)
        frontier = [p for p, _ in pages]
        for h in range(hops):
            nxt = []
            for rank, p in enumerate(frontier):
                for lk in self.by_id.get(p, {}).get("links", []):
                    if lk in self.by_id and lk not in out:
                        out[lk] = 0.5 ** (h + 1) / (60 + rank + 1)
                        nxt.append(lk)
            frontier = nxt
        return sorted(out.items(), key=lambda kv: -kv[1])

    def doc_votes(self, pages: list[tuple[str, float]]) -> list[tuple[str, float]]:
        """Documents cited by the pages, scored by the pages' RRF scores."""
        votes: dict[str, float] = defaultdict(float)
        for p, s in pages:
            r = self.by_id.get(p)
            if r is None:
                continue
            w = s / max(1.0, np.log2(1 + len(r["sources"])))  # broad pages vote less per doc
            for d in r["sources"]:
                votes[d] += w
        return sorted(votes.items(), key=lambda kv: -kv[1])


# ------------------------------------------------------------------ cli ----
def cli(argv: list[str] | None = None) -> int:
    import argparse

    from ..data.reteco import TRACK1_DOMAINS

    ap = argparse.ArgumentParser("chronofuse.wiki.kb")
    ap.add_argument("cmd", choices=["ingest", "lint", "query", "plan"])
    ap.add_argument("--domain", nargs="+", default=list(TRACK1_DOMAINS))
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("text", nargs="?", default="")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    if a.cmd == "ingest":
        from ..bench import model

        llm = model("llm")
        for d in a.domain:
            if (kb_dir(d) / "wiki" / "_pages.jsonl").exists() and not a.limit:
                log.info("[%s] wiki exists, skipped", d)
                continue
            try:
                print(d, ingest(d, llm, a.limit), flush=True)
            except Exception:  # noqa: BLE001 - unattended: keep going with the other domains
                log.exception("[%s] wiki ingest FAILED", d)
    elif a.cmd == "plan":
        from ..bench import DomainContext
        from ..metadata.llm_meta import load_doc_meta

        for d in a.domain:
            meta = load_doc_meta(d)
            titles = {k: p.title for k, p in DomainContext(d).profiles.items()}
            ps = plan(d, meta, titles)
            print(d, len(ps), [p["title"] for p in ps[:15]], flush=True)
    elif a.cmd == "lint":
        for d in a.domain:
            print(d, lint(d), flush=True)
    else:
        for d in a.domain:
            wi = WikiIndex(d)
            pages = wi.pages(a.text, None, 8)
            for p, s in pages:
                r = wi.by_id[p]
                print(f"{s:.4f} [[{p}]] {r['title']} ({len(r['sources'])} docs)")
            print("documents:", [d_ for d_, _ in wi.doc_votes(pages)[:10]])
    return 0


if __name__ == "__main__":
    import sys

    from ..llm.vllm_client import hard_exit

    code = cli()
    sys.stdout.flush()
    hard_exit(code) if "ingest" in sys.argv else sys.exit(code)
