# qa-search

Offline search over a Q&A corpus. Takes a natural-language question, returns the
best matching **existing** entries, ranked. No answer generation, no network at
query time.

## Why it is built this way

Users don't phrase questions the way the FAQ author did — "my card got declined"
has to find "Why was my payment rejected?". But queries also carry tokens that
must match literally: error codes, SKUs, version numbers. Keyword search handles
the second and fails the first; embeddings do the reverse. So both run, and
their results are fused.

```
query
  ├─ BM25 (SQLite FTS5)        top 100   exact terms, codes, rare words
  └─ bi-encoder (bge + FAISS)  top 100   paraphrases, vocabulary mismatch
        └─ Reciprocal Rank Fusion         top 50
              └─ cross-encoder rerank      top 10
                    └─ confidence gate
```

Each stage earns its place on the eval numbers below, not on principle.

## Setup

```bash
pip install -e .            # BM25 baseline only, no heavy deps
pip install -e .[dense]     # + embeddings and reranking (~2GB: torch)
```

## Use

```bash
qa-search build --source data/sample_faq.jsonl --spell
qa-search search "my card keeps getting rejected" --explain
qa-search evaluate --failures 10
qa-search calibrate                      # pick the confidence threshold
qa-search serve                          # HTTP API on :8000
```

Without the `dense` extra, `build --no-dense` and `--mode bm25` still work; the
CLI's `auto` mode degrades to BM25 when no dense index is present.

### Corpus format

JSONL, JSON, or CSV. Question and answer are required; everything else optional.
Common column aliases (`q`/`title`, `a`/`body`/`content`) are recognized.

```json
{"entry_id": "pay-declined",
 "question": "Why was my payment declined?",
 "alt_questions": ["Why did my card get rejected?"],
 "answer": "Payments are declined when...",
 "tags": ["billing"]}
```

`alt_questions` is the cheapest quality lever available: each phrasing gets its
own embedding but maps back to one entry, so an entry can be reachable many ways
while still occupying a single result slot.

## Evaluation

The ablation harness is the point. It answers whether a stage helps *this*
corpus, which published benchmark numbers cannot.

```bash
qa-search evaluate -c bm25 -c dense -c hybrid -c hybrid+rerank
```

Read two columns: **R@50** is the retrieval ceiling (a reranker cannot recover
what retrieval dropped), **nDCG@10** is the final ordering. R@50 should rise
from `bm25` to `hybrid`; nDCG@10 should rise sharply from `hybrid` to
`hybrid+rerank`. If dense doesn't move R@50, suspect normalization divergence
between index and query time, or the bge query prefix leaking onto passages.

`--failures N` prints queries where the right entry missed rank 1. Reading those
beats swapping models — most of the remaining wins live in `config/synonyms.yaml`.

## Tuning knobs, in order of payoff

1. **`config/synonyms.yaml`** — grow it from real query logs. Expansion is
   additive, so exact-match signal survives.
2. **`alt_questions`** on high-traffic entries.
3. **`QUESTION_WEIGHT`** in `index/lexical.py` (default 3:1 over the answer body).
4. Rerank depth (`RERANK_K`, default 50) — the p95 latency lever.
5. The embedding model. Last, not first.

## Layout

| Path | Role |
|---|---|
| `ingest/normalize.py` | NFKC, synonyms, spelling — **shared by index and query time** |
| `index/lexical.py` | FTS5 BM25 |
| `index/dense.py` | bge encoding + FAISS (exact under 100k vectors, HNSW above) |
| `retrieve/fuse.py` | RRF |
| `retrieve/rerank.py` | cross-encoder |
| `retrieve/pipeline.py` | stage orchestration, `--explain`, confidence gate |
| `eval/` | metrics and the ablation harness |

The one invariant worth guarding: `normalize.py` must be applied identically
when building the index and when running a query. Divergence there degrades
recall silently, and nothing in the output looks wrong.
