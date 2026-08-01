"""Optional HTTP API.

Models and indexes load once at startup and are reused across requests -- a
cold cross-encoder load per request would dominate latency entirely.
"""

from __future__ import annotations

from pathlib import Path


def create_app(index_dir: str | Path = "data/index"):
    from fastapi import FastAPI, Query

    from qa_search.retrieve.pipeline import SearchPipeline

    app = FastAPI(title="qa-search", version="0.1.0")
    pipeline = SearchPipeline(index_dir)
    default_mode = "hybrid+rerank" if pipeline.has_dense() else "bm25"

    @app.on_event("startup")
    def _warm() -> None:
        # First query otherwise pays for model loading. Failure is non-fatal:
        # the lexical path still serves.
        try:
            pipeline.search("warmup", mode=default_mode, top_k=1)
        except Exception:  # noqa: BLE001
            pass

    @app.get("/health")
    def health() -> dict:
        return {
            "status": "ok",
            "entries": pipeline.lexical.count(),
            "mode": default_mode,
        }

    @app.get("/search")
    def search(
        q: str = Query(..., min_length=1),
        k: int = Query(5, ge=1, le=50),
        mode: str = Query(default_mode),
        explain: bool = Query(False),
    ) -> dict:
        results = pipeline.search(q, mode=mode, top_k=k)
        return {
            "query": q,
            "mode": mode,
            "confident": pipeline.is_confident(results),
            "results": [
                {
                    "entry_id": r.entry.entry_id,
                    "question": r.entry.question,
                    "answer": r.entry.answer,
                    "tags": r.entry.tags,
                    "score": r.score,
                    **({"explain": r.explain} if explain else {}),
                }
                for r in results
            ],
        }

    return app
