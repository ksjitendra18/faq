"""Command line interface."""

from __future__ import annotations

import json
from pathlib import Path

import typer

from qa_search.eval.run_eval import find_failures, format_table, load_gold, run_config
from qa_search.retrieve.pipeline import MODES, SearchConfig, SearchPipeline

app = typer.Typer(add_completion=False, help="Offline hybrid search over a Q&A corpus.")

DEFAULT_INDEX = "data/index"
DEFAULT_SYNONYMS = "config/synonyms.yaml"


@app.command()
def build(
    source: str = typer.Option(..., "--source", "-s", help="Corpus file (.jsonl/.json/.csv)"),
    index_dir: str = typer.Option(DEFAULT_INDEX, "--index-dir"),
    synonyms: str = typer.Option(DEFAULT_SYNONYMS, "--synonyms"),
    dense: bool = typer.Option(True, "--dense/--no-dense", help="Also build embeddings"),
    spell: bool = typer.Option(False, "--spell", help="Build the SymSpell corrector"),
    model: str = typer.Option(None, "--model", help="Override the embedding model"),
) -> None:
    """Build the search indexes from a corpus file."""
    from qa_search.index.build import build_indexes

    try:
        counts = build_indexes(
            source=source,
            index_dir=index_dir,
            synonyms_path=synonyms,
            with_dense=dense,
            spell=spell,
            model_name=model,
        )
    except RuntimeError as exc:
        # Missing optional deps should not look like a crash.
        typer.secho(str(exc), fg=typer.colors.RED)
        raise typer.Exit(1) from exc

    for key, val in counts.items():
        typer.echo(f"{key:>16}: {val}")
    typer.secho(f"indexes written to {index_dir}", fg=typer.colors.GREEN)


@app.command()
def search(
    query: str = typer.Argument(..., help="The question to search for"),
    index_dir: str = typer.Option(DEFAULT_INDEX, "--index-dir"),
    mode: str = typer.Option("auto", "--mode", "-m", help=f"auto|{'|'.join(MODES)}"),
    top_k: int = typer.Option(5, "--top-k", "-k"),
    explain: bool = typer.Option(False, "--explain", help="Show per-stage ranks"),
    as_json: bool = typer.Option(False, "--json"),
) -> None:
    """Search the index."""
    pipeline = SearchPipeline(index_dir, SearchConfig(top_k=top_k))
    mode = _resolve_mode(mode, pipeline)

    try:
        results = pipeline.search(query, mode=mode, top_k=top_k)
    except RuntimeError as exc:
        typer.secho(str(exc), fg=typer.colors.RED)
        raise typer.Exit(1) from exc

    if as_json:
        typer.echo(
            json.dumps(
                [
                    {"score": r.score, "explain": r.explain, **r.entry.to_dict()}
                    for r in results
                ],
                indent=2,
            )
        )
        return

    if not results:
        typer.secho("no matches", fg=typer.colors.YELLOW)
        return
    if not pipeline.is_confident(results):
        typer.secho("low confidence -- closest matches below:", fg=typer.colors.YELLOW)

    typer.secho(f"mode={mode}", fg=typer.colors.BRIGHT_BLACK)
    for i, res in enumerate(results, start=1):
        typer.secho(f"\n{i}. {res.entry.question}", fg=typer.colors.CYAN, bold=True)
        typer.echo(f"   {_truncate(res.entry.answer, 200)}")
        meta = f"   score={res.score:.4f}  id={res.entry.entry_id}"
        if explain:
            ex = res.explain
            meta += (
                f"  bm25={_fmt(ex['bm25_rank'])}"
                f"  dense={_fmt(ex['dense_rank'])}"
                f"  fused={_fmt(ex['fused_rank'])}"
                f"  rerank={_fmt(ex['rerank_score'], '.3f')}"
            )
        typer.secho(meta, fg=typer.colors.BRIGHT_BLACK)


@app.command()
def evaluate(
    gold: str = typer.Option("data/gold.jsonl", "--gold", "-g"),
    index_dir: str = typer.Option(DEFAULT_INDEX, "--index-dir"),
    config: list[str] = typer.Option(None, "--config", "-c", help="Repeatable mode name"),
    failures: int = typer.Option(0, "--failures", help="Show N failing queries"),
) -> None:
    """Run the ablation harness over the gold set."""
    pipeline = SearchPipeline(index_dir)
    gold_set = load_gold(gold)
    if not gold_set:
        typer.secho(f"no gold queries in {gold}", fg=typer.colors.RED)
        raise typer.Exit(1)

    modes = list(config) if config else _available_modes(pipeline)
    rows = {}
    for mode in modes:
        if mode not in MODES:
            typer.secho(f"skipping unknown config {mode!r}", fg=typer.colors.YELLOW)
            continue
        typer.secho(f"running {mode}...", fg=typer.colors.BRIGHT_BLACK, err=True)
        rows[mode] = run_config(pipeline, gold_set, mode)

    typer.echo(f"\n{len(gold_set)} queries\n")
    typer.echo(format_table(rows))

    if failures:
        best = modes[-1]
        typer.echo(f"\nfailures under {best} (correct entry not at rank 1):\n")
        for query, relevant, ranked in find_failures(pipeline, gold_set, best, failures):
            typer.echo(f"  q: {query}")
            typer.echo(f"     want: {sorted(relevant)}")
            typer.echo(f"     got:  {ranked}\n")


@app.command()
def calibrate(
    gold: str = typer.Option("data/gold.jsonl", "--gold", "-g"),
    index_dir: str = typer.Option(DEFAULT_INDEX, "--index-dir"),
    target_precision: float = typer.Option(0.9, "--target-precision"),
) -> None:
    """Pick the confidence threshold for the "no confident match" gate.

    Sweeps candidate thresholds over the gold set and reports the lowest one that
    still hits the target precision on answered queries -- trading coverage for
    correctness deliberately rather than by accident.
    """
    pipeline = SearchPipeline(index_dir)
    gold_set = load_gold(gold)
    mode = "hybrid+rerank" if pipeline.has_dense() else "bm25"

    scored: list[tuple[float, bool]] = []
    for query, relevant in gold_set:
        results = pipeline.search(query, mode=mode, top_k=1)
        if not results:
            continue
        top = results[0]
        score = top.explain.get("rerank_score")
        scored.append((float(score if score is not None else top.score), top.entry.entry_id in relevant))

    if not scored:
        typer.secho("nothing to calibrate", fg=typer.colors.RED)
        raise typer.Exit(1)

    typer.echo(f"mode={mode}  n={len(scored)}\n")
    typer.echo(f"{'threshold':>10}{'coverage':>10}{'precision':>11}")
    best: float | None = None
    for threshold in sorted({round(s, 2) for s, _ in scored}):
        answered = [(s, ok) for s, ok in scored if s >= threshold]
        if not answered:
            continue
        coverage = len(answered) / len(scored)
        precision = sum(ok for _, ok in answered) / len(answered)
        typer.echo(f"{threshold:10.2f}{coverage:10.2%}{precision:11.2%}")
        if precision >= target_precision and best is None:
            best = threshold

    if best is None:
        typer.secho(
            f"\nno threshold reaches {target_precision:.0%} precision -- "
            "improve retrieval before gating",
            fg=typer.colors.YELLOW,
        )
    else:
        typer.secho(f"\nsuggested min_score = {best:.2f}", fg=typer.colors.GREEN)


@app.command()
def serve(
    index_dir: str = typer.Option(DEFAULT_INDEX, "--index-dir"),
    host: str = typer.Option("127.0.0.1", "--host"),
    port: int = typer.Option(8000, "--port"),
) -> None:
    """Run the HTTP API."""
    try:
        import uvicorn
    except ImportError:
        typer.secho("needs: pip install -e .[api]", fg=typer.colors.RED)
        raise typer.Exit(1) from None

    from qa_search.api import create_app

    uvicorn.run(create_app(index_dir), host=host, port=port)


def _resolve_mode(mode: str, pipeline: SearchPipeline) -> str:
    """`auto` degrades to bm25 when no dense index has been built."""
    if mode != "auto":
        return mode
    return "hybrid+rerank" if pipeline.has_dense() else "bm25"


def _available_modes(pipeline: SearchPipeline) -> list[str]:
    return list(MODES) if pipeline.has_dense() else ["bm25"]


def _fmt(val, spec: str = "") -> str:
    return "-" if val is None else format(val, spec)


def _truncate(text: str, n: int) -> str:
    return text if len(text) <= n else text[: n - 1].rstrip() + "…"


if __name__ == "__main__":
    app()
