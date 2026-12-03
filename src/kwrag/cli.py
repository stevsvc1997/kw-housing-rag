"""Command-line interface: kwrag fetch | ingest | ask | eval."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import typer

from kwrag.config import PROJECT_ROOT, get_settings
from kwrag.models import load_sources

app = typer.Typer(
    add_completion=False, help="Q&A over public Kitchener-Waterloo housing documents."
)

RETRIEVAL_CONFIGS = {
    "dense": {"mode": "dense", "rerank": False},
    "sparse (BM25)": {"mode": "sparse", "rerank": False},
    "hybrid (RRF)": {"mode": "hybrid", "rerank": False},
    "hybrid + rerank": {"mode": "hybrid", "rerank": True},
}


@app.command()
def fetch(force: bool = typer.Option(False, help="Re-download files that already exist.")):
    """Download every document listed in data/sources.yaml."""
    from kwrag.ingest.fetch import fetch_source

    settings = get_settings()
    failures = 0
    for source in load_sources(settings.sources_file):
        try:
            path = fetch_source(source, settings.raw_dir, force=force)
            typer.echo(f"ok      {source.id} -> {path.name}")
        except Exception as e:  # keep going; one dead link should not stop the rest
            failures += 1
            typer.secho(f"FAILED  {source.id}: {e}", fg=typer.colors.RED)
    if failures:
        raise typer.Exit(1)


@app.command()
def ingest():
    """Parse, chunk and index the downloaded documents."""
    from kwrag.index import build_vector_index, save_chunks
    from kwrag.ingest.chunk import chunk_sections
    from kwrag.ingest.fetch import raw_path
    from kwrag.ingest.parse import parse_file

    settings = get_settings()
    all_chunks = []
    for source in load_sources(settings.sources_file):
        path = raw_path(settings.raw_dir, source)
        if not path.exists():
            typer.secho(f"skip    {source.id}: not downloaded (run kwrag fetch)", fg="yellow")
            continue
        sections = parse_file(path, source)
        chunks = chunk_sections(
            sections, source, settings.chunk_words, settings.chunk_overlap_words
        )
        if not chunks:
            typer.secho(f"empty   {source.id}: no text extracted", fg="yellow")
            continue
        typer.echo(f"{len(chunks):>4} chunks  {source.id}")
        all_chunks.extend(chunks)

    if not all_chunks:
        typer.secho("Nothing to index.", fg="red")
        raise typer.Exit(1)
    save_chunks(all_chunks, settings.chunks_file)
    typer.echo(f"Embedding {len(all_chunks)} chunks with {settings.embed_model} ...")
    build_vector_index(all_chunks, settings)
    typer.echo("Index built.")


@app.command()
def ask(
    question: str,
    show_sources: bool = typer.Option(True, help="Print the cited passages."),
):
    """Answer a question with citations."""
    from kwrag.answer import answer_question
    from kwrag.llm import LLMError, get_llm
    from kwrag.retrieve import Retriever

    settings = get_settings()
    passages = Retriever(settings).retrieve(question)
    try:
        answer = answer_question(question, passages, get_llm(settings))
    except LLMError as e:
        typer.secho(str(e), fg="red")
        raise typer.Exit(1) from e

    typer.echo(answer.text)
    if show_sources and answer.cited:
        typer.echo("\nSources:")
        for n, p in answer.cited_passages:
            typer.echo(f"  [{n}] {p.chunk.location()}\n      {p.chunk.url}")


@app.command(name="eval")
def run_eval(
    questions: Path = typer.Option(PROJECT_ROOT / "eval" / "questions.jsonl"),
    k: int = typer.Option(5, help="Passages per question for retrieval metrics."),
    judge: bool = typer.Option(
        False, help="Also generate answers and grade them with an LLM (uses API credits)."
    ),
):
    """Score retrieval for every retrieval setup, and optionally grade generated answers."""
    from kwrag.evaluate import load_eval_set, retrieval_scores, summarize
    from kwrag.retrieve import Retriever

    settings = get_settings()
    items = load_eval_set(questions)
    answerable = [i for i in items if i.answerable]
    retriever = Retriever(settings)
    report: dict = {
        "run_at": datetime.now().isoformat(timespec="seconds"),
        "questions": len(items),
        "k": k,
        "retrieval": {},
    }

    typer.echo(f"Retrieval over {len(answerable)} answerable questions (k={k})\n")
    typer.echo(f"{'':<18}{'--- passage ---':>18}{'--- document ---':>20}")
    typer.echo(f"{'setup':<18}{'hit@k':>9}{'MRR':>9}{'hit@k':>10}{'recall':>10}")
    per_question: dict[str, dict] = {}
    for name, config in RETRIEVAL_CONFIGS.items():
        rows = []
        for item in answerable:
            retrieved = retriever.retrieve(item.question, k=k, **config)
            scores = retrieval_scores(retrieved, item.relevant_sources, item.evidence)
            rows.append(scores)
            per_question.setdefault(item.id, {})[name] = scores
        s = summarize(rows)
        report["retrieval"][name] = s
        typer.echo(
            f"{name:<18}{s.get('hit', 0):>9.3f}{s.get('mrr', 0):>9.3f}"
            f"{s['doc_hit']:>10.3f}{s['doc_recall']:>10.3f}"
        )
    report["retrieval_per_question"] = per_question

    if judge:
        report["answers"] = _judge_answers(items, retriever, settings)

    out_dir = PROJECT_ROOT / "eval" / "runs"
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"{datetime.now():%Y%m%d-%H%M%S}.json"
    out.write_text(json.dumps(report, indent=2), "utf-8")
    typer.echo(f"\nSaved {out.relative_to(PROJECT_ROOT)}")


def _judge_answers(items, retriever, settings) -> dict:
    from kwrag.answer import answer_question
    from kwrag.evaluate import citation_scores, judge_answer, summarize
    from kwrag.llm import get_llm

    llm = get_llm(settings)
    judge_llm = get_llm(settings, model=settings.judge_model or None)
    rows, details = [], []
    tokens_in = tokens_out = 0
    typer.echo(f"\nGrading answers from {llm.name} with {judge_llm.name} ...")
    for item in items:
        answer = answer_question(item.question, retriever.retrieve(item.question), llm)
        grade = judge_answer(item, answer, judge_llm)
        row = {"correctness": grade["correctness"], "faithfulness": grade["faithfulness"]}
        if item.answerable:
            row.update(citation_scores(item, answer))
        else:
            # Unanswerable questions have no relevant source to cite; score the refusal.
            row["declined_correctly"] = 1.0 if grade["correctness"] >= 4 else 0.0
        rows.append(row)
        details.append(
            {"id": item.id, "answer": answer.text, **row, "reasoning": grade["reasoning"]}
        )
        tokens_in += answer.input_tokens
        tokens_out += answer.output_tokens
        typer.echo(
            f"  {item.id}: correctness {row['correctness']}  "
            f"faithfulness {row['faithfulness']}"
        )

    summary = summarize(rows)
    typer.echo("\n" + "  ".join(f"{k} {v}" for k, v in summary.items()))
    return {
        "model": llm.name,
        "judge": judge_llm.name,
        "summary": summary,
        "answer_tokens": {"input": tokens_in, "output": tokens_out},
        "details": details,
    }


if __name__ == "__main__":
    app()
