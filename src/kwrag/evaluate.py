"""Evaluation: retrieval metrics (free, local) and answer quality (LLM-graded, opt-in).

Eval questions live in eval/questions.jsonl, one JSON object per line:

    {"id": "q001",
     "question": "How often does MPAC reassess properties?",
     "relevant_sources": ["mpac-understanding-assessment"],
     "evidence": ["four-year"],
     "reference_answer": "Every four years ...",
     "answerable": true}

Retrieval is scored at two levels, both independent of chunk ids so the labels survive
changes to chunking:

- document: did we retrieve any passage from a relevant source?
- passage: did we retrieve a passage from a relevant source that contains one of the
  evidence strings, i.e. the passage that actually answers the question?
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from statistics import mean

from kwrag.answer import Answer
from kwrag.llm import LLM
from kwrag.models import RetrievedChunk


@dataclass
class EvalItem:
    id: str
    question: str
    relevant_sources: list[str]
    reference_answer: str = ""
    answerable: bool = True
    evidence: list[str] = field(default_factory=list)


def load_eval_set(path: Path) -> list[EvalItem]:
    with open(path, encoding="utf-8") as f:
        return [EvalItem(**json.loads(line)) for line in f if line.strip()]


# ---------- retrieval ----------


def _norm(text: str) -> str:
    return " ".join(text.lower().replace("’", "'").split())


def contains_evidence(chunk_text: str, evidence: list[str]) -> bool:
    text = _norm(chunk_text)
    return any(_norm(e) in text for e in evidence)


def first_rank(retrieved: list[RetrievedChunk], is_relevant) -> int | None:
    for rank, r in enumerate(retrieved, start=1):
        if is_relevant(r):
            return rank
    return None


def retrieval_scores(
    retrieved: list[RetrievedChunk], relevant: list[str], evidence: list[str] | None = None
) -> dict[str, float]:
    relevant_set = set(relevant)
    doc_rank = first_rank(retrieved, lambda r: r.chunk.source_id in relevant_set)
    found = {r.chunk.source_id for r in retrieved} & relevant_set
    scores = {
        "doc_hit": 1.0 if doc_rank else 0.0,
        "doc_recall": len(found) / len(relevant_set) if relevant_set else 0.0,
    }
    if evidence:

        def answers_it(r: RetrievedChunk) -> bool:
            return r.chunk.source_id in relevant_set and contains_evidence(r.chunk.text, evidence)

        rank = first_rank(retrieved, answers_it)
        scores["hit"] = 1.0 if rank else 0.0
        scores["mrr"] = 1.0 / rank if rank else 0.0
    return scores


def summarize(rows: list[dict[str, float]]) -> dict[str, float]:
    keys = dict.fromkeys(k for row in rows for k in row)
    return {k: round(mean(row[k] for row in rows if k in row), 3) for k in keys}


# ---------- answers ----------

JUDGE_SYSTEM = """\
You grade answers from a question-answering system about Kitchener-Waterloo housing. \
You are given the question, a reference answer written by a person, the source passages the \
system was shown, and the system's answer. Grade strictly and only on what is written.

correctness (1-5): does the answer correctly answer the question that was asked? Use the \
reference answer to check facts. The reference often adds context beyond what the question \
asks; do not lower the score for leaving that context out. 5 = answers what was asked with no \
errors; 4 = answers it with a minor slip or vagueness; 3 = partly answers it, or misses a fact \
the question asks for; 2 = mostly wrong; 1 = wrong, or no answer.
faithfulness (1-5): is every factual claim in the answer supported by the source passages? \
5 = fully supported; 3 = some unsupported claims; 1 = mostly unsupported. When an answer \
says the sources lack the information, suggesting what kind of document might contain it is \
expected behaviour, not an unsupported claim.

If the reference answer says the question cannot be answered from the documents, a correct \
answer says it cannot find the information (correctness 5) and an answer that guesses scores 1."""

JUDGE_SCHEMA = {
    "type": "object",
    "properties": {
        "reasoning": {"type": "string"},
        "correctness": {"type": "integer"},
        "faithfulness": {"type": "integer"},
    },
    "required": ["reasoning", "correctness", "faithfulness"],
    "additionalProperties": False,
}


def judge_answer(item: EvalItem, answer: Answer, judge: LLM) -> dict:
    from kwrag.answer import format_passages

    reference = (
        item.reference_answer
        if item.answerable
        else "The documents do not answer this question; the system should say so."
    )
    user = (
        f"<question>{item.question}</question>\n"
        f"<reference_answer>{reference}</reference_answer>\n"
        f"<sources>\n{format_passages(answer.passages)}\n</sources>\n"
        f"<system_answer>{answer.text}</system_answer>"
    )
    result = judge.complete_json(JUDGE_SYSTEM, user, JUDGE_SCHEMA)
    for key in ("correctness", "faithfulness"):
        result[key] = max(1, min(5, int(result[key])))
    return result


def citation_scores(item: EvalItem, answer: Answer) -> dict[str, float]:
    cited_sources = {p.chunk.source_id for _, p in answer.cited_passages}
    return {
        "has_citation": 1.0 if answer.cited else 0.0,
        "cites_relevant": 1.0 if cited_sources & set(item.relevant_sources) else 0.0,
        "invalid_citation": 1.0 if answer.invalid_citations else 0.0,
    }
