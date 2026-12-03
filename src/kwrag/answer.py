"""Generate an answer from retrieved passages, with numbered citations."""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from kwrag.llm import LLM
from kwrag.models import RetrievedChunk

SYSTEM_PROMPT = """\
You answer questions about the housing market in Kitchener, Waterloo and Cambridge, Ontario, \
including how homes are priced, assessed and taxed, and the policies and interest rates that \
affect them.

Answer only from the numbered sources provided with each question. After every sentence that \
uses a source, cite it in square brackets, for example [1] or [2][4]. Do not cite a source that \
does not support the sentence.

If the sources do not contain the answer, say so plainly and say what kind of document would \
answer it. Do not fill gaps from general knowledge.

Give figures with their date and geography exactly as the source states them, because housing \
numbers change monthly and differ between Kitchener, Waterloo, Cambridge and the wider region. \
Keep answers short: a direct answer first, then a few supporting sentences. This is general \
information, not financial or real estate advice."""

NO_ANSWER = "I couldn't find anything in the indexed documents about that."

_CITATION = re.compile(r"\[(\d+)\]")


@dataclass
class Answer:
    question: str
    text: str
    passages: list[RetrievedChunk]
    cited: list[int] = field(default_factory=list)  # 1-based passage numbers, in order of use
    invalid_citations: list[int] = field(default_factory=list)
    model: str = ""
    input_tokens: int = 0
    output_tokens: int = 0

    @property
    def cited_passages(self) -> list[tuple[int, RetrievedChunk]]:
        return [(n, self.passages[n - 1]) for n in self.cited]


def format_passages(passages: list[RetrievedChunk]) -> str:
    blocks = []
    for n, p in enumerate(passages, start=1):
        c = p.chunk
        blocks.append(f'<source id="{n}" from="{c.location()}">\n{c.text}\n</source>')
    return "\n\n".join(blocks)


def build_prompt(question: str, passages: list[RetrievedChunk]) -> str:
    return f"<sources>\n{format_passages(passages)}\n</sources>\n\nQuestion: {question}"


def extract_citations(text: str, n_passages: int) -> tuple[list[int], list[int]]:
    """Return (valid citation numbers in first-use order, out-of-range numbers)."""
    valid: list[int] = []
    invalid: list[int] = []
    for match in _CITATION.finditer(text):
        n = int(match.group(1))
        target = valid if 1 <= n <= n_passages else invalid
        if n not in target:
            target.append(n)
    return valid, invalid


def answer_question(question: str, passages: list[RetrievedChunk], llm: LLM) -> Answer:
    if not passages:
        return Answer(question=question, text=NO_ANSWER, passages=[])
    completion = llm.complete(SYSTEM_PROMPT, build_prompt(question, passages))
    cited, invalid = extract_citations(completion.text, len(passages))
    return Answer(
        question=question,
        text=completion.text,
        passages=passages,
        cited=cited,
        invalid_citations=invalid,
        model=completion.model,
        input_tokens=completion.input_tokens,
        output_tokens=completion.output_tokens,
    )
