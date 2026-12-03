"""Turn downloaded PDFs and HTML pages into text sections."""

from __future__ import annotations

import re
from pathlib import Path

from kwrag.models import Section, Source


def parse_file(path: Path, source: Source) -> list[Section]:
    if source.type == "pdf":
        return parse_pdf(path)
    if source.type == "html":
        return parse_html(path)
    raise ValueError(f"Unsupported source type {source.type!r} for {source.id}")


def parse_pdf(path: Path) -> list[Section]:
    """One section per page, so citations can point at a page number."""
    from pypdf import PdfReader

    reader = PdfReader(str(path))
    sections = []
    for number, page in enumerate(reader.pages, start=1):
        text = clean_text(page.extract_text() or "")
        if text:
            sections.append(Section(text=text, page=number))
    return sections


def parse_html(path: Path) -> list[Section]:
    """Extract the main article text as markdown and split it on headings."""
    import trafilatura

    html = path.read_text("utf-8", errors="replace")
    markdown = trafilatura.extract(
        html,
        output_format="markdown",
        include_tables=True,
        include_links=False,
        favor_recall=True,
    )
    if not markdown:
        return []
    return split_markdown(linearize_tables(markdown))


def _cells(line: str) -> list[str]:
    return [c.strip().replace("\\*", "*") for c in line.strip().strip("|").split("|")]


def _is_separator(cells: list[str]) -> bool:
    return all(re.fullmatch(r":?-*:?", c) for c in cells)


def _is_data_row(cells: list[str]) -> bool:
    return bool(cells[0]) and any(re.search(r"\d", c) for c in cells[1:])


def linearize_tables(markdown: str) -> str:
    """Rewrite each markdown table row as a sentence that names its columns.

    Chunking can separate a table row from its header, leaving numbers nobody can
    interpret ("| Kitchener | 1,250 | 1,205 | -3.6 |"). Writing every row as
    "<table title>: Kitchener — <column>: 1,250; <column>: 1,205; ..." keeps each row
    meaningful on its own, for retrieval and for the model reading it.
    """
    out: list[str] = []
    block: list[str] = []
    for line in markdown.splitlines() + [""]:
        if line.strip().startswith("|"):
            block.append(line)
            continue
        if block:
            out.append(_table_to_text(block))
            block = []
        out.append(line)
    return "\n".join(out[:-1])


def _table_to_text(lines: list[str]) -> str:
    rows = [r for r in (_cells(line) for line in lines) if not _is_separator(r)]
    width = max(len(r) for r in rows)
    rows = [r + [""] * (width - len(r)) for r in rows]

    title = ""
    if rows and rows[0][0] and not any(rows[0][1:]) and not _is_data_row(rows[0]):
        title = " ".join(rows.pop(0)[0].split())

    headers: list[list[str]] = []
    while rows and not _is_data_row(rows[0]):
        headers.append(rows.pop(0))
    if not rows:  # no numeric rows; keep the table as plain lines
        return "\n".join(" ".join(c for c in row if c) for row in headers)

    columns: list[str] = []
    for col in range(1, width):
        parts = []
        for header in headers:
            # Group headers span blank cells to their right: carry the last label forward.
            label = next((header[c] for c in range(col, 0, -1) if header[c]), "")
            label = "% change" if label == "%" else label
            if label and label not in parts:
                parts.append(label)
        columns.append(", ".join(parts) or f"column {col}")

    # A titled table becomes its own section, so its chunks cite the table by name.
    sentences = [f"### {title}"] if title else []
    for row in rows:
        values = "; ".join(f"{name}: {v}" for name, v in zip(columns, row[1:], strict=True) if v)
        prefix = f"{title}: " if title else ""
        # " — " (not ". ") after the label, so sentence splitting never cuts a row in two.
        sentences.append(f"{prefix}{row[0]} — {values}.")
    return "\n\n".join(sentences)


# A markdown heading needs a plain space or tab after the #s. Matching any whitespace
# also caught CMHC's table legend "##<non-breaking space>not calculable", where ## is a
# cell value, not markup.
_HEADING = re.compile(r"^(#{1,6})[ \t]+(.*)$")


def split_markdown(markdown: str) -> list[Section]:
    """Split markdown into sections, one per heading, keeping the heading as metadata."""
    sections: list[Section] = []
    heading: str | None = None
    buffer: list[str] = []

    def flush() -> None:
        text = clean_text("\n".join(buffer))
        if text:
            sections.append(Section(text=text, heading=heading))

    for line in markdown.splitlines():
        match = _HEADING.match(line.strip(" \t"))
        if match:
            flush()
            buffer = []
            heading = match.group(2).strip()
        else:
            buffer.append(line)
    flush()
    return sections


def clean_text(text: str) -> str:
    text = text.replace(" ", " ").replace("­", "")
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)  # re-join words hyphenated across lines
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r" *\n *", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()
