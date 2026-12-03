from kwrag.ingest.chunk import chunk_sections, split_text
from kwrag.ingest.parse import clean_text, linearize_tables, split_markdown
from kwrag.models import Section, Source

SOURCE = Source(
    id="doc", title="Doc", publisher="Pub", url="https://example.com", type="pdf", topic="t"
)


def sentences(n: int, words: int = 10) -> str:
    return " ".join(f"Sentence {i} " + "word " * (words - 3) + "end." for i in range(n))


def test_short_text_is_one_chunk():
    assert split_text("Just one short sentence.", max_words=50, overlap_words=10) == [
        "Just one short sentence."
    ]


def test_chunks_respect_max_words():
    for chunk in split_text(sentences(40), max_words=50, overlap_words=10):
        assert len(chunk.split()) <= 50


def test_consecutive_chunks_overlap():
    chunks = split_text(sentences(40), max_words=50, overlap_words=10)
    assert len(chunks) > 2
    for prev, nxt in zip(chunks, chunks[1:], strict=False):
        first_sentence = nxt.split(" end.")[0] + " end."
        assert first_sentence in prev


def test_no_overlap_when_disabled():
    chunks = split_text(sentences(20), max_words=50, overlap_words=0)
    assert " ".join(chunks).count("Sentence 5 ") == 1


def test_overlong_sentence_is_split():
    chunks = split_text("word " * 120, max_words=50, overlap_words=0)
    assert [len(c.split()) for c in chunks] == [50, 50, 20]


def test_chunks_keep_page_and_unique_ids():
    sections = [Section(sentences(30), page=1), Section(sentences(30), page=2)]
    chunks = chunk_sections(sections, SOURCE, max_words=60, overlap_words=10)
    assert {c.page for c in chunks} == {1, 2}
    assert len({c.id for c in chunks}) == len(chunks)
    assert all(c.id.startswith("doc#") for c in chunks)


def test_split_markdown_tracks_headings():
    md = "Intro text.\n\n## Rates\nRates text.\n\n### Detail\nDetail text."
    sections = split_markdown(md)
    assert [(s.heading, s.text) for s in sections] == [
        (None, "Intro text."),
        ("Rates", "Rates text."),
        ("Detail", "Detail text."),
    ]


def test_clean_text_rejoins_hyphenated_words():
    assert clean_text("assess-\nment  value\n\n\n\nnext") == "assessment value\n\nnext"


TABLE = """Intro paragraph.

| Housing Indicators, September 2026 – October 2026 |  |  |  |  |
|---|---|---|---|---|
| Centre | Under Construction (Units) |  | Completions (Units) |  |
|---|---|---|---|---|
|  | Sep. 2026 | Oct. 2026 | Sep. 2026 | % |
| Kitchener – Cambridge – Waterloo | 6,820 | 6,552 | 176 | 161.9 |
| Guelph | 325 | 296 | 27 |  |

After the table."""


def test_linearize_tables_names_every_value():
    text = linearize_tables(TABLE)
    assert text.startswith("Intro paragraph.")
    assert text.endswith("After the table.")
    assert (
        "Housing Indicators, September 2026 – October 2026: Kitchener – Cambridge – Waterloo — "
        "Under Construction (Units), Sep. 2026: 6,820; "
        "Under Construction (Units), Oct. 2026: 6,552; "
        "Completions (Units), Sep. 2026: 176; "
        "Completions (Units), % change: 161.9."
    ) in text
    # Empty cells are dropped rather than printed as blank values.
    assert "Guelph — Under Construction (Units), Sep. 2026: 325; " in text
    # A row is one sentence, so the chunker never separates a label from its values.
    assert len(split_text(text.split("\n\n")[2], 200, 0)) == 1
    assert "% change: ." not in text


def test_titled_table_becomes_its_own_section():
    sections = split_markdown(linearize_tables(TABLE))
    assert sections[1].heading == "Housing Indicators, September 2026 – October 2026"
    assert "Kitchener – Cambridge – Waterloo — " in sections[1].text


def test_hash_legend_with_non_breaking_space_is_not_a_heading():
    legend = "##" + "\N{NO-BREAK SPACE}" + "not calculable"
    sections = split_markdown(f"## Key facts\nStarts fell.\n{legend}\nMore text.")
    assert [s.heading for s in sections] == ["Key facts"]
    assert "not calculable" in sections[0].text


def test_month_abbreviations_do_not_split_sentences():
    assert split_text("Starts rose in Sep. 2026 and fell later.", 50, 0) == [
        "Starts rose in Sep. 2026 and fell later."
    ]
