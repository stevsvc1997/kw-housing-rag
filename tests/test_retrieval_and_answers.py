from kwrag.answer import NO_ANSWER, answer_question, extract_citations
from kwrag.evaluate import retrieval_scores, summarize
from kwrag.index import tokenize
from kwrag.llm import Completion
from kwrag.models import Chunk, RetrievedChunk
from kwrag.retrieve import reciprocal_rank_fusion


def make(source_id: str, n: int = 0, text: str = "x") -> RetrievedChunk:
    chunk = Chunk(
        id=f"{source_id}#{n:04d}", source_id=source_id, title="T", publisher="P", url="u", text=text
    )
    return RetrievedChunk(chunk=chunk, score=0.0)


def test_rrf_rewards_agreement():
    fused = reciprocal_rank_fusion({"dense": ["a", "b", "c"], "sparse": ["b", "d", "a"]})
    ids = [i for i, _, _ in fused]
    assert ids[0] == "b"  # ranked 2nd and 1st beats 1st and 3rd
    assert set(ids) == {"a", "b", "c", "d"}
    assert dict((i, r) for i, _, r in fused)["d"] == {"sparse": 2}


def test_tokenize_drops_stopwords_and_keeps_numbers():
    assert tokenize("What is the 2.25% rate in Waterloo?") == ["2.25", "rate", "waterloo"]


def test_extract_citations():
    valid, invalid = extract_citations("A [2]. B [1][2]. C [7].", n_passages=3)
    assert valid == [2, 1]
    assert invalid == [7]


def test_document_level_scores():
    retrieved = [make("x"), make("a"), make("b")]
    assert retrieval_scores(retrieved, ["a", "z"]) == {"doc_hit": 1.0, "doc_recall": 0.5}
    assert retrieval_scores(retrieved, ["z"]) == {"doc_hit": 0.0, "doc_recall": 0.0}


def test_passage_level_needs_evidence_in_relevant_source():
    retrieved = [
        make("a", 0, "unrelated text"),
        make("x", 1, "the rate rose to 2.5%"),  # right words, wrong document
        make("a", 2, "The rate  rose to 2.5% in October"),
    ]
    scores = retrieval_scores(retrieved, ["a"], evidence=["rate rose to 2.5%"])
    assert scores["doc_hit"] == 1.0
    assert scores["hit"] == 1.0
    assert scores["mrr"] == 1 / 3


def test_summarize_averages_and_skips_missing_keys():
    assert summarize([{"hit": 1.0, "mrr": 1.0}, {"hit": 0.0}]) == {"hit": 0.5, "mrr": 1.0}


class FakeLLM:
    name = "fake"

    def __init__(self, text: str):
        self.text = text
        self.calls = 0

    def complete(self, system, user, max_tokens=4000):
        self.calls += 1
        return Completion(text=self.text, model="fake")

    def complete_json(self, system, user, schema):
        raise NotImplementedError


def test_answer_maps_citations_to_passages():
    passages = [make("a"), make("b")]
    answer = answer_question("q", passages, FakeLLM("Fact [2]. Other [1]."))
    assert [p.chunk.source_id for _, p in answer.cited_passages] == ["b", "a"]


def test_no_passages_skips_llm():
    llm = FakeLLM("should not be used")
    assert answer_question("q", [], llm).text == NO_ANSWER
    assert llm.calls == 0
