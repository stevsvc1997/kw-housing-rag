"""Web demo: streamlit run app/streamlit_app.py"""

from __future__ import annotations

import re

import streamlit as st

from kwrag.answer import answer_question
from kwrag.config import get_settings
from kwrag.llm import LLMError, get_llm
from kwrag.retrieve import Retriever

st.set_page_config(page_title="KW Housing Q&A", page_icon="🏠", layout="centered")

EXAMPLES = [
    "How does MPAC decide what my house is assessed at?",
    "How many new homes has Waterloo committed to building by 2031?",
    "What is the Bank of Canada's policy interest rate used for?",
    "What does CMHC expect for home prices this year?",
]


@st.cache_resource(show_spinner="Loading indexes and models ...")
def load_retriever() -> Retriever:
    return Retriever(get_settings())


@st.cache_resource
def load_llm():
    return get_llm(get_settings())


def link_citations(text: str) -> str:
    """Turn [3] into a superscript-style marker that matches the source list below."""
    return re.sub(r"\[(\d+)\]", r" **[\1]**", text)


st.title("Kitchener-Waterloo Housing Q&A")
st.caption(
    "Answers come only from public documents (MPAC, CMHC, the cities of Kitchener and "
    "Waterloo, the Bank of Canada), with citations. General information, not advice."
)

with st.sidebar:
    st.header("Retrieval")
    mode = st.radio("Search", ["hybrid", "dense", "sparse"], help="sparse = BM25 keyword search")
    rerank = st.toggle("Cross-encoder rerank", value=True)
    k = st.slider("Passages sent to the model", 2, 10, get_settings().rerank_k)
    st.divider()
    st.markdown("**Try:**")
    for example in EXAMPLES:
        if st.button(example, use_container_width=True):
            st.session_state.question = example

question = st.text_input("Ask a question", key="question")

if question:
    try:
        retriever = load_retriever()
    except (FileNotFoundError, ValueError) as e:
        st.error(f"Index not found. Run `kwrag fetch` then `kwrag ingest`. ({e})")
        st.stop()

    passages = retriever.retrieve(question, k=k, mode=mode, rerank=rerank)
    try:
        with st.spinner("Writing answer ..."):
            answer = answer_question(question, passages, load_llm())
    except LLMError as e:
        st.error(str(e))
        st.stop()

    st.markdown(link_citations(answer.text))
    if answer.invalid_citations:
        st.warning(f"The model cited sources that don't exist: {answer.invalid_citations}")

    st.subheader("Sources")
    cited = set(answer.cited)
    for n, p in enumerate(answer.passages, start=1):
        marker = "cited" if n in cited else "not cited"
        with st.expander(f"[{n}] {p.chunk.location()} ({marker})", expanded=n in cited):
            st.markdown(p.chunk.text)
            st.caption(
                f"[Open original]({p.chunk.url}) · ranks: "
                + ", ".join(f"{stage} #{rank}" for stage, rank in p.ranks.items())
            )
    st.caption(
        f"{answer.model} · {answer.input_tokens} input / {answer.output_tokens} output tokens"
    )
