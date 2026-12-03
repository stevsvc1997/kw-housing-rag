# KW Housing Q&A

Ask questions about the Kitchener-Waterloo housing market and get answers grounded in public
documents, with a citation on every claim.

> *"How does MPAC decide what my house is assessed at?"*
> *"How many new homes has Waterloo committed to by 2031?"*
> *"What does CMHC expect for home prices this year?"*

The project is a complete retrieval-augmented generation (RAG) pipeline: document ingestion,
hybrid search with reranking, cited answers from an LLM, and an evaluation harness that
measures each retrieval stage, so every design choice is backed by a number.

## Architecture

```mermaid
flowchart LR
    subgraph Ingestion["Ingestion (kwrag fetch / ingest)"]
        S[sources.yaml] --> F[Download<br/>PDF + HTML]
        F --> P[Parse<br/>pages / headings]
        P --> C[Chunk<br/>~220 words, sentence overlap]
    end

    C --> V[(Chroma<br/>bge-small embeddings)]
    C --> B[(BM25<br/>keyword index)]

    subgraph Query["Query (kwrag ask / web app)"]
        Q[Question] --> D[Dense search]
        Q --> K[Keyword search]
        D --> R[Reciprocal Rank<br/>Fusion]
        K --> R
        R --> X[Cross-encoder<br/>rerank]
        X --> G[LLM answer<br/>with citations]
    end

    V -.-> D
    B -.-> K
    G --> A[Answer + linked sources]
```

| Stage | Choice | Why |
|---|---|---|
| Parsing | `pypdf` per page, `trafilatura` for HTML split on headings | Each chunk keeps a page number or section heading to cite |
| Tables | Each row rewritten as a sentence naming its columns | A row split from its header is still readable (see below) |
| Chunking | ~220 words, packed by sentence, 40-word overlap, never crossing a page or heading | Even chunk sizes without cutting sentences |
| Dense retrieval | `BAAI/bge-small-en-v1.5` in Chroma (cosine) | Small, fast, strong on retrieval benchmarks; runs on CPU |
| Sparse retrieval | BM25 | Catches exact terms dense models miss: by-law numbers, rates, program names |
| Fusion | Reciprocal Rank Fusion (k=60) | Combines rankings without calibrating scores across methods |
| Reranking | `cross-encoder/ms-marco-MiniLM-L-6-v2` | Reads question and passage together; reorders the fused candidates |
| Generation | Claude (default) or any local model through LM Studio | One interface, switch with `LLM_PROVIDER` |
| Citations | Numbered sources in the prompt, parsed and validated | Works with any model; citations to non-existent sources are flagged |

## Data

All documents are public and listed in [`data/sources.yaml`](data/sources.yaml). They are
downloaded at build time rather than committed, since each publisher keeps the rights to its
content.

| Publisher | Documents |
|---|---|
| MPAC | Property assessment guides; residential valuation methodology (2016 assessment cycle edition) |
| CMHC | 2026 Housing Market Outlook update; October 2026 housing starts by metro area |
| City of Waterloo | Affordable Housing Strategy, housing pledge, Housing Accelerator Fund actions |
| City of Kitchener | Zoning by-law overview |
| Bank of Canada | October 2026 policy rate decision |

Listing-level sales data (MLS) isn't public, so the assistant explains prices from published
reports rather than individual sales.

## Getting started

Requires Python 3.11+. Commands are for Windows PowerShell; macOS/Linux equivalents are noted.
Retrieval (embeddings and reranking) always runs locally. The only step that can cost money is
generating answers with the Claude API, and running a local model through LM Studio makes it
free.

### 1. One-time setup

```powershell
git clone https://github.com/stevsvc1997/kw-housing-rag.git
cd kw-housing-rag

python -m venv .venv
.venv\Scripts\Activate.ps1              # macOS/Linux: source .venv/bin/activate
pip install -e ".[dev,local]"

Copy-Item .env.example .env             # macOS/Linux: cp .env.example .env

kwrag fetch                             # download the documents
kwrag ingest                            # parse, chunk, embed and index (first run downloads the models)
```

If PowerShell says *"running scripts is disabled on this system"* when activating, allow local
scripts for your user once, then activate again:

```powershell
Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
```

### 2. Choose the model that writes answers

**Option A: local model with LM Studio (free, offline)**

1. Install [LM Studio](https://lmstudio.ai) and download a chat model (tested with
   `google/gemma-4-e4b`).
2. Load the model and start the local server, either in the app (Developer tab → start
   server, port 1234) or from a terminal:

   ```powershell
   lms load google/gemma-4-e4b
   lms server start
   lms server status                    # should say the server is running on port 1234
   ```

3. In `.env`:

   ```
   LLM_PROVIDER=lmstudio
   LMSTUDIO_MODEL=google/gemma-4-e4b     # or leave empty to use whichever model is loaded
   ```

Keep LM Studio's "Serve on Local Network" setting off so the server only accepts requests from
your own machine.

**Option B: Claude API**

Set `LLM_PROVIDER=anthropic` in `.env` and give the app credentials in one of two ways:

- Sign in with the [`ant` CLI](https://github.com/anthropics/anthropic-cli/releases) by running
  `ant auth login`. No key is stored in the project.
- Or set an API key as a user environment variable. Avoid putting it in `.env` or typing it
  into a command you'll share:

  ```powershell
  [Environment]::SetEnvironmentVariable("ANTHROPIC_API_KEY", "<your key>", "User")
  ```

  Open a new terminal afterwards. `$env:ANTHROPIC_API_KEY.Length` should print a number.

The API is prepaid. Set a monthly spend limit and leave auto-reload off in the Claude Console
so there are no surprise charges.

### 3. Ask questions

Each time you come back to the project:

```powershell
cd kw-housing-rag
.venv\Scripts\Activate.ps1               # prompt now starts with (.venv)
```

Make sure LM Studio's server is running if you're using it (`lms server status`), then either
ask in the terminal:

```powershell
kwrag ask "How does MPAC decide what my house is assessed at?"
```

or start the web app:

```powershell
streamlit run app\streamlit_app.py
```

The app opens at http://localhost:8501. Press `Ctrl+C` in the terminal to stop it, and run
`deactivate` to leave the virtual environment.

[`.streamlit/config.toml`](.streamlit/config.toml) keeps the app on `localhost`, so other
devices on your network can't open it, and turns off Streamlit's usage statistics. Remove the
`address` line if you do want to share it on your network.

### Troubleshooting

| Message | Fix |
|---|---|
| `Index not found` / `chunks.jsonl not found` | Run `kwrag fetch` then `kwrag ingest` |
| `Could not reach LM Studio` | Start the server: `lms server start`, or the Developer tab in LM Studio |
| `No chat model is loaded in LM Studio` | `lms load google/gemma-4-e4b` |
| `No Claude credentials found` | Run `ant auth login` or set `ANTHROPIC_API_KEY`, or switch to LM Studio |
| `kwrag` is not recognized | Activate the virtual environment first |

## Evaluation

[`eval/questions.jsonl`](eval/questions.jsonl) holds hand-written questions, each labelled
with the source documents that answer it. Some are deliberately unanswerable from the
documents, to check that the assistant says so instead of guessing.

```bash
kwrag eval            # retrieval metrics for every retrieval setup (free, runs locally)
kwrag eval --judge    # also generate answers and grade them with an LLM
```

Each answerable question is labelled with its source documents and an **evidence** string
that the answering passage must contain (for example `"$385,500"`). Retrieval is scored two
ways, neither tied to chunk ids, so the labels survive re-chunking:

- **Passage level**: hit@5 (the answering passage is in the top five) and MRR (how high it ranks)
- **Document level**: hit@5 and recall over the relevant documents

### Results (20 answerable questions, k=5)

| Setup | Passage hit@5 | Passage MRR | Document hit@5 | Document recall |
|---|---|---|---|---|
| Dense only | 0.90 | 0.78 | 1.00 | 0.93 |
| BM25 only | 0.95 | 0.81 | 1.00 | 0.93 |
| Hybrid (RRF) | 0.95 | 0.81 | 1.00 | 0.95 |
| **Hybrid + rerank** | **0.95** | **0.92** | 1.00 | 0.93 |

What the numbers show:

- **Document-level metrics are too easy.** Every setup scores 1.00 because with ten documents,
  some passage from the right one almost always shows up. Passage-level labels are what
  separate the setups, which is why the eval uses them.
- **Dense and BM25 fail on different questions.** *"Do I feel the whole increase at once?"*
  has no words in common with the answer ("increases are phased in over a four-year period"),
  so BM25 misses and dense finds it. *"What share of new housing should be affordable?"* is the
  reverse: BM25 matches "minimum of 30%" while dense misses. Fusing both covers each case.
- **Reranking mainly improves ordering**, raising MRR from 0.81 to 0.92, so the answering
  passage is usually first. It also causes the one remaining miss: on the rental-target
  question it pushes the passage stating "39 per cent" out of the top five.

### Lessons from building it

- **Tables lose their meaning when chunked.** CMHC's housing-starts tables came through as rows
  like `| Kitchener – Cambridge – Waterloo | 1,250 | 1,205 | -3.6 | ...`, with no indication of
  which number is which. The parser now rewrites every row as a sentence that names its columns:
  *"Kitchener – Cambridge – Waterloo — Under Construction (Units), Oct. 2026: 6,552; ..."*.
- **Not every `##` is a heading.** In CMHC's tables `##` is a value meaning "not calculable",
  and its legend line (`##` plus a non-breaking space) was parsed as a markdown heading, so
  70 table chunks were cited as "not calculable / extreme value". Headings now require a
  plain space, and each table becomes its own section named after the table title.
- **Landing pages aren't documents.** The first version indexed MPAC's methodology *web page*,
  which only links to the guide; indexing the 28-page PDF it links to took that source from 4
  chunks to 41.

With `--judge`, each answer is graded 1-5 for **correctness** against a reference answer and
**faithfulness** to the retrieved passages, and citations are checked automatically.

### Answer quality: local baseline

First run, fully offline: `google/gemma-4-e4b` (a 4B-parameter model in LM Studio) both
answers and grades, over all 24 questions.

| Metric | Score |
|---|---|
| Correctness (1-5) | 4.88 |
| Faithfulness to sources (1-5) | 5.00 |
| Answers with at least one citation | 100% |
| Answers citing a relevant document | 100% |
| Citations to sources that don't exist | 0% |
| Unanswerable questions correctly declined | 4 / 4 |

Treat these as a ceiling rather than a measurement: a small model grading its own answers
is a lenient judge. Spot checks agree with most grades but not all. For example, one rental
target answer scored 5 while describing the target only indirectly. A stronger, independent
judge (`JUDGE_MODEL`) is the next step.

**The first rubric was wrong.** It scored 4.21, but reading the judge's reasoning showed the
answers were right. They were penalized for omitting extra context the reference answers
included, which the questions never asked for (asked for the next rate announcement date,
the model gave it and lost points for not also naming the next Monetary Policy Report date).
The rubric now grades whether the question asked was answered, using the reference only to
check facts. Lesson: read the judge's reasoning before trusting its scores.

## Project layout

```
src/kwrag/
  ingest/fetch.py   download sources, record hashes in a manifest
  ingest/parse.py   PDF pages and HTML sections to text
  ingest/chunk.py   sentence-packed overlapping chunks
  index.py          Chroma vector index and BM25 index
  retrieve.py       hybrid retrieval, RRF and reranking
  llm.py            Claude and LM Studio providers
  answer.py         prompt, citations
  evaluate.py       retrieval metrics and LLM grading
  cli.py            kwrag fetch | ingest | ask | eval
app/streamlit_app.py
.streamlit/config.toml  local-only server, no usage statistics
eval/questions.jsonl
tests/
```

## Roadmap

- Add Cornerstone Association of REALTORS monthly Waterloo Region market reports
- Grow the eval set and add harder questions that need facts from two documents
- Merge very short sections (single-line headings) into their neighbours before chunking
- A structured-data path for numeric questions (median price by area and month) alongside text retrieval
- Query rewriting for follow-up questions in a chat session
- Scheduled re-fetch so monthly reports stay current

## Disclaimer

General information drawn from public documents, not financial, legal or real estate advice.
