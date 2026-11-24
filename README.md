# Crosscheck

[![CI](https://github.com/NoikoX/crosscheck/actions/workflows/ci.yml/badge.svg)](https://github.com/NoikoX/crosscheck/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

Question answering over a document collection that **links facts across documents**, **cites every claim**, **says when sources disagree**, and **refuses when the documents do not contain the answer**.

Ask *"Which Emmett's Mark actor also played in the HBO series The Wire?"* and Crosscheck plans two steps (who is in Emmett's Mark; which of them was in The Wire), searches for each, checks whether the evidence covers both, searches again if not, and answers **John Doman**, with each claim linked to the paragraph that states it. Upload a document that contradicts the corpus and Crosscheck reports both values with their sources instead of silently picking one (the screenshot below).

<p align="center">
  <img src="docs/images/answer.png" width="760" alt="Crosscheck answering a question whose sources disagree: a live step timeline, a 'sources disagree' panel listing Delhi [S1] and Mumbai [S2], the evidence for each claim with source chips, and the cited source cards.">
</p>

## Highlights

- **Multi-hop agent, measured against a baseline.** A LangGraph state machine (plan → search → grade → search again → extract claims → answer) next to a single-pass RAG baseline, both scored on the same benchmark.
- **Title links for bridge questions.** When a top passage names another document's title, that document joins the candidates. No LLM call, a quarter of a second, and both gold paragraphs now land in the top 10 for **0.918** of test questions instead of 0.806.
- **Decisions in code, language in the LLM.** Citations are verified (invented source labels are dropped), refusals follow fixed rules, and contradictions are found by comparing extracted claims in Python rather than trusting the model's word.
- **Hand-written retrieval core.** Hybrid dense + BM25 search with my own fusion (RRF and weighted), coverage-aware selection for multi-hop evidence, and a cross-encoder reranker running in ONNX (no PyTorch).
- **Evaluation first.** Every setting was tuned on a dev split and reported once on 500 held-out test questions; a 42-question hand-verified golden set covers refusals, contradictions and prompt injection; prompt changes are caught by an offline replay test in CI.
- **You can watch it work.** Each step streams to the page as it happens, and every question is traced with OpenTelemetry: searches with their passages and scores, LLM calls with tokens, cost, retries and fallbacks, viewed in Arize Phoenix.
- **Cheap to run.** Free-tier Gemini generates; OpenAI embeds and is the fallback. The 500-question sample indexes in two minutes for under $0.10.

## Results

Details, method and failure analysis: [docs/EVALUATION_REPORT.md](docs/EVALUATION_REPORT.md).

| | |
|---|---|
| Retrieval, 500 test questions | `text-embedding-3-large`, weighted hybrid fusion, reranker, title links: **Recall@5 0.879**, both gold paragraphs in the top 10 **0.918**, **MRR 0.952** |
| Title links (no LLM) | both gold paragraphs in the top 10: 0.806 → **0.918**; bridge questions 0.770 → **0.907** |
| Answers, 42 hand-verified questions | baseline and agent with Gemini **39/42** each (before title links); all unanswerable questions refused, all prompt injections resisted; the agent flagged **6/6** contradictions (baseline 4/6) |
| Title links on answers | mixed: better bridge answers, but linked passages can crowd out conflicting documents (baseline 37/42, agent 38/42, baseline without reranker 39/42); a cap is the documented next step |
| Model comparison, same pipeline | Gemini 3.5 Flash-Lite 0.93 · gpt-5-mini 0.79–0.81 · gpt-5-nano 0.48–0.55 |

## How it works

```mermaid
flowchart LR
    page["Web page<br/>(plain HTML + JS)"] -- "question" --> api["FastAPI<br/>service layer"]
    api -- "steps, then the answer<br/>(server-sent events)" --> page
    api --> systems
    subgraph systems["Answering"]
        agent["Agent (LangGraph)<br/>plan → search → grade ↺<br/>→ extract claims → answer"]
        base["Baseline<br/>search → answer"]
    end
    systems --> verify["Checks in code<br/>citations · refusal · conflicts"]
    systems --> ret["Hybrid retriever<br/>dense + BM25 · fusion · rerank<br/>title links · coverage selection"]
    systems --> gw["LLM gateway<br/>cache · rate limits<br/>retries · fallback"]
    ret --> qdrant[("Qdrant<br/>chunks + registry")]
    gw --> llms["Gemini Flash-Lite<br/>fallback gpt-5-mini"]
    api -. "OpenTelemetry" .-> phoenix["Arize Phoenix"]
```

| Layer | Code | What it does |
|---|---|---|
| Ingestion | `ingestion/loaders.py`, `chunking.py`, `dedup.py` | PDF, DOCX, HTML, Markdown and text with metadata; three chunking strategies; exact and near-duplicate detection that keeps near-copies whose facts differ, so contradictions are not deduplicated away |
| Index | `index/registry.py`, `qdrant_store.py` | add, update and delete with versioned, idempotent writes; collections remember their embedding model and refuse a mismatched one |
| Retrieval | `retrieval/fusion.py`, `ranking.py`, `links.py`, `search.py` | **hand-written** RRF and weighted fusion, coverage-aware selection (MMR plus sub-question coverage), title links, cross-encoder reranking |
| LLM | `llm/gateway.py`, `retry.py`, `ratelimit.py`, `errors.py` | **hand-written** error classification (retry, quota, fatal), backoff with jitter, per-model rate limits, SQLite cache, fallback, cost log |
| RAG | `rag/baseline.py`, `citations.py`, `sufficiency.py` | structured answers with source labels; citation verification and refusal rules in code |
| Agent | `agent/graph.py`, `nodes.py`, `contradiction.py` | LangGraph state machine with plain-function nodes; contradictions found in code from extracted claims |
| Evaluation | `evaluation/*`, `scripts/run_*_eval.py` | **hand-written** metrics, golden set, LLM judge, record/replay prompt regression tests |
| API and page | `api/*`, `ui/static/index.html` | REST API, streamed steps, document upload and deletion, a page with source chips and a "sources disagree" panel |
| Tracing | `tracing.py` | OpenTelemetry spans with OpenInference names for each question, agent step, search stage and LLM call |

Every decision, with the alternatives and the measurements behind it: [docs/DECISIONS.md](docs/DECISIONS.md).

## Quickstart

Requirements: Docker, an OpenAI API key (embeddings) and a Gemini API key (free tier).

```bash
cp .env.example .env                                     # fill in the two API keys
docker compose up -d --build                             # Qdrant, the app, Phoenix
docker compose exec app python scripts/quickstart.py     # index a 500-question sample (~2 min, < $0.10)
```

Open http://localhost:8000 and pick one of the example questions, or upload your own documents in the Documents tab.

Every question is traced in Phoenix at http://localhost:6006, reachable from this computer only and without a login:

<p align="center">
  <img src="docs/images/phoenix-trace.png" width="760" alt="A Crosscheck trace in Arize Phoenix: the span tree with agent steps, the retrieval stages and their timings, and the selected LLM span with model, tokens, cost, prompt and structured output.">
</p>

## Development

Requirements: Python 3.12, [uv](https://docs.astral.sh/uv/), Docker.

```bash
uv sync
uv run pytest -q                                         # offline: fakes for every API, in-memory Qdrant
uv run ruff check . && uv run ruff format --check .
```

Run the app outside Docker against any Qdrant (`QDRANT_URL`; `app.index_name` in `config/config.yaml` picks the collection):

```bash
uv run uvicorn crosscheck.api.main:build_app --factory --port 8000
```

Build the full dataset and index (5,000 questions, 46,172 paragraphs, ~$0.77 of embeddings):

```bash
docker run -d --name qdrant-eval -p 6333:6333 -v qdrant-eval-storage:/qdrant/storage qdrant/qdrant:v1.20.0
uv run --group data python scripts/build_dataset.py
uv run python scripts/index_corpus.py --strategy paragraph --embedder production --index-name paragraph__large --qdrant-url http://localhost:6333
```

Evaluate (retrieval needs no LLM; answers use the free Gemini tier plus a few cents for the judge):

```bash
uv run python scripts/run_retrieval_eval.py --grid links_final --split test --n 500
uv run python scripts/build_golden_index.py
uv run python scripts/run_answer_eval.py --system agent --generator gemini
```

**Configuration:** every model name, threshold and limit lives in `config/config.yaml`, token prices in `config/pricing.yaml`. **Secrets** come only from the environment (`.env`, git-ignored; template in `.env.example`); the app stops at startup with a clear message if one is missing.

## Repository layout

```
src/crosscheck/   application code (see the table above)
scripts/          dataset build, indexing, quickstart sample, evaluations, golden set
config/           config.yaml, pricing.yaml
eval/             golden set, synthetic documents, evaluation grids and committed results
tests/            offline unit tests and the prompt-regression replay cassette
docs/             design decisions, evaluation report, images
```

## License

[MIT](LICENSE)
