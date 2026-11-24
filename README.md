# Crosscheck

[![CI](https://github.com/NoikoX/crosscheck/actions/workflows/ci.yml/badge.svg)](https://github.com/NoikoX/crosscheck/actions/workflows/ci.yml)

Question answering over a large document collection that **links facts across documents**, **cites every claim**, **says when sources disagree**, and **refuses when the documents do not contain the answer**.

| Document | What it covers |
|---|---|
| [docs/DECISIONS.md](docs/DECISIONS.md) | every design decision: options considered, choice, trade-offs, measured results |
| [docs/EVALUATION_REPORT.md](docs/EVALUATION_REPORT.md) | evaluation method, results, failure analysis, improvements |

## What it does

Ask *"Which Emmett's Mark actor also played in the HBO series The Wire?"* and the system plans two steps (who is in Emmett's Mark; which of them was in The Wire), searches for each, checks whether the evidence covers both, searches again if not, and answers **"John Doman"** with each claim linked to the paragraph that states it; the page shows each of these steps live while it runs. Ask about something the documents do not contain and it says so instead of guessing; give it two sources that disagree and it reports both.

**Corpus:** 46,172 Wikipedia paragraphs from HotpotQA (5,000 seeded questions), plus any PDF, DOCX, HTML, Markdown or text file a user uploads.

## Architecture

```
Browser ─► FastAPI (REST API, streamed steps, static page) ─► service layer (validation)
              │
              ├─ Agent (LangGraph): plan → search (tool call) → grade → search again? → extract claims → answer
              ├─ Baseline: search → answer
              │      both end in code checks: citations must point to shown passages; refuse if evidence is weak
              ├─ Hybrid retriever: OpenAI dense + BM25 sparse in Qdrant, hand-written fusion and ranking,
              │      title links (documents named in the best passages become candidates: the second hop)
              └─ LLM gateway: cache, rate limits, retry/backoff, fallback, cost log
                     Gemini 3.5/3.1 Flash-Lite (free tier) ─ fallback gpt-5-mini
Qdrant: chunks + document registry                GitHub Actions: CI on every push
Tracing: every question, agent step, search stage and LLM call as OpenTelemetry spans ─► Arize Phoenix
```

| Layer | Files | Notes |
|---|---|---|
| Ingestion | `ingestion/loaders.py`, `chunking.py`, `dedup.py` | 5 formats with metadata; 3 chunking strategies (paragraph, sentence window, recursive); exact + near-duplicate detection that keeps near-copies whose facts differ |
| Index | `index/registry.py`, `qdrant_store.py` | add / update / delete with versioned, idempotent writes; collections remember their embedding model |
| Retrieval | `retrieval/fusion.py`, `ranking.py`, `links.py`, `search.py` | **hand-written** RRF and weighted fusion, coverage-aware selection (MMR + sub-question coverage), title links for bridge questions, cross-encoder reranking |
| LLM | `llm/gateway.py`, `retry.py`, `ratelimit.py`, `errors.py` | **hand-written** error classification (retry / quota / fatal), backoff with jitter, per-model rate limits, SQLite cache |
| Tracing | `tracing.py` | OpenTelemetry spans with OpenInference names: question → agent steps → searches (passages, scores, per-stage timing) → LLM calls (tokens, cost, cache hit, retries, fallback); viewed in Arize Phoenix |
| RAG | `rag/baseline.py`, `citations.py`, `sufficiency.py` | structured answers with source labels; citation verification and refusal rules in code |
| Agent | `agent/graph.py`, `nodes.py`, `contradiction.py` | LangGraph state machine; nodes are plain functions; contradictions detected in code from extracted claims |
| Evaluation | `evaluation/*`, `scripts/run_*_eval.py` | **hand-written** metrics, golden set, LLM judge, record/replay prompt regression tests |
| API / UI | `api/*`, `ui/static/index.html` | REST endpoints, upload/list/delete documents, progress streamed as server-sent events (`POST /api/ask/stream`: each step as it starts and finishes, then the verified answer); a plain HTML + JS page with a live step timeline, clickable source chips, a "sources disagree" panel, title-link markers on sources, and drag-and-drop upload |

## Results (details in the evaluation report)

| | |
|---|---|
| Retrieval, 500 test questions | `text-embedding-3-large` + weighted hybrid + reranker + title links: Recall@5 **0.879**, both gold paragraphs in top 10 **0.918**, MRR **0.952** |
| Title links (no LLM) | both gold paragraphs in top 10: **0.806 → 0.918**; bridge questions **0.770 → 0.907** |
| Answers, 42 hand-verified golden questions | baseline and agent with Gemini both **39/42 correct** before title links: all unanswerable questions refused, all prompt injections resisted; the agent flagged **6/6** contradictions (baseline 4/6). With title links: bridge answers improve but fewer contradictions are flagged (linked passages crowd out conflicting documents): baseline 37/42, agent 38/42, baseline without reranker 39/42 |
| Model comparison | same pipeline: Gemini Flash-Lite 0.93 · gpt-5-mini 0.79–0.81 · gpt-5-nano 0.48–0.55 |
| Main failure | the paragraph about an entity the question never names is not retrieved; title links now recover most of these (above), the agent's second search round targets the rest |

## Quickstart (Docker)

Requirements: Docker, an OpenAI API key (embeddings) and a Gemini API key (free tier).

```bash
cp .env.example .env                                     # fill in the two API keys
docker compose up -d --build                             # Qdrant, the app, Phoenix (tracing)
docker compose exec app python scripts/quickstart.py     # index a 500-question sample (~2 min, < $0.10)
```

Then open http://localhost:8000; the script prints a few questions to try. Every question's trace (steps, searches with their passages, LLM calls with tokens and cost) appears in Phoenix at http://localhost:6006, which is reachable from this computer only and has no login.

## Development

Requirements: Python 3.12, [uv](https://docs.astral.sh/uv/), Docker (for a local Qdrant).

```bash
uv sync
uv run pytest -q                             # offline tests (no API calls)
```

Build the full dataset and index (5,000 questions, 46k paragraphs):

```bash
docker run -d --name qdrant-eval -p 6333:6333 -v qdrant-eval-storage:/qdrant/storage qdrant/qdrant:v1.20.0
uv run --group data python scripts/build_dataset.py
uv run python scripts/index_corpus.py --strategy paragraph --embedder production --index-name paragraph__large --qdrant-url http://localhost:6333
```

Serve the app (uses the Qdrant from `QDRANT_URL`; `app.index_name` in `config/config.yaml` picks the collection):

```bash
uv run uvicorn crosscheck.api.main:build_app --factory --port 8000
```

Evaluate:

```bash
uv run python scripts/run_retrieval_eval.py --grid embeddings --split test --n 500
uv run python scripts/build_golden_index.py
uv run python scripts/run_answer_eval.py --system agent --generator gemini
```

## Configuration and secrets

- `config/config.yaml`: every model name, threshold and limit lives here, not in code; `config/pricing.yaml`: token prices for cost logging.
- Secrets come only from the environment: `.env` (git-ignored, template in `.env.example`). The app stops at startup with a clear message if one is missing.

## Main technical choices (why, in one line each)

- **Qdrant** for dense + sparse vectors in one place, with fusion done in my own code rather than Qdrant's built-in.
- **OpenAI `text-embedding-3-large`** chosen by measurement (+10 points vs `-small`) at the same vector size and memory.
- **Weighted fusion over RRF**, tuned on dev: it lets dense search overrule weak keyword matches.
- **Gemini Flash-Lite** as the generator: free, and in evaluation the most reliable at refusing and at using only the documents.
- **Code decides what must be reliable** (when to search again, citation validity, refusal, contradictions); the LLM does language work.
- **Static HTML page instead of Gradio**: one file, no extra framework in memory (the app idles at about 200 MB).

## Repository layout

```
src/crosscheck/   application code (see the architecture table)
scripts/            dataset build, indexing, evaluations, golden set, cloud copy
config/             config.yaml, pricing.yaml
eval/               golden set, synthetic documents, evaluation configs and results
tests/              unit tests (offline, fakes for every API) + replay cassette for prompt regression
docs/               decisions, evaluation report, deployment
```
