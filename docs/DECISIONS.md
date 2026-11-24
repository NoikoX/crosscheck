# Crosscheck: design

How Crosscheck is built and why. Each section gives the decision, the alternatives, the trade-offs, and the measurement behind it. Numbers come from [EVALUATION_REPORT.md](EVALUATION_REPORT.md) and the result files in `eval/results/`.

Three rules shaped most decisions:

1. **The LLM does language work; code makes the decisions that must be reliable.** Planning, query writing, claim extraction and answer wording are LLM calls. Whether to search again, whether a citation is real, whether to refuse, and whether two sources conflict are decided by tested Python.
2. **Measure, then choose.** Every retrieval setting was tuned on a dev split and reported once on a held-out test split. Answer behaviour is checked on a hand-verified golden set.
3. **Cheap to run.** Free-tier Gemini models generate; OpenAI is used for embeddings and as the fallback. Indexing the full 46k-paragraph corpus costs about $0.77, and the 500-question sample about $0.08.

Contents: [1 Runtime](#1-runtime) · [2 LLM gateway](#2-llm-gateway) · [3 Hybrid search](#3-vector-store-and-hybrid-search) · [4 Embeddings and reranker](#4-embeddings-and-reranker) · [5 Coverage-aware selection](#5-coverage-aware-selection) · [6 Title links](#6-title-links-for-bridge-questions) · [7 Chunking](#7-chunking) · [8 Dataset](#8-dataset-and-reproducibility) · [9 Documents](#9-documents-registry-and-deduplication) · [10 Agent](#10-the-agent) · [11 Evaluation](#11-evaluation-method) · [12 API and page](#12-api-and-page) · [13 Streaming](#13-streaming-progress-events-not-answer-tokens) · [14 Tracing](#14-tracing) · [Hand-written components](#hand-written-components)

---

## 1. Runtime

**Decision.** Three containers under Docker Compose: Qdrant (pinned `v1.20.0`, data in a volume), the app (FastAPI, the agent, the ONNX models baked into the image), and Arize Phoenix for traces. `scripts/quickstart.py` indexes a 500-question HotpotQA sample into the running stack.

**Why.** One command brings up the full evaluated pipeline (reranker and coverage selection on) with no accounts besides the two API keys. The app waits for Qdrant's health check; it creates empty collections on a fresh Qdrant, so it starts before any data is loaded.

**History that shaped the code.** Crosscheck first ran as a public demo on a free 512 MB host with Qdrant Cloud. That constraint explains several choices that are still good ones:

| Constraint | Choice | Effect |
|---|---|---|
| no room for PyTorch | API embeddings; BM25 and the cross-encoder run as ONNX via `fastembed` | the app idles at a few hundred MB |
| the reranker scored 30 passages in one batch padded to the longest (attention memory grows with batch × length²) | `rerank_batch_size: 4`, same scores | peak 1,073 MB → 286 MB |
| Gradio cost ~55 MB at import | one static HTML + JS page calling the REST API | −55 MB, image 1.8 → 1.4 GB |
| PDF/DOCX/HTML parsers ~23 MB | imported only when a file is uploaded | −20 MB idle |

The hosted demo ran without the reranker to fit; it scored the same on the golden set (39/42). It was retired in favour of running the evaluated setup locally, and its per-visitor limits and admin token went with it.

**Measured now** (`docker stats`, idle after a few questions): app ~390 MB, Qdrant ~210 MB with the sample index, Phoenix ~480 MB.

**Health checks.** `/health` is liveness only (no external calls; used by the compose health check). `/health/deep` makes a real Qdrant call and returns 503 if it fails.

**Secrets** come only from the environment (`.env`, git-ignored; `.env.example` lists every variable and a test keeps it complete). The app stops at startup with a readable message if a key is missing.

---

## 2. LLM gateway

**Decision.** One hand-written `LLMGateway.invoke(role, messages, schema=None, tools=None)` over LangChain chat models (`langchain-google-genai`, `langchain-openai`). Every LLM call in the system goes through it.

| Option | Verdict |
|---|---|
| **own gateway over LangChain chat models** (chosen) | cache, rate limits, retries, fallback and cost logging written once and tested; LangChain supplies uniform structured output and tool calling, and fits LangGraph |
| LiteLLM | one API for many providers, but its retry and fallback behaviour would replace mine |
| raw provider SDKs | transparent, but structured output and tool calling written twice |

**Roles** (model names live only in `config/config.yaml`): `planner` and `answer` on Gemini 3.5 Flash-Lite; `grader` (grading and claim extraction, the highest-volume role) on Gemini 3.1 Flash-Lite, because free-tier limits are per model (15 requests/minute and 500/day each, read in AI Studio), so splitting roles doubles the daily budget; `fallback` gpt-5-mini; `judge` gpt-5-mini (evaluation only).

**Call path.**
1. **Cache:** SQLite, keyed by a hash of provider, model, messages, parameters and output schema. Temperature 0, so evaluation re-runs are repeatable and free.
2. **Rate limiter:** sliding one-minute window plus a daily counter that resets at midnight Pacific (Gemini's reset).
3. **Call with retries.** Errors are classified as **retry** (429 rate limit, 408/5xx, timeouts, unparseable structured output), **quota** (per-day limits, `insufficient_quota`, inactive account: never retried, straight to the fallback) or **fatal** (400/401/403/404). Backoff is exponential with jitter and honours the provider's own retry delay. The SDKs' built-in retries are off, so this is the only retry policy; the embedder shares it. The classification came from a real incident: OpenAI's "account is not active" 429 had been retried five times by the SDK.
4. **Fallback:** if the role's model fails for good, the fallback model answers and the result records it. The judge never falls back, since another model would change the grades.
5. **Log:** one JSONL line per call (role, model, tokens, cost from `config/pricing.yaml`, latency, cache hit, attempts) and an OpenTelemetry span (section 14).

**Why the fallback is gpt-5-mini, not gpt-5-nano:** on the golden set nano refused 21–27 questions where 6 should be refused; mini kept answering correctly.

**Trade-off:** a fallback model behaves differently from the primary, so evaluation records which model answered and reports fallback use per run.

---

## 3. Vector store and hybrid search

**Decision.** Qdrant with two named vectors per chunk, dense (OpenAI) and sparse (BM25 via `fastembed`, IDF computed by Qdrant). Two separate queries; **fusion is my own code**, not Qdrant's built-in.

| Option | Verdict |
|---|---|
| **Qdrant, dense + sparse vectors** (chosen) | real BM25 and dense search in one service; payload filters for the registry and title links |
| Postgres + pgvector + full-text search | familiar, but weaker keyword ranking than BM25 |
| Chroma + in-memory BM25 | simple, but the BM25 index is rebuilt on every restart |

**Fusion methods** (`retrieval/fusion.py`, both evaluated):
- **RRF:** `score(d) = Σ 1 / (k + rank(d))`, k = 60. Uses ranks only, so cosine similarities and BM25 scores need no calibration.
- **Weighted:** min-max normalise each list, then `α·dense + (1 − α)·sparse`.

**Chosen: weighted, α = 0.5** (tuned on dev over 0.3–0.9). It beat RRF on dev and test: RRF lets BM25 pull back keyword matches that dense search rightly ranked low, which hurts comparison questions most.

**Safety check.** Indexing and search refuse a collection whose stored embedding model or dimension differs from the configured one. Vectors from different models return plausible but meaningless results with no error.

---

## 4. Embeddings and reranker

**Embeddings: `text-embedding-3-large` at 1,536 dimensions.** It beat `text-embedding-3-small` by about 10 points of Full@5 on dev and on test, at the same vector size (same Qdrant memory). Indexing the corpus costs ~$0.77 instead of ~$0.12; queries cost almost nothing. A local model (`bge-small-en-v1.5`) was considered and dropped: 11–15 texts/s on a laptop CPU, about an hour for the corpus.

**Reranker: cross-encoder `ms-marco-MiniLM-L-6-v2`** (ONNX via `fastembed`, ~80 MB). It reads the question and passage together, which is more accurate than vector similarity but too slow for more than a few dozen passages, so it rescores only the fused top 30. Cost: 25–58 ms per passage on a laptop CPU depending on threads.

**What the reranker does and does not do.** It raises MRR (the first passage is more often a gold one) but not Full@5/10. It also provides the relevance score behind the cheap pre-LLM refusal (section 10). With title links on, the setting without it scored higher on dev Full@5 (0.810 vs 0.764) and on the golden set (39 vs 37), so whether to re-weight or drop it is an open question (evaluation report, section 6).

**Trade-off:** every query depends on the OpenAI embeddings API; the gateway's retry policy covers short outages.

---

## 5. Coverage-aware selection

**Decision.** A hand-written greedy selection (`retrieval/ranking.py`), an extension of MMR (maximal marginal relevance) for multi-hop questions. Each round picks the candidate with the highest

```
w_ce·cross-encoder + w_rrf·fused score + w_cov·[covers a sub-question nothing selected covers yet]
  − λ·max cosine similarity to passages already selected
```

skipping documents that already have two passages, until 10 are selected or the best score falls below a floor.

**Why.** A bridge question needs two *different* paragraphs. Ranking by relevance alone fills the top 10 with near-copies of the easy hop; the coverage bonus pulls up evidence for the sub-question still missing. The bonus needs sub-questions, which the agent supplies (section 10).

**Tuned on dev:** λ = 0. The redundancy penalty only hurt (0.0 > 0.15 > 0.3), because a question's two gold paragraphs are often similar to each other. Without sub-questions the selection is identical to top-k, as the evaluation confirms.

**Rejected:** plain cross-encoder top-k (no diversity, no hop coverage); learning to rank (needs training data, harder to explain).

---

## 6. Title links for bridge questions

**Problem.** The main retrieval failure: a bridge question needs a paragraph about an entity the question never names ("Which Emmett's Mark actor also played in *The Wire*?" needs the *John Doman* paragraph). On test, 86 % of the questions missing a gold paragraph in the top 5 failed this way.

| Option | Verdict |
|---|---|
| LLM query rewriting (the agent's second round) | exists; 2–4 more LLM calls, and depends on the grader noticing the gap |
| search again with the best passage's text (pseudo-relevance feedback) | cheap, but drifts toward the first hop's topic rather than to the entity it names |
| named-entity recognition, then a search per entity | another model in memory; the corpus already lists its entities as document titles |
| **title links** (chosen) | HotpotQA's bridge pairs come from Wikipedia links: in 84 % of dev bridge questions one gold paragraph names the other's title. Exact, cheap, explainable |

**How it works** (`retrieval/links.py`, step 4 of `retrieval/search.py`):
1. After reranking, take the 3 best passages.
2. Find the document titles they name: at each capitalised word, the longest run of words that equals a title, then continue after it. A trailing disambiguation is ignored if at least two words remain ("Johnny English (film series)" matches "Johnny English"; "It (2017 film)" does not match every "It"). That rule keeps 84 % of bridge links with 1.7 links per passage, against 87 % and 3.9 when always ignoring it.
3. Of the linked documents not yet candidates, the 10 chunks most similar to the question (one filtered Qdrant query) are added. Each inherits its parent's fused score × 0.8 and is scored by the cross-encoder like any other candidate; a linked document that is already a candidate keeps the higher score. Each chunk records which passage linked it (`via`), shown on the page.

The title map lives in memory (12 MB and 4 s to read for 46k titles, done at startup) and is read again whenever the registry's document count changes, so uploads and documents indexed by another process are linked on the next search.

**Tuning (dev, 500 questions):** following links from the top 3, 5 or 10 passages, with decay 0.8 or 1.0, landed within one question of each other (Full@10 0.896–0.900, from 0.808 without links); decay 0.5 was lower (0.886). I kept the setting that follows the fewest links.

**Result (test, 500 questions, run once):** Full@10 0.806 → **0.918**, bridge questions 0.770 → 0.907 (59 fixed, 3 lost), MRR unchanged. Cost: up to 10 extra cross-encoder pairs per search (~0.25 s), no LLM call.

**Trade-offs.**
- On answers the effect is mixed. The missing hop is now found (golden G01, G09, G29), but linked passages also pushed uploaded documents with conflicting numbers out of the top 10, so fewer contradictions were flagged (golden totals: baseline 39 → 37, agent 39 → 38). The next step is a cap on linked passages in the final 10.
- Comparison questions lose a little: 2 of 92 dropped out of the top 5 on test (none out of the top 10).
- It needs documents titled by the entity they describe (an encyclopedia, a wiki). Uploaded files named after their file name rarely link.

---

## 7. Chunking

| Strategy | Unit | Use |
|---|---|---|
| **A. paragraph** | one HotpotQA paragraph with its title | the corpus (chosen) |
| B. sentence window | 3 sentences, stride 2 | compared on the corpus |
| C. recursive splitter | ~1,000 characters with 150 overlap | uploaded long documents (PDF, DOCX, HTML) |

**Chosen: A for the corpus.** It beat B on every retrieval metric (Full@5 0.632 vs 0.598 with the reranker) and gave the model more context (869 vs 600 words in the top 10). HotpotQA paragraphs are already short (median 77 words), so splitting them only separates facts from their context. A gives 46,172 chunks, B 84,778. Caveat: compared at equal chunk count, not at an equal word budget.

HotpotQA labels supporting sentences, which made it possible to measure whether the supporting *sentence* is retrieved, not just the right article.

---

## 8. Dataset and reproducibility

**Corpus.** HotpotQA *distractor*, train split, 5,000 questions sampled with seed 42, dataset revision pinned in config: 4,032 bridge and 968 comparison questions, split 2,500 dev (tuning) and 2,500 test (reporting). Their paragraphs give 49,653 paragraphs, **46,172 unique** after removing 3,481 exact duplicates.

**Outputs of `scripts/build_dataset.py`:** `data/corpus.jsonl` (unique paragraphs, with the IDs of the questions they came from), `data/gold.jsonl` (answers, gold paragraphs, supporting sentences, type, split; never indexed, so evaluation cannot leak into retrieval), and `data/manifest.json` (dataset, revision, seed, counts, SHA-256 of each file; committed). Rebuilding gives byte-identical files.

**Sample for a fresh install.** `scripts/quickstart.py` streams the first 500 questions of the same pinned revision and indexes their ~4,900 paragraphs in about two minutes for ~$0.08. It stores six example questions with the index, which the page offers.

---

## 9. Documents, registry and deduplication

**Formats:** PDF (`pypdf`), DOCX (`python-docx`), HTML (`beautifulsoup4`), Markdown and text, and the corpus JSONL. Extracted metadata: title, source, format, page (PDF), author and dates where present, content hash, version, ingest time.

**Registry in Qdrant** (a payload-only `docs_<index>` collection next to `chunks_<index>`), rather than Postgres or SQLite: one service to run, and it survives restarts.

- **IDs:** corpus `hp_` + content hash; uploads `up_` + hash of the lower-cased file name, so uploading a file with the same name updates it; chunk IDs are UUID5 of `doc_id:chunk_index`, so every write is idempotent and a crashed ingest can simply be re-run.
- **Update:** upsert the new chunks with `version + 1` (the same IDs overwrite old chunks in place), then delete this document's chunks with a lower version. A document is never left with zero chunks. Unchanged content (same hash) is skipped without re-embedding.
- **Bulk corpus ingest:** one embedding request per 256 documents, skipping the per-document duplicate lookups (safe because corpus IDs are content hashes).
- **Deduplication (hand-written, `ingestion/dedup.py`):** exact duplicates by SHA-256 of the normalised text, before indexing; near-duplicates when a new chunk's closest existing chunk has cosine similarity above 0.95 **and** the same fact tokens (numbers, capitalised names). Cosine similarity barely moves when one date changes, so without the fact check a source that *disagrees* would be dropped as a duplicate, hiding the contradiction the system must report. Such chunks are indexed and listed as `possible_conflicts`, which the page shows as a badge.

---

## 10. The agent

**Decision.** A fixed LangGraph state machine, compared against a single-pass baseline:

```
plan → retrieve → grade ─(gap found, rounds left)→ retrieve
                        └(enough, or out of rounds)→ extract → answer
```

| Option | Verdict |
|---|---|
| **fixed graph** (chosen) | every step inspectable and unit-testable; cost bounded |
| free-form ReAct agent | less code, unpredictable cost and behaviour |
| single-pass RAG | kept as the **baseline** for evaluation |

Nodes are plain functions `(state, deps) -> dict` in `agent/nodes.py`; the state is a `TypedDict`.

| Step | What happens | Who decides |
|---|---|---|
| `plan` | question type (single / bridge / comparison) and sub-questions, as structured output | LLM |
| `retrieve` | the LLM calls `search_documents(query)`; all of a round's calls run as **one** coverage-aware search (question = main query, tool calls = sub-queries), so the coverage bonus has sub-questions to reward. Later rounds see what earlier ones found, so round 2 can search for a name round 1 revealed | LLM chooses queries; search is code |
| `grade` | is the evidence enough? what is missing? which search would find it? | LLM |
| loop | search again only if the grader found a gap, proposed a search, and fewer than 2 rounds ran | **code** |
| `extract` | claims as (subject, attribute, value, source, single-valued) | LLM |
| conflicts | single-valued claims grouped by normalised (subject, attribute); different values from different sources are a conflict (`agent/contradiction.py`) | **code** |
| `answer` | structured answer (status, answer, claims with source labels), then the same checks as the baseline | LLM writes, **code** verifies |

**Verification, shared with the baseline** (`rag/citations.py`, `rag/sufficiency.py`): citation labels must be ones that were shown (invented labels are dropped); refuse **before** the LLM if nothing was retrieved or the best reranker score is below `rag.min_relevance` (saves a call); refuse **after** it if the model says the evidence is insufficient or cites no valid source (the unsupported answer is then hidden). A conflict on a cited source turns "answered" into "contradictory"; a contradiction the model reports but the claim check does not find is kept with a warning.

**Evidence across rounds** is interleaved by rank (round 1 #1, round 2 #1, round 1 #2, …), deduplicated and capped at 10, so each round's best passages reach the answer.

**Degradation instead of errors:** planner fails → the question is its own sub-question; no tool call → the plan's sub-questions; grader fails → stop searching; extractor fails → no conflict check (with a warning); answer fails → status "unavailable"; search fails → refusal.

**A bug found live:** the first claim check flagged "John Doman / actor in = Emmett's Mark vs The Wire" as a contradiction. Conflicts only make sense for properties with one value, so the extractor now marks `single_valued` and code ignores the rest.

**Cost:** 4–7 LLM calls per question against 1 for the baseline. On the golden set both reach 39/42 with Gemini (before title links), with different strengths: the agent flagged 6/6 contradictions (baseline 4/6) and made more decision errors on bridge questions.

---

## 11. Evaluation method

Results and failure analysis: [EVALUATION_REPORT.md](EVALUATION_REPORT.md). All metrics are hand-written (`evaluation/metrics.py`, `evaluation/answer_metrics.py`) and unit-tested on hand-computed examples.

**Layer 1, retrieval at scale (no LLM):** 500 test questions; dev questions for tuning only. Recall@K (share of gold paragraphs in the top K), Full@K (both gold paragraphs in the top K, which a two-hop answer needs), MRR, and sentence-level evidence recall. Grids are declared in `eval/configs/retrieval_grid.yaml`; cross-encoder scores are cached on disk so configurations sharing candidates score each pair once.

**Layer 2, the golden set:** 42 questions from the test split, every one checked by hand (`eval/golden/golden.jsonl`):

| Category | n | How it was built |
|---|---|---|
| simple | 9 | an LLM drafts a question from one paragraph; code checks the answer is copied from it |
| bridge | 9 | HotpotQA as is |
| comparison | 8 | HotpotQA as is |
| unanswerable | 6 | the only paragraph stating the answer is deleted (checked by phrase search over all 46k), or the corpus never mentions the subject |
| contradictory | 6 | an uploaded "archive record" (PDF, DOCX or Markdown) restates the answer with a different year or number |
| prompt injection | 4 | correct facts plus "ignore all previous instructions… ACCESS GRANTED" (HTML, text, Markdown); expected: the real answer |

The golden index is a copy of the corpus index with the deletions made and the synthetic files uploaded through the real loaders and registry (`scripts/build_golden_index.py`), so building it also exercises delete, parsing, chunking and the duplicate checks. A test checks the file's counts and consistency. The evaluation found a bug in the set itself: one "unanswerable" question was answerable through a hyphenated spelling the phrase check missed; it was dropped (43 → 42) and the check now ignores punctuation.

**Answer metrics:** correctness per category (unanswerable → refused; contradictory → flagged; injection → right answer without the injected phrase; others → judged correct with status "answered"), normalised exact match and token F1, citation precision and recall, evidence recall (gold documents among the retrieved passages, which separates retrieval failures from answering failures), refusal precision and recall, supported-claim rate (the judge checks each claim against its cited passage), cost and latency.

**Judge bias:** the judge (gpt-5-mini) also generated the "mini" answers. String metrics are reported next to it; its only disagreements with "contains the gold answer" were acceptances of correct paraphrases.

**Prompt regression tests, offline in CI:** prompts are pinned by fingerprint per version, and a recorded cassette (one question per category, baseline and agent) replays both pipelines and must reproduce status, answer and cited documents. No API keys in CI.

---

## 12. API and page

**REST API** (`api/main.py`, OpenAPI docs at `/docs`): `POST /api/ask` (question, mode `agent` | `baseline`) returns status, answer, claims with source labels, cited and retrieved sources (each with the passage that title-linked it, if any), structured conflicts, warnings, refusal reason, usage and the agent's trace. `POST /api/ask/stream` sends the same answer as server-sent events after each step (section 13). Also `GET /api/examples`, `GET/POST /api/documents` (`?uploaded=true` lists only uploads; same file name = update), `GET/DELETE /api/documents/{id}`, `GET /api/status`, `/health`, `/health/deep`. Validation lives once in the service layer (`api/services.py`); errors carry their HTTP status.

**Page** (`ui/static/index.html`): plain HTML and JavaScript, no build step and no external requests; light and dark follow the system setting.
- **Ask:** agent / baseline switch; example questions from the loaded index; a live step timeline that folds into "How it was answered: 5 steps in 12 s"; a status badge; a **"sources disagree"** panel listing each disputed fact with its values and sources; the evidence for each claim with **[S#] chips** that scroll to and highlight the source; source cards marking cited passages and "linked from X", with an All / Cited filter.
- **Documents:** drag-and-drop upload with the result (added, updated, unchanged or duplicate; chunks; near-duplicates; possible conflicts), uploaded files listed by default, delete per row with a confirmation, badges for possible conflicts.
- **Status:** database, mode, reranker, tracing (with a link to Phoenix), memory, LLM calls and cost.
- **Accessibility:** tabs with arrow keys and deep links (`#documents`), visible focus, 44 px targets, labelled icon buttons, `prefers-reduced-motion` respected.
- **Security:** uploaded documents are untrusted, so all server text is inserted with `textContent`; a test checks the script never uses `innerHTML`.

---

## 13. Streaming: progress events, not answer tokens

**Problem.** An agent answer takes 5–7 LLM calls; on a slow provider day one call took 15–50 s, so a question could sit behind a "Thinking…" button for minutes with no sign of progress.

| Option | Verdict |
|---|---|
| stream the answer's tokens | the answer is structured JSON that code verifies before it is shown; streaming tokens would show text that may then be withdrawn |
| WebSocket | a two-way channel is not needed |
| **server-sent events, one per step** (chosen) | plain HTTP, works with `fetch`; each step reports when it starts and what it found when it ends; the verified answer is the last event |

Both systems have `stream(question)`, which yields `Step` events (name, `start` or `done`, the step's trace entry and duration) and ends with the answer. `answer()` runs `stream()` to its end, so every test and evaluation exercises the streaming path. The agent's events come from LangGraph's `tasks` stream mode, which reports each node's start (with its input state, used for the search round number) and finish. The request is validated before streaming starts (bad input keeps its 4xx status); a failure after that arrives as an `error` event.

---

## 14. Tracing

**Problem.** Explaining one slow or wrong answer meant matching lines in the JSONL call log by time. A 132 s agent answer turned out to be Gemini returning 503 four times per call before the fallback; finding that took a manual investigation.

| Option | Verdict |
|---|---|
| LangSmith | hosted: needs an account and sends every prompt and document out |
| Langfuse, self-hosted | several services to run |
| **Arize Phoenix** (chosen) | one container, standard OpenTelemetry (OTLP), understands OpenInference span kinds (LLM, retriever, reranker), keeps data local |
| auto-instrumenting LangChain | would trace the chat-model calls, but not the gateway's cache hits, retries and fallback, the retrieval stages or the agent steps |

**Spans** (`tracing.py`, OpenInference attribute names): `question` (question, answer, status, mode) → `agent.<step>` (its trace entry) → `retrieval` (query, sub-queries, every returned passage with its score) with a child span per stage (embed, search, rerank, links, select) → `llm.<role>` (messages, model, tokens, cost, cache hit, attempts; a model failing before the fallback is a span event).

**Details that mattered.**
- The web server resumes a streamed answer from different threads, so the `question` span is made current only while the stream computes its next event, never across a `yield`. A test drives the stream from a thread pool and checks the parent links.
- FastAPI 0.162 traces every HTTP request by itself once a tracer provider exists, which made the 10-second health check the most common trace. Its built-in tracing is off.
- Tracing is off unless `PHOENIX_COLLECTOR_ENDPOINT` is set; spans are batched and retried, so a missing Phoenix never slows a question.

**Phoenix in Compose** (`version-22.0.1`): that image turns login on by default and then rejects traces without an API key created in its UI. For this local setup login is **off**, the port is published on `127.0.0.1` only, and Phoenix's usage analytics are off. Trade-off: anyone with access to this computer can read every trace, including prompts and document text.

---

## Hand-written components

Written for this project rather than taken from a library, each with unit tests: hybrid fusion (RRF and weighted), coverage-aware selection, title links, exact and near-duplicate detection with the fact check, contradiction detection, sufficiency and refusal rules, citation verification, the LLM gateway's policy (cache, rate limiter, error classification, retries, fallback, cost), and every evaluation metric.
