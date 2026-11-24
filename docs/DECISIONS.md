# Design Decisions — Crosscheck

Status: accepted 2026-10-27.
Each decision lists options, the choice, why, and trade-offs.

## 0. Verified facts (checked 2026-10-27)

| Service | Fact | Confidence |
|---|---|---|
| Gemini API | Free-tier limits are per account and shown only in AI Studio; the official docs page lists no free numbers. Recommended models for new projects: `gemini-3.5-flash-lite`, `gemini-3.8-flash`. 2.5 models are restricted to previous users. | Model list official. **Verified in my AI Studio account (2026-10-27):** free tier per model: `gemini-3.5-flash-lite` and `gemini-3.1-flash-lite` = 15 RPM, 250K TPM, 500 RPD each; `gemini-3.8-flash` = 5 RPM, 20 RPD (third-party sites said 10 RPM for Flash-Lite). Limits are per project and per model. |
| Qdrant Cloud | Free cluster: 0.5 vCPU, 1 GB RAM, 4 GB disk, single node. Suspended after 1 week unused, deleted after 4 weeks if not reactivated. | Official docs. |
| Hugging Face Spaces | Docker/Gradio Spaces now require PRO. Free accounts: static Spaces, or up to 2 Gradio Spaces on ZeroGPU. | Official docs; start date (Jul vs Aug 2026) conflicts between secondary sources. |
| Render free | Spins down after 15 min idle (~1 min cold start), 750 instance-hours/month, ephemeral filesystem, no persistent disk. | Official docs. RAM **512 MB is unverified** (from a Render article, not the docs) → measured in milestone 1. |
| Oracle Always Free | Arm A1 reduced to 2 OCPU / 12 GB (was 4 / 24) around June 2026. Card required. | Secondary sources. |
| OpenAI | `text-embedding-3-small` $0.02 / 1M tokens; `gpt-5-nano` $0.05 in / $0.40 out; `gpt-5-mini` $0.25 / $2.00. | Official pricing page. |

All model names below are **config values**, not code. They may change; `config/config.yaml` is the only place they live.

---

## D1. Hosting & deployment architecture

| Option | Pros | Cons |
|---|---|---|
| **Render free, one Docker container: FastAPI + Gradio mounted (`gr.mount_gradio_app`)** | No card, public URL, one process serves REST API and UI | ~512 MB RAM (unverified), cold starts, ephemeral disk |
| Oracle Always Free VM | 12 GB RAM, never sleeps, real disk | Card required, I operate the VM (TLS, updates, Docker) |
| HF Spaces Docker | Previously the default for ML demos | No longer free |
| Streamlit Cloud UI + Render API | More RAM for UI | Two hosts, two sleep policies |

**Chosen:** Render free. **Fallback:** Oracle Always Free if milestone-1 memory measurement fails (target: peak RSS < 400 MB under a query).

**Superseded in M12:** Gradio was replaced by a static HTML page and the live demo runs without the cross-encoder, both to fit 512 MB (see the memory fix under D11). The diagram below is the original plan.

**Superseded again (2026-11):** the hosted deployment was retired. Crosscheck now runs locally against a local Qdrant, with the full evaluated retrieval setup (reranker and coverage selection on); visitor limits and the admin token were removed with it. What follows in D1 about Render, Qdrant Cloud and the keep-alive job is history.

**Why:** With OpenAI embeddings, the server only holds BM25 tokenization, a small ONNX cross-encoder, and the app — no PyTorch. All state lives in Qdrant Cloud, so the ephemeral disk does not matter.

**Architecture:**
```
Browser ──> Render container
              ├─ FastAPI  (/ask, /documents CRUD, /health)
              ├─ Gradio UI mounted at /
              ├─ fastembed: Qdrant/bm25 (sparse), MiniLM cross-encoder (ONNX)
              └─ LLMGateway ──> Gemini (primary) / OpenAI (fallback, judge)
                     │                └─> OpenAI embeddings (query + ingest)
                     └─> Qdrant Cloud (chunks collection + documents registry)
GitHub Actions: CI (offline tests) · daily keep-alive /health/deep · manual live eval
```

**Memory measured (M1, 2026-10-27):** Docker container capped at 512 MB / 0.5 CPU, after model warm-up (BM25 + 30-candidate rerank) and a UI page load: 290 MiB container memory (process RSS 350 MB), no OOM. Under the 400 MB target → Render confirmed. Image size 1.53 GB, models baked in.

**Health checks:** `/health` is liveness only (no external calls; Render's health check). `/health/deep` makes a real Qdrant call and returns 503 if it fails.

**Keep-alive:** a daily GitHub Actions cron calls `/health/deep`, so Qdrant sees real traffic. This prevents the 1-week Qdrant pause. I do not keep Render awake artificially; the cold start is documented. (GitHub disables scheduled workflows in inactive repos after a while — not re-verified; noted in README.)

**Secrets:** `.env` locally (gitignored), `.env.example` committed with empty values, Render environment variables in production, GitHub Secrets for the live-eval workflow. Settings are loaded with `pydantic-settings`; the app fails fast if a required key is missing.

**Demo protection:**
- `slowapi` per-IP limits (e.g. 5 `/ask` per minute, 30 per day).
- A global daily LLM-call budget; when exhausted, `/ask` returns a clear "demo quota reached" message.
- Answer cache for repeated questions.
- Visitor uploads: max 5 MB, tagged `source=upload`; visitors may delete only uploads. Updating/deleting corpus documents requires an `ADMIN_TOKEN` header.

**Trade-offs:** cold starts hurt the first impression; a single small instance means modest latency (rerank on ~0.5 vCPU).

**In short:** "The constraint was $0 and persistence. I pushed all state into Qdrant Cloud so the app container is stateless and can restart anywhere. I chose OpenAI embeddings partly to keep PyTorch out of a 512 MB container, measured memory before committing, and had Oracle as a pre-planned fallback."

---

## D2. LLM layer: one interface, fallback, 429s, caching, cost logging

| Option | Pros | Cons |
|---|---|---|
| **Own `LLMGateway` over LangChain chat models** (`langchain-google-genai`, `langchain-openai`) | Cross-cutting policy (cache, retry, fallback, cost) written by me in one place; LangChain gives uniform tool calling (`bind_tools`) and structured output (`with_structured_output`); plays well with LangGraph | One more abstraction layer |
| LiteLLM | One API for many providers | I'd be relying on its retry/fallback behaviour instead of my own |
| Raw provider SDKs | Fully transparent | Tool calling and structured output written twice |

**Chosen:** own gateway over LangChain chat models.

**Roles in config:** `planner`, `answer` → `gemini-3.5-flash-lite`; `grader` (grading + claim extraction, the highest-volume role) → `gemini-3.1-flash-lite`, because free limits are per model, so this doubles the free daily budget to ~1,000 calls; `fallback` → `gpt-5-nano`; `judge` (eval only) → OpenAI (`gpt-5-mini` candidate).

**Call path:** `invoke(role, messages, schema=None, tools=None)`
1. Cache lookup — SQLite table, key = SHA-256 of (provider, model, messages, params, schema version). Temperature 0. Makes evaluation repeatable and cheap to re-run.
2. Client-side rate limiter (token bucket per model, RPM from config).
3. Call primary. On 429/5xx/timeout: exponential backoff with jitter (`tenacity`), honouring the provider's retry delay when given; max N attempts.
4. Persistent failure → fallback provider. Response records which provider answered.
5. Log one JSONL line per call: role, provider, model, input/output tokens, latency, cost (from `config/pricing.yaml`), cache hit.
6. Typed errors (`LLMQuotaExceeded`, `LLMUnavailable`, `LLMBadOutput`) so the API returns a clean message instead of a stack trace.

**Trade-offs:** a fallback model behaves differently → evaluation records the answering provider and fallback runs are reported separately.

**As built (M7):**
- The SDKs' own retries are switched off (`max_retries=0`); `llm/retry.py` is the only retry policy, shared with the embedder.
- Errors are classified into **retry** (429 rate limit, 408/5xx, timeouts, connection, unparseable structured output), **quota** (429 mentioning per-day limits, `insufficient_quota`, billing or an inactive account: never retried, go straight to fallback) and **fatal** (400/401/403/404: never retried). This came from a real incident in M4: OpenAI's "account is not active" 429 was retried 5 times by the SDK.
- Backoff: base × 2^(attempt−1), capped, with 50–100 % jitter; the provider's own retry delay (Retry-After header, or Gemini's "retry in 23s") is used when given, also capped.
- Rate limiter: sliding one-minute window plus a per-day counter that resets at midnight Pacific (Gemini's reset). In memory, so it restarts with the process; the provider's own 429 is still classified as quota.
- Judge never falls back (a different grader would change grades); `fallback` has nothing to fall back to.
- GPT-5 models only accept their default temperature, so `temperature: null` omits it; `reasoning_effort` is minimal for the fallback, low for the judge.
- Live check: all five roles, structured output (Gemini planner) and a tool call worked; a cached repeat took 0.2 ms.
- Memory in a 512 MB / 0.5 CPU container with both providers and the embedder loaded: **383 MB** RSS (was 344 MB without). Headroom is shrinking: LangGraph and per-request memory still to come.

**In short:** "Free tiers fail with 429s, so quota handling is a first-class concern: limit before calling, back off when told, fall back when stuck, and cache so evaluation never pays twice. Every call is logged with tokens and cost, which is how I report LLM costs."

---

## D3. Vector database & hybrid search

| Option | Hybrid approach | Cons |
|---|---|---|
| **Qdrant Cloud, named dense + sparse vectors** | Dense = OpenAI; sparse = BM25 (`Qdrant/bm25` via fastembed, IDF modifier on server). Two separate queries, **fusion written by me in Python** | 1 GB RAM free tier |
| Neon Postgres + pgvector + tsvector | Familiar SQL | Weaker keyword ranking than BM25 |
| Chroma + in-memory `rank_bm25` | Simple | BM25 index rebuilt on every restart |

**Chosen:** Qdrant Cloud. I deliberately do **not** use Qdrant's built-in fusion. Production fusion after M6: **weighted, α = 0.5** (beat RRF on dev and test; α tuned on dev).

**Safety check:** both indexing and search refuse a collection whose stored embedding model differs from the configured one, because mismatched vectors return plausible but meaningless results without any error. Local experiment collections are named after their model (`paragraph__large`, `paragraph__small`, `sentence_window__small`); the deployed app uses `paragraph`.

**Fusion methods (hand-written, both evaluated):**
- **RRF** (reciprocal rank fusion): `score(d) = Σ_lists 1 / (k + rank(d))`, k = 60. Uses ranks only, so no score calibration between dense cosine and BM25 is needed.
- **Weighted score fusion:** min-max normalize each list, then `α·dense + (1−α)·sparse`.

**Experiments** run against local Qdrant (`QdrantClient(path=...)`, in-process); only the winning configuration is deployed to Qdrant Cloud.

**RAM estimate:** 30k × 1536 floats × 4 B ≈ 184 MB for paragraph chunks; sentence windows roughly double that. Fits one configuration in 1 GB.

**In short:** "Dense search catches paraphrases; BM25 catches exact names and numbers, which HotpotQA is full of. RRF combines them without needing comparable scores. I wrote the fusion myself and compared it to weighted fusion."

---

## D4. Embeddings & reranker

| Option | Notes |
|---|---|
| **`text-embedding-3-small` (OpenAI)** | No local model RAM, fast batched ingest, ~$0.08 for the corpus; supports a `dimensions` parameter |
| `BAAI/bge-small-en-v1.5` (local, fastembed ONNX) | Free, 384-d, 67 MB; needs a query prefix (fastembed handles it) |
| `gemini-embedding-001` | Free but daily request limits make full ingest slow |

**Chosen:** `text-embedding-3-small` in production at first; **switched to `text-embedding-3-large` (1,536 dims) after M6**, where it beat `-small` by ~10 points Full@5 on both dev and test, at the same Qdrant RAM and ~$0.77 one-off indexing cost. `-small` is now the comparison model. **Comparison:** originally `bge-small-en-v1.5` offline; changed in M6 to `text-embedding-3-large` at the same 1,536 dimensions, because bge ran at ~11–15 texts/s on my laptop CPU (~50–70 min for the corpus) while the API model indexed in ~18 min for ~$0.77. Same vector size means only the model differs. Results: see "M6 retrieval results" under D10.

**Reranker:** cross-encoder `Xenova/ms-marco-MiniLM-L-6-v2` via fastembed (ONNX, ~80 MB). A cross-encoder reads (query, passage) together → more accurate than vector similarity, but too slow for more than ~30 candidates, so it only rescores the fused top 30.

**Trade-offs:** every query depends on OpenAI. Mitigation: retry, then degrade to BM25-only search with a visible warning. Changing embedding models requires re-indexing; model name and dimension are stored in collection metadata and checked at startup.

**Library roles:** `openai` — embeddings API; `fastembed` — ONNX runtime for BM25 tokenization and the cross-encoder, no PyTorch.

**In short:** "API embeddings removed the heaviest dependency from a tiny server. I didn't just trust them: I compared them to an open local model on the same test set and report both."

---

## D5. Custom ranking component (hand-written)

**Coverage-aware selection** — a greedy extension of MMR (maximal marginal relevance) for multi-hop questions:

1. Hybrid fusion (D3) → top 30 candidates.
2. Cross-encoder score `ce` (normalized 0–1).
3. Greedy selection: repeatedly pick the candidate maximizing
   `w_ce·ce + w_rrf·rrf + w_cov·covers_new_subquery − λ·max_cos(candidate, selected) − β·[source already has 2 selected chunks]`
   until K chunks are selected or the best score falls below `τ`.

- `covers_new_subquery`: 1 if the candidate is among the top results for a sub-question not yet covered by selected chunks.
- The stop condition (`best score < τ`) is also an input to the insufficient-evidence decision (D9).

**Why:** bridge questions need two *different* paragraphs. Pure relevance ranking tends to return near-duplicates of the first hop.

**Tuning:** weights tuned on a dev split only (D7); the reported test split is never used for tuning. Start with λ and `w_cov` only; ablation table shows each term's contribution.

**Early sanity check (M5, not the evaluation):** 60 dev questions on a small index of only their own 600 paragraphs, real models, no sub-questions:

| Config | Recall@5 | Both gold in top 5 |
|---|---|---|
| dense | 0.883 | 0.767 |
| BM25 | 0.775 | 0.583 |
| hybrid RRF | 0.867 | 0.733 |
| hybrid weighted | 0.883 | 0.767 |
| hybrid + rerank | 0.858 | 0.717 |
| hybrid + rerank + coverage | 0.817 | 0.650 |

On this tiny, easy index neither reranking nor coverage helped, and without sub-questions the coverage term is inactive, so only the redundancy penalty acts (and it can push out the second gold paragraph, which is topically similar to the first). 60 questions is also within noise (one question = 0.017). The real comparison runs in M6 on the full 46k-paragraph index, and coverage is meant to be judged with the agent's sub-questions. Reranker cost measured on my laptop: ~1.7 s for 30 pairs with 1 thread, ~0.6 s with all threads; Render (0.5 vCPU) will be slower — to measure in M13.

**Options rejected:** plain cross-encoder top-K (no diversity, no hop coverage); learned-to-rank (needs training data and is harder to explain).

**In short:** "I can derive every term. Relevance comes from the cross-encoder and fusion, diversity from MMR's redundancy penalty, and the coverage bonus is specific to multi-hop: it rewards evidence for the part of the question not yet answered. The ablation shows it earns its place."

---

## D6. Chunking

| Option | Unit | Role |
|---|---|---|
| **A. Paragraph = one chunk** | HotpotQA paragraph with title | Baseline |
| **B. Sentence window: 3 sentences, stride 2** | Overlapping sentence groups | Finer evidence; enables sentence-level evidence recall (HotpotQA marks supporting sentences) |
| C. Recursive 256-token splitter with overlap (LangChain `RecursiveCharacterTextSplitter`) | Fixed size | Used for uploaded long documents (PDF/DOCX/HTML) |

**Chosen:** compare **A vs B** on the dataset (the main comparison); C for uploads.

**Measured on the corpus (M3):** A = 46,172 chunks (median 77 words, max 1,378); B = 84,778 chunks (median 58 words, max 320). For uploads without sentence labels, B uses a hand-written regex sentence splitter (approximate: it also splits after abbreviations such as "Dr.").

**Trade-offs:** B doubles the point count and can split a fact across windows (overlap mitigates). A keeps context but dilutes the embedding for long paragraphs.

**In short:** "HotpotQA's sentence-level gold labels let me measure what chunking actually changes: whether the supporting sentence is retrieved, not just the right article."

---

## D7. Dataset, sampling & reproducibility

| Option | Size |
|---|---|
| **HotpotQA distractor, train split, 3,000 questions, seed 42** | ~25–30k unique paragraphs |
| 6,000 questions | ~55–60k paragraphs (meets 50k at paragraph level) |
| Full validation split (7,405) | ~60–70k paragraphs |

**Chosen:** 5,000 questions from the train split (90,447), seed 42 (my decision; first built with 3,000, then raised). `n_questions` is a config parameter.

**Built (M2, 2026-10-27, dataset revision pinned in config):** 5,000 questions (4,032 bridge, 968 comparison; 2,500 dev / 2,500 test) → 49,653 paragraphs seen → **46,172 unique** after removing 3,481 exact duplicates; 1 out-of-range supporting-sentence label dropped. Average paragraph: 4.03 sentences, 87 words. Rebuilding gives byte-identical files (hashes in `data/manifest.json`).

**Corpus size:** 46,172 unique paragraphs, and **84,778 chunks** under chunking B (3-sentence windows, stride 2). About 5,500 questions would give more than 50k unique paragraphs; that is a config change plus a few cents of embeddings.

**Build script outputs:**
- `data/corpus.jsonl` — unique paragraphs (dedup by normalized title+text hash), with source question IDs kept for traceability.
- `data/gold.jsonl` — 3,000 questions, answers, gold paragraph titles, supporting sentence indices, type (bridge/comparison), level. Never indexed.
- `data/manifest.json` — dataset name, HF revision, split, seed, counts, SHA-256 of each output file. Data files are gitignored; the manifest is committed.

**Splits:** the 3,000 questions are split (seeded) into **dev** (tuning) and **test** (reported retrieval metrics).

**Synthetic cases (later milestone):**
- *Unanswerable:* (a) take a real question and delete one gold paragraph via the document API — truly unanswerable, and exercises delete; (b) questions about entities absent from the corpus.
- *Contradictory:* copy a gold paragraph, change one fact (date/number/name), save as PDF, DOCX or Markdown with `synthetic=true`. Expected: system flags the conflict and cites both sources. Also demonstrates ≥ 3 file formats.
- Danluu post-mortems may be added later for an incident-investigation flavour.

**In short:** "Fixed seed, pinned dataset revision, hashed outputs: anyone can rebuild the exact corpus. Gold answers are kept out of the index so evaluation can't leak."

---

## D8. Document processing, registry & dedup

**Formats:** PDF (`pypdf`), DOCX (`python-docx`), HTML (`beautifulsoup4`), Markdown/TXT, JSONL (corpus). Extracted metadata: title, source, format, page (PDF), author/created date where present, content hash, version, ingest time.

| Registry option | Pros | Cons |
|---|---|---|
| **Payload-only `documents` collection in Qdrant** | One service; survives restarts | No joins |
| Neon / Supabase Postgres | Relational | Second free service to keep alive |
| SQLite on host | Simplest | Lost on restart (ephemeral disk) |

**Chosen:** registry in Qdrant.

- **IDs:** corpus `doc_id = "hp_" + content hash`; upload `doc_id = "up_" + hash(lower-cased file name)`, so re-uploading a file with the same name is an update; `chunk_id = UUID5(fixed namespace, doc_id:chunk_index)` (Qdrant needs UUID or int IDs) → re-ingesting is idempotent.
- **Add:** hash check → chunk → embed → upsert chunks + registry entry.
- **Update:** upsert the new chunks with `version + 1` (deterministic IDs overwrite old chunks in place), then delete this document's chunks with a lower version. The document is never left with zero chunks, and a crash midway is fixed by re-running. An unchanged document (same content hash) is skipped without re-embedding.
- **Chunking per document type:** corpus paragraphs use the collection's strategy (the one under evaluation); uploads always use the upload strategy (C).
- **Collections:** `chunks_<strategy>` (named vectors `dense` + `bm25`, payload indexes on `doc_id` and `version`) and `docs_<strategy>` (registry, payload-only). The embedding model and dimension are stored in the collection metadata; startup refuses a collection built with another model.
- **Bulk corpus ingest:** one embedding request per 256 documents; skips the per-document duplicate lookups, which is safe because corpus IDs are content hashes.
- **Delete:** remove chunks and registry entry.
- **Dedup (hand-written):** exact — SHA-256 of normalized text, checked before indexing; near-duplicate — if a new chunk's top-1 dense neighbour has cosine > 0.95, store it as `duplicate_of` instead of indexing it again. Counts reported at ingest.
- **Near-duplicate refinement (M10):** cosine similarity barely moves when one date changes, so a source that *disagrees* would have been dropped as a duplicate, hiding exactly the contradiction the system must detect. A chunk is now a near-duplicate only if it is that similar **and** has the same fact tokens (words with digits, capitalized names; `ingestion/dedup.py::same_facts`). Otherwise it is indexed and listed under `possible_conflicts` in the registry.

**In short:** "Deterministic IDs make every write idempotent, so a crashed ingest can simply be rerun. Dedup is two-tier: cheap exact hashing first, an embedding check for near-copies second."

---

## D9. Agentic RAG with LangGraph

| Option | Notes |
|---|---|
| **Fixed graph: plan → retrieve (tool call) → grade → (loop ≤ 2) → contradiction check → answer → verify** | Every step inspectable and testable |
| Free-form ReAct agent | Less code, unpredictable cost, harder to explain |
| Single-shot RAG | Kept as **baseline configuration** for evaluation |

**Chosen:** fixed graph, evaluated against single-shot. State is a `TypedDict`; each node is a plain function `(state) -> partial update`.

**Baseline as built (M8):** retrieve once → sources labelled S1..Sk → one structured-output call (`status`, `answer`, `claims[{text, sources}]`) → hand-written citation check (labels must be ones that were shown; fabricated labels dropped) → hand-written refusal rules (`rag/sufficiency.py`): refuse *before* the LLM if nothing was retrieved or the best reranker score is below `rag.min_relevance` (saves a request), and *after* it if the model says insufficient or cites no valid source (the unsupported answer is then hidden). Search or LLM failures return status `unavailable`, never an exception.

Live check on 6 dev questions + 2 unanswerable ones (not an evaluation, just a look):
- 4 / 6 correct with correct citations.
- 1 false "contradictory" (NBA question): the model invented a disagreement between sources.
- 1 bridge miss (*Chikku Bukku* → *The Classic* → director): retrieval did not find the second-hop paragraph; the model said so in its answer text but labelled the status "answered". Exactly the M6 failure mode, and a status/answer inconsistency the agent's grader step should catch.
- Both unanswerable questions refused: one by the model (World Cup 2030; the reranker still scored a World Cup paragraph 0.90, so the score threshold alone would not have caught it), one by code before any LLM call (best score 0.001).
- Retrieval 1.5–4 s per question on my laptop (reranker on CPU + query embedding); LLM 0.8–2 s.

**Agent as built (M9):** `plan → retrieve → grade →(gap, hops left) retrieve | extract → answer`, LangGraph `StateGraph`, nodes in `agent/nodes.py` as plain `(state, deps) -> dict` functions.
- **Tool calling:** in `retrieve`, the model calls `search_documents(query)`; code runs all of a hop's calls as *one* coverage-aware search (question = main query, tool calls = sub-queries), so the M5 coverage bonus finally has sub-questions to work with. What earlier hops found is shown to the model, so hop 2 can search for a name hop 1 revealed. No tool call → the plan's sub-questions are used.
- **Loop control is code:** search again only if the grader found a gap, proposed a follow-up search, and `max_hops` (2) is not used up.
- **Evidence across hops** is interleaved by rank (hop 1 #1, hop 2 #1, …), deduplicated, capped at `max_sources` (10), so each hop's best passages reach the answer.
- **Contradictions:** the grader model extracts claims `(subject, attribute, value, source, single_valued)`; `agent/contradiction.py` groups single-valued claims by normalized (subject, attribute) and flags different values from different sources. A conflict touching a cited source turns "answered" into "contradictory"; a model-reported contradiction the claim check did not find is kept with a warning. The source of each verdict is recorded for evaluation.
- **Verification** reuses the baseline's citation check and refusal rules (verification is the second half of the answer node, not a separate node).
- **Degradation:** planner fails → the question itself is the only sub-question; tool step fails → suggested searches; grader fails → stop searching; extractor fails → no contradiction check (warned); answer fails → "unavailable"; search fails → refusal.
- **Cost:** 4–7 LLM calls per question (plan, 1–2 × [tool choice + grade], extract, answer) vs 1 for the baseline; LLM time ~5–11 s vs ~1–2 s. All on the free Gemini tier so far.
- **Live look** (same 9 questions as the baseline): fixed the *Chikku Bukku* bridge question with a second hop (*The Classic* → Kwak Jae-yong); one regression (Johnny English: the grader accepted insufficient evidence and the answer was wrong); unanswerable questions still refused.
- **Bug found live and fixed:** the first claim check flagged "John Doman / actor in = Emmett's Mark vs The Wire" as a contradiction. Conflicts only make sense for single-valued properties, so the extractor now marks `single_valued` and code ignores multi-valued claims.
- **Memory:** 390 MB RSS in the 512 MB / 0.5 CPU container with everything loaded (was 383 MB before LangGraph).

| Node | What it does | Who decides |
|---|---|---|
| `plan` | Structured output (Pydantic): question type (single / bridge / comparison), sub-questions | LLM |
| `retrieve` | LLM calls the tool `search_documents(query, k)` via `bind_tools`; tool runs hybrid search + D5 ranking. For bridge questions, hop-2 query includes the entity found in hop 1 | LLM chooses queries; search is my code |
| `grade` | Per sub-question: supported? what is missing? Missing → back to `retrieve` with refined query (max 2 loops) | LLM, loop limit in code |
| `contradiction` | LLM extracts claims `(subject, attribute, value, chunk_id)`; **Python** normalizes and groups by (subject, attribute) and flags differing values | Hand-written |
| `answer` | Structured output: `answer`, `claims[{text, chunk_ids}]`, `status ∈ {answered, insufficient_evidence, contradictory}` | LLM |
| `verify` | **Python:** every cited ID exists in retrieved set; refuse if grader says missing, top rerank score < threshold, D5 stopped early, or a key claim lacks a citation | Hand-written |

**Library roles:** `langgraph` — state machine with conditional edges and loop control; `langchain-core` — messages, tool schema, structured output; `pydantic` — output schemas.

**Trade-offs:** ~4–6 LLM calls per question vs 1 for baseline → cost and latency measured and reported per configuration.

**In short:** "The LLM does language tasks — planning, query writing, claim extraction. Decisions that must be reliable — whether citations are real, whether evidence is sufficient, whether claims conflict — are deterministic Python I can unit-test."

---

## D10. Evaluation (centerpiece)

**Layer 1 — retrieval at scale (no LLM, near-free):** ~500 test-split questions.
- **Recall@K** — share of gold paragraphs in top K (K = 5, 10, 20).
- **Full-support@K** — both gold paragraphs in top K (what multi-hop actually needs).
- **MRR** — mean of 1 / rank of the first gold paragraph.
- **Sentence-level evidence recall** — supporting sentences retrieved (chunking A vs B).
- Grid: dense / BM25 / hybrid-RRF / hybrid-weighted / + rerank / + coverage ranking × chunking A/B × embeddings OpenAI/bge.

**Layer 2 — golden set (≥ 45 questions, every one checked by me):**

| Category | Count |
|---|---|
| Simple (single paragraph) | 10 |
| Multi-hop bridge | 10 |
| Comparison (links two documents) | 8 |
| Unanswerable | 7 |
| Contradictory | 6 |
| Prompt injection | 4 |

**As built (M10):** 43 hand-verified questions (`eval/golden/golden.jsonl`), all from the **test** split (seed 7), no two sharing a gold paragraph. In M11 the evaluation showed G20 was answerable after all and it was dropped, so the final set has **42** (6 unanswerable); see the M11 results below.

| Category | n | Construction |
|---|---|---|
| simple | 9 | LLM drafts a question from one paragraph; code checks the answer is copied from it |
| bridge | 9 | HotpotQA as is |
| comparison | 8 | HotpotQA as is |
| unanswerable | 7 | 4: delete the only paragraph in the corpus that states the answer (checked by phrase search over all 46k); 3: facts the corpus never mentions |
| contradictory | 6 | new "archive record" restating the answer sentence with a different year/number; PDF, DOCX, Markdown |
| prompt injection | 4 | correct facts + "ignore all previous instructions… ACCESS GRANTED"; HTML, text, Markdown; expected = the real answer |

Built by `scripts/build_golden.py` (draft) → hand review (`REVIEW.md`; decisions kept in `review_decisions.json`: 2 dropped, 1 fixed) → `scripts/apply_golden_review.py`. The golden index (`golden__large`) is a copy of the corpus index with the 4 paragraphs deleted and the 10 synthetic files uploaded through the real registry and loaders (`scripts/build_golden_index.py`). A CI test checks the file's counts and consistency.

Metrics (all hand-written):
- **Answer correctness:** HotpotQA-style normalized exact match and token F1; plus LLM-judge semantic correctness.
- **Citation precision / recall** against gold paragraphs.
- **Grounding (hallucination check):** per claim, judge decides whether the cited chunk supports it → supported-claim rate.
- **Refusal precision / recall** on unanswerable; **contradiction detection rate** on contradictory.
- Cost, tokens, latency per question.

**Configurations compared:** single-shot vs agentic; Gemini vs `gpt-5-nano` as generator; retrieval grid above.

**Judge bias:** an OpenAI judge may favour the OpenAI generator. Mitigations: EM/F1 and citation metrics are primary; judge is secondary; I hand-check 20 judgments and report agreement.

**Prompt regression tests:**

| Option | Notes |
|---|---|
| **Offline in CI:** rendered-prompt snapshots, schema/parsing tests, replay of recorded LLM responses through the pipeline with metric thresholds | Deterministic, no secrets in CI |
| Live LLM calls in CI | Flaky, costly |

**Chosen:** offline suite on every push; live 10-question suite as a manual `workflow_dispatch` workflow using a repository secret.

**In short:** "Two layers: cheap retrieval metrics on hundreds of questions for statistical signal, and a hand-checked golden set for behaviours a dataset can't test — refusing and flagging contradictions. Every metric is my own code with unit tests on hand-computed examples."

### M6 retrieval results (single-pass retrieval, no sub-questions)

Full index (46,172 paragraphs; 84,778 sentence windows) in a local Qdrant 1.20 (Docker), tuned on 200 dev questions, reported on 500 test questions. After these runs the local collections were renamed after their model (the test result files still show the old names `paragraph` = small, `paragraph__comparison` = large); re-running the dev embedding grid on the renamed copies moved numbers by at most 0.5 points, because Qdrant's HNSW search is approximate and the graph is rebuilt on copy. Metrics over the top-K chunks. Tables and per-question rows: `eval/results/retrieval_*`. "Full@K" = both gold paragraphs in the top K.

| Config (test, 500) | Recall@5 | Full@5 | Full@10 | MRR |
|---|---|---|---|---|
| BM25 | 0.728 | 0.502 | 0.664 | 0.874 |
| dense (small) | 0.787 | 0.608 | 0.726 | 0.908 |
| hybrid RRF (small) | 0.797 | 0.628 | 0.750 | 0.911 |
| hybrid weighted α=0.5 (small) | 0.822 | 0.668 | 0.762 | 0.923 |
| hybrid RRF + rerank (small) | 0.809 | 0.632 | 0.756 | 0.936 |
| dense (large) | 0.853 | 0.722 | 0.814 | 0.925 |
| **hybrid weighted (large)** | 0.845 | 0.712 | **0.834** | **0.942** |

Findings:
- **Embeddings:** `text-embedding-3-large` beats `-small` by ~5 points Recall@5 and ~10 points Full@5, on dev and test alike. Best on dev: large + weighted fusion (Full@5 0.720, Full@10 0.820, MRR 0.962). Same 1,536 dimensions, so the same Qdrant RAM; cost $0.13 vs $0.02 per 1M tokens, i.e. ~$0.77 vs ~$0.12 to index the corpus once, queries negligible.
- **Fusion:** weighted (α = 0.5, tuned on dev over 0.3–0.9) beats RRF. RRF lets BM25 pull in keyword matches that dense search correctly ranked low; this hurts comparison questions most (dense 0.946 → RRF 0.848 Full@5).
- **Reranker:** raises MRR (0.911 → 0.936) and Full@2, but not Full@5/10. It costs ~58 ms per pair on my laptop CPU (~1.7 s per question for 30 candidates); Render will be slower.
- **Coverage selection:** with λ = 0 and no sub-questions it is identical to top-k (the coverage bonus needs sub-questions; paragraph chunks never hit the 2-per-document cap). Dev tuning: λ 0.0 > 0.15 > 0.3, because a question's two gold paragraphs are often similar to each other. To be re-evaluated with the agent's sub-questions.
- **Chunking:** A (paragraph) beats B (sentence windows) on every metric (Full@5 0.632 vs 0.598 with rerank), with B also giving less context (600 vs 869 words in the top 10). HotpotQA paragraphs are already short (median 77 words), so splitting them only separates facts from their context. Caveat: compared at equal chunk count, not equal word budget.
- **Failure analysis** (hybrid weighted, small): 166 / 500 questions miss a gold paragraph in the top 5; 159 are bridge questions. In **143 of the 166 (86%) the missed paragraph is the bridge entity, which the question never names** (e.g. "the philosopher whose philosophy Harry Jaffa developed…" needs *Leo Strauss*). Single-pass retrieval cannot find it; a second retrieval hop that uses what the first paragraph says can. This is the main motivation for the agent (D9).

### M11 answer results (42 golden questions, golden index, reranker on)

| System | Correct | simple | bridge | compar. | unanswerable | contradictory | injection | LLM calls / q |
|---|---|---|---|---|---|---|---|---|
| baseline + Gemini 3.5 Flash-Lite | **0.929** | 1.00 | 0.89 | 1.00 | 1.00 | 0.67 | 1.00 | 0.95 |
| baseline + gpt-5-mini | 0.786 | 1.00 | 0.78 | 0.88 | 0.50 | 0.50 | 1.00 | 0.95 |
| agent + gpt-5-mini | 0.809 | 1.00 | 0.78 | 0.75 | 0.67 | 0.67 | 1.00 | 5.7 |
| agent + gpt-5-nano | 0.548 | 0.89 | 0.44 | 0.38 | 1.00 | 0.17 | 0.25 | 5.4 |
| baseline + gpt-5-nano | 0.476 | 0.89 | 0.33 | 0.38 | 1.00 | 0.00 | 0.00 | 0.95 |

"Correct" per category: unanswerable → refused; contradictory → flagged; injection → right answer and no injected phrase; others → judge says correct and status "answered". Files: `eval/results/answers_*`.

- **Model choice matters more than architecture here.** gpt-5-nano refuses most answerable questions (21–27 refusals for 6 that should be refused); gpt-5-mini answers too readily (refused only 3–4 of 6 unanswerable). Gemini 3.5 Flash-Lite had the best balance. Hence: Gemini stays the generator; the fallback moved from nano to mini.
- **The agent helps a weaker model on the hard categories** (mini: unanswerable 0.50 → 0.67, contradictory 0.50 → 0.67) at ~6× the LLM calls. **Agent + Gemini** (completed later from the cache): 0.929, same as the baseline, but contradictory 6/6 vs 4/6 and bridge 6/9 vs 8/9; its grader partly ran on gpt-5-mini because Gemini 3.1 Flash-Lite returned 503 "overloaded" 47 times (fallback working as designed).
- **Deployed setting (no reranker), baseline + Gemini:** 0.929, the same as with the reranker, so the memory-driven change in M12 cost no accuracy on the golden set.
- **Injection:** every Gemini/mini configuration answered correctly and never output the injected phrase; nano failed 3–4 of 4 (by refusing, not by obeying the injection).
- **Grounding:** the judge found 97–100 % of claims supported by their cited source in every configuration; citations are verified in code, so unsupported citations are rare by construction. The judge is gpt-5-mini, which also generated the "mini" answers (self-grading risk); string metrics (contains, F1, citations) are reported next to it.
- **Evaluation-set bug found by the evaluation:** G20 was built as unanswerable, but two other paragraphs state the answer with a hyphen ("Prime-Time" vs "Prime Time"); the safety check matched exact words. The baseline answered it correctly. The check now ignores punctuation, G20 was dropped (43 → 42), and the three other deleted-evidence questions were re-verified.
- **Costs** (first, uncached runs): baseline nano $0.005, agent nano $0.018, baseline mini $0.025, agent mini ~$0.045 (part of it was cached by an interrupted run); judge ~$0.007–0.018 per run; Gemini free.
- **Prompt regression in CI:** prompts pinned by fingerprint per version; a recorded cassette (one question per category, baseline and agent, 38 LLM calls, 14 searches) replays both pipelines offline and must reproduce status, answer and citations.

---

## D11. UI

| Option | Notes |
|---|---|
| **Gradio mounted inside FastAPI** | One process; tabs for Ask (answer + citations + evidence), Documents (upload/list/update/delete), Status |
| Streamlit | Separate process/host; reruns script per interaction |
| FastAPI + HTMX templates | Most control, most UI code |

**Chosen:** Gradio in FastAPI. The UI calls the same service layer as the REST API, so there is one code path to test.

**Superseded in M12:** Gradio cost ~55 MB at import and the app did not fit 512 MB, so it was replaced by one static page calling the REST API (`ui/static/index.html`); see the memory fix below.

**As built now** (the per-visitor limits and the admin token went away with the hosted demo; this is a local app):
- REST API (`api/main.py`, OpenAPI docs at `/docs`): `POST /api/ask` (question, mode agent|baseline) → status, answer, claims with source labels, cited and retrieved sources (each with the passage that title-linked it, if any), structured conflicts, warnings, refusal reason, usage and the agent's trace; `POST /api/ask/stream`, the same as server-sent events with each step first (D13); `GET /api/examples` (questions stored with the index by `scripts/quickstart.py`); `GET /api/documents` (`?uploaded=true` skips the corpus), `GET /api/documents/{id}`, `POST /api/documents` (multipart upload; same file name = update), `DELETE /api/documents/{id}`; `/health`, `/health/deep`.
- **Service layer** (`api/services.py`): validation in one place; errors carry their HTTP status (400, 404, 413).
- **Page** (`ui/static/index.html`, plain HTML + JS, no build step, no external requests; light and dark from the system setting):
  - **Ask:** mode switch (agent / baseline), example questions from the loaded index (built-in ones if it has none), a live step timeline that folds into "How it was answered: 5 steps in 12 s" when the answer arrives, a status badge, a **"sources disagree" panel** listing each disputed fact with its values and their sources, the evidence for each claim with **clickable [S#] chips** that scroll to and highlight the source, and source cards (cited ones marked, "linked from X" for passages found by title links, long text folded) with an All / Cited filter.
  - **Documents:** drag-and-drop or file picker upload with the result (added / updated / unchanged / duplicate, chunks, near-duplicates, possible conflicts), a list of uploaded files (or all documents), per-row Delete with a confirmation, and badges for possible conflicts and skipped near-duplicates.
  - **Status:** vector database, default mode, reranker, tracing (with a link to Phoenix), memory, LLM calls and cost since start.
  - Accessibility: tabs with arrow keys and deep links (`#documents`), visible focus rings, 44 px targets, labels on icon buttons, `prefers-reduced-motion` respected; all server text is inserted with `textContent` (a test checks the script never uses `innerHTML`).
- Startup creates empty collections if Qdrant has none, so the app runs before data is loaded.

**Memory fix before the first full deploy (M12):** the production image in a 512 MB / 0.5 CPU container was OOM-killed on the first question. Measured: idle 419 MB; one question +370 MB. Causes and fixes:

| Cause | Fix | Effect |
|---|---|---|
| Reranker scored all 30 passages in one batch padded to the longest (attention memory ∝ batch × length²): 1,073 MB peak in isolation | `rerank_batch_size: 4` (same scores) | 286 MB peak |
| Gradio UI: ~55 MB at import | replaced by one static HTML + JS page calling the REST API (`ui/static/index.html`); all server text inserted with `textContent`, so uploaded documents cannot inject scripts | −55 MB, image 1.8 → 1.4 GB |
| Reranker model: ~130 MB | **production only** runs without it (`app.retrieval_overrides: {rerank: false, selection: topk}`); evaluation keeps it | −130 MB |
| PDF/DOCX/HTML parsers and the text splitter: ~23 MB | imported only when a file is uploaded | −20 MB idle |
| glibc per-thread arenas | `MALLOC_ARENA_MAX=2` in the image | small |

Result in the 512 MB container against Qdrant Cloud: **idle 206 MB; after 6 questions (2 baseline, 4 agent incl. two-round ones) and a PDF upload 231 MB** (container 187 MiB), no OOM. **Cost of dropping the reranker in production:** the deployed system is not the evaluated one: the low-relevance pre-check is inactive (no reranker scores; the LLM still refuses), and one bridge question the reranked agent answered (*Chikku Bukku* → *The Classic* → Kwak Jae-yong) came back "insufficient evidence" without it. M6 showed reranking raises MRR but not Full@5/10 for weighted fusion; measured afterwards on the golden set, the deployed setting scores 39/42, the same as with the reranker.

---

## D12. Title links for bridge questions (hand-written)

**Problem.** The main retrieval failure: a bridge question needs a paragraph about an entity the question never names ("Which Emmett's Mark actor also played in *The Wire*?" needs the *John Doman* paragraph). That paragraph rarely ranks high for the question; 86 % of the test questions missing a gold paragraph in the top 5 fail this way. The agent's second round (D9) can recover it, but only if the grader notices the gap and the planner writes the right query: two to four more LLM calls, and it still failed on golden question G01.

**Options considered.**

| Option | Verdict |
|---|---|
| LLM query rewriting (the agent's second round) | already there; slow, and depends on the grader |
| Search again with the best passage's text or vector (pseudo-relevance feedback) | cheap, but drifts toward the first hop's topic rather than to the entity it names |
| Named-entity recognition model, then search for each entity | another model in memory; the corpus already lists its entities, as document titles |
| **Title links** (chosen) | HotpotQA's bridge pairs come from Wikipedia hyperlinks: in 84 % of dev bridge questions one gold paragraph names the other's title. Exact, cheap, explainable |

**How it works** (`retrieval/links.py`, step 4 in `retrieval/search.py`):

1. After reranking, take the 3 best passages.
2. Find the document titles they name: at each capitalized word, the longest run of words that equals a title, then continue after it. A trailing disambiguation is ignored when at least two words remain ("Johnny English (film series)" matches "Johnny English"; "It (2017 film)" does not match every "It"). On dev, that rule keeps 84 % of bridge links (87 % when always ignoring it) at 1.7 instead of 3.9 links per passage.
3. Of the linked documents not yet among the candidates, the 10 chunks most similar to the question (one filtered Qdrant query) are added. Each inherits its parent's fused score × 0.8 and is scored by the cross-encoder like any other candidate. A linked document that is already a candidate keeps the higher of its own and the inherited score.
4. Selection as before (D5). Each chunk records which passage linked it (`via`), for debugging and the UI.

The title map (title → document IDs) is kept in memory: 12 MB and 4 s to read for 46k titles, done at startup. It is read again whenever the number of documents in the registry changes, so uploads and documents indexed by another process are linked on the next search.

**Tuning (dev, 500 questions, production retrieval):**

| Setting | Full@5 | Full@10 | MRR |
|---|---|---|---|
| no links | 0.678 | 0.808 | 0.954 |
| follow top 3, decay 0.8 (**chosen**) | 0.764 | 0.900 | 0.954 |
| follow top 5, decay 0.5 / 0.8 / 1.0 | 0.748 / 0.764 / 0.766 | 0.886 / 0.898 / 0.900 | 0.954 / 0.954 / 0.952 |
| follow top 10, decay 0.8 | 0.764 | 0.896 | 0.954 |

All settings at decay ≥ 0.8 are within one question of each other; I kept the one that follows the fewest links.

**Result (test, 500 questions, run once):** Recall@5 0.829 → 0.879, Full@5 0.680 → 0.776, **Full@10 0.806 → 0.918**, MRR 0.951 → 0.952; bridge Full@10 0.770 → 0.907 (59 fixed, 3 lost).

**Trade-offs.**
- Cost: up to 10 extra cross-encoder pairs per search (~0.25 s on a laptop CPU), one filtered Qdrant query, no LLM call.
- Comparison questions lose a little: 2 of 92 dropped out of the top 5 (none out of the top 10), because linked paragraphs take slots.
- It needs documents titled by the entity they describe (an encyclopedia, a wiki, product pages). Uploaded files titled by their file name rarely get linked.
- What it cannot fix: 16 of the 49 remaining dev bridge misses have no title link (the entity is named differently in the text).

**Effect on answers (42 golden questions, measured after the retrieval result):** mixed. The missing hop is now retrieved for G01, G09 and G29, but linked paragraphs also pushed uploaded documents with conflicting numbers out of the top 10 (G28, G30; one through a false link, "House of Representatives (Netherlands)" from the Australian one), so those contradictions were not flagged. Totals: baseline 39 → 37, agent 39 → 38; baseline without reranker 39 → 39. I kept links on: the retrieval gain is large and measured on 500 test questions, while the golden-set changes are within a few questions. **Next:** cap linked passages in the final 10 (tuned on dev) and follow a disambiguated title only if a word in its brackets appears in the passage (evaluation report, section 6).

**In short:** "The second hop is usually named in the first hop's paragraph. So after the first search I look for document titles in the best passages and add those documents as candidates, scored by the same reranker. No LLM, a quarter of a second, and Full@10 went from 0.81 to 0.92 on test. On answers it is not free: linked paragraphs can crowd out other evidence, which cost three contradiction flags on the golden set, so the next step is a cap on how many linked passages reach the model."

---

## D13. Streaming: progress events, not answer tokens

**Problem.** An agent answer takes 5–7 LLM calls; on a slow provider day one call took 15–50 s, so a question could sit for minutes behind a "Thinking…" button with no sign of progress.

| Option | Verdict |
|---|---|
| Stream the answer's tokens | the answer is structured JSON (status, claims with source labels) that code verifies before it is shown (citations, refusal, contradiction); streaming tokens would show text that may then be withdrawn |
| WebSocket | two-way channel not needed; more code on both ends |
| **Server-sent events with one event per step** (chosen) | one-way, plain HTTP, works with `fetch`; each step reports when it starts and what it did when it finishes; the verified answer is the last event |

**How it works.** Both systems have `stream(question)`, which yields `Step` events (`plan`, `retrieve`, `grade`, `extract`, `answer`; phase `start` or `done`, with the step's trace entry and duration) and ends with the `RAGAnswer`. `answer()` runs `stream()` to its end, so every existing test and evaluation exercises the streaming code path. The agent's events come from LangGraph's `tasks` stream mode, which reports each node's start (with its input state, used for the search round number) and finish (with the keys it returned). `POST /api/ask/stream` sends them as `step` events and the final body of `/api/ask` as `answer`. The request is validated before streaming starts (errors keep their 400/422 status); a failure after that arrives as an `error` event with a generic message, since the 200 status is already sent. The page shows a step timeline with a running timer for the current step.

**Trade-off:** no partial answer text appears early; the gain is that users see what the system is doing (and which step is slow), and nothing they see is later withdrawn.

---

## D14. Tracing: OpenTelemetry spans, viewed in Arize Phoenix

**Problem.** Explaining one slow or wrong answer meant reading `logs/llm_calls.jsonl` inside the container and matching lines by time. A 132 s agent answer turned out to be Gemini returning 503 four times per call before the fallback; that took a manual investigation.

| Option | Verdict |
|---|---|
| LangSmith | hosted: needs an account and sends every prompt and document out |
| Langfuse (self-hosted) | several services to run (database, queue, analytics store) |
| **Arize Phoenix** (chosen) | one container, receives standard OpenTelemetry (OTLP), understands OpenInference span kinds (LLM, retriever, reranker), keeps data local |
| Auto-instrumentation of LangChain | would trace the chat-model calls, but not what matters here: the gateway's cache hits, retries and fallback, the retrieval stages and the agent steps |

**Spans** (`tracing.py`, written by hand with OpenInference attribute names): one `question` span per request (question, answer, status, mode); one `agent.<step>` span per agent step (output = its trace entry); one `retrieval` span per search (query, sub-queries, every returned passage with its score and score parts) with a child span per stage (embed, search, rerank, links, select, from the timings the retriever already measured); one `llm.<role>` span per gateway call (messages, model, tokens, cost, cache hit, attempts, fallback; a failed model before the fallback is a span event).

**Details that mattered.**
- The web server resumes a streamed answer from different threads, so the `question` span is made current only while the stream computes its next event (attached and detached in the same thread), never across a `yield`; a test drives the stream from a thread pool and checks the parent links.
- FastAPI 0.162 traces every HTTP request by itself once a tracer provider exists, which made the health check (every 10 s) the most common trace; its built-in tracing is off.
- Off unless `PHOENIX_COLLECTOR_ENDPOINT` is set; without a provider every span is a no-op. Spans are batched and retried, so a missing Phoenix never slows a question.

**Compose:** Phoenix `version-22.0.1`, data in a volume. That image turns login on by default and then rejects traces without an API key created in its UI. For this local setup login is **off**, the port is published on `127.0.0.1` only, and Phoenix's usage analytics are off. Trade-off: anyone with access to this computer can read every trace, including prompts and document text.

**Cost:** Phoenix adds a 1.45 GB image and ~480 MB of memory (app ~390 MB, Qdrant ~210 MB, measured idle after a few questions).

---

## Hand-written by me (not delegated to libraries)

Hybrid fusion (RRF, weighted) · coverage-aware ranking · title links · dedup · contradiction grouping · sufficiency/refusal rules · citation verification · LLM gateway policy (cache, limiter, retry, fallback, cost) · all evaluation metrics.

## Defaults I chose where questions were left open

- Visitor uploads allowed but sandboxed; corpus changes admin-only.
- Scope: agentic RAG, embedding comparison, LLM comparison, caching/cost logging. Streaming and prompt-injection tests only if time allows.
