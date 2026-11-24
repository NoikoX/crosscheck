"""Index a sample of HotpotQA so a fresh install has something to search.

    docker compose exec app python scripts/quickstart.py
    uv run --group data python scripts/quickstart.py      # or on the host

Streams the first --questions questions (pinned dataset revision), keeps each of
their paragraphs once, and indexes them into the collection the app serves
(config app.index_name). 500 questions = about 4,900 paragraphs, ~2 minutes and
under $0.10 of OpenAI embeddings. Re-running is safe: unchanged paragraphs are skipped.
"""

import argparse
from itertools import islice

from crosscheck.config import load_config, load_secrets
from crosscheck.data.hotpotqa import build, example_questions
from crosscheck.index.embeddings import make_openai_embedder
from crosscheck.index.qdrant_store import connect, ensure_collections, save_example_questions
from crosscheck.index.registry import DocumentIndex
from crosscheck.index.sparse import BM25Encoder
from crosscheck.ingestion.loaders import load_corpus_record
from crosscheck.llm.pricing import Pricing
from crosscheck.retrieval.local_models import load_local_models

BATCH_DOCS = 512  # documents per progress line


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--questions", type=int, default=500)
    args = parser.parse_args()

    from datasets import load_dataset  # dependency group "data"; only this script needs it

    cfg, secrets = load_config(), load_secrets()
    d = cfg.dataset
    print(f"Reading {args.questions} HotpotQA questions ...", flush=True)
    stream = load_dataset(
        d.hf_name, d.hf_config, split=d.split, revision=d.hf_revision, streaming=True
    )
    result = build(list(islice(stream, args.questions)), d.dev_fraction)
    docs = [load_corpus_record(row) for row in result.corpus]

    client = connect(secrets, timeout=60)
    embedder = make_openai_embedder(secrets, cfg.embeddings)
    sparse = BM25Encoder(load_local_models(cfg.local_models, with_reranker=False).sparse)
    name, strategy = cfg.app.index_name, cfg.index.chunking_strategy
    ensure_collections(client, strategy, embedder.model, embedder.dimensions, index_name=name)
    index = DocumentIndex(
        client,
        strategy,
        cfg.chunking,
        embedder,
        sparse,
        cfg.index.near_duplicate_threshold,
        index_name=name,
    )

    added = 0
    for start in range(0, len(docs), BATCH_DOCS):
        results = index.add_many(docs[start : start + BATCH_DOCS])
        added += sum(r.status == "added" for r in results)
        print(f"  indexed {min(start + BATCH_DOCS, len(docs))}/{len(docs)} paragraphs", flush=True)

    cost = Pricing.load().cost(embedder.model, embedder.tokens_used, 0) or 0.0
    print(
        f"\nDone: {len(docs)} paragraphs in '{name}' ({added} new), "
        f"{embedder.tokens_used:,} embedding tokens, about ${cost:.3f}."
    )
    examples = example_questions(result.gold, n=6)
    save_example_questions(client, name, examples)  # the page offers these
    print("\nOpen http://localhost:8000 and try:")
    for question in examples:
        print(f"  - {question}")


if __name__ == "__main__":
    main()
