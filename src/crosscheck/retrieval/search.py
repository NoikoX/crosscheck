"""Hybrid retrieval pipeline.

  1. For the question and each sub-question: dense search + BM25 search, fused (RRF or weighted).
  2. Pool the candidates; each keeps its best fused score and the sub-questions it covers.
  3. Rerank the top `rerank_top_n` with the cross-encoder against the main question.
  4. Follow title links: documents named in the best passages become candidates too
     (retrieval/links.py), scored with their parent's fused score and the cross-encoder.
  5. Select `final_k` chunks: plain top-k, or coverage-aware selection.

Every stage can be switched off in config, which is how the evaluation
compares dense vs BM25 vs hybrid, with and without reranking and coverage.
"""

import time
from dataclasses import dataclass, field

from qdrant_client import QdrantClient, models

from crosscheck.config import RetrievalConfig
from crosscheck.index.embeddings import DenseEmbedder
from crosscheck.index.qdrant_store import (
    DENSE,
    SPARSE,
    check_embedding_model,
    chunks_collection,
)
from crosscheck.index.sparse import SparseEncoder
from crosscheck.retrieval.candidate import Candidate
from crosscheck.retrieval.fusion import reciprocal_rank_fusion, weighted_fusion
from crosscheck.retrieval.links import TitleIndex
from crosscheck.retrieval.ranking import relevance, select_top_k, select_with_coverage
from crosscheck.retrieval.rerank import Reranker
from crosscheck.tracing import retrieval_attributes, stage_span, tracer


@dataclass
class RetrievalResult:
    chunks: list[Candidate]
    stopped_early: bool
    n_candidates: int
    timings_ms: dict[str, float] = field(default_factory=dict)


class HybridRetriever:
    def __init__(
        self,
        client: QdrantClient,
        index_name: str,
        cfg: RetrievalConfig,
        dense: DenseEmbedder,
        sparse: SparseEncoder,
        reranker: Reranker | None,
    ):
        if cfg.rerank and reranker is None:
            raise ValueError("Config enables reranking but no reranker was given")
        self.client = client
        self.collection = chunks_collection(index_name)
        check_embedding_model(client, self.collection, dense.model, dense.dimensions)
        self.cfg = cfg
        self.dense = dense
        self.sparse = sparse
        self.reranker = reranker
        self.titles = TitleIndex(client, index_name) if cfg.links.enabled else None

    def search(self, query: str, subqueries: list[str] | None = None) -> RetrievalResult:
        with tracer.start_as_current_span("retrieval") as span:
            result = self._search(query, subqueries or [])
            span.set_attributes(retrieval_attributes(query, subqueries or [], result.chunks))
            return result

    def _search(self, query: str, subqueries: list[str]) -> RetrievalResult:
        cfg = self.cfg
        timings: dict[str, float] = {}
        clock, clock_ns = time.perf_counter(), time.time_ns()

        def lap(name: str) -> None:
            """Time the stage that just ended, and record it as a span."""
            nonlocal clock, clock_ns
            now, now_ns = time.perf_counter(), time.time_ns()
            timings[name] = round((now - clock) * 1000, 1)
            stage_span(name, clock_ns, now_ns)
            clock, clock_ns = now, now_ns

        queries = [query, *subqueries]
        vectors = (
            self.dense.embed_queries(queries) if cfg.mode != "sparse" else [None] * len(queries)
        )
        lap("embed")

        pool: dict[str, Candidate] = {}
        for q_num, (q, vector) in enumerate(zip(queries, vectors, strict=True)):
            for rank, (chunk_id, fused, payload) in enumerate(self._search_one(q, vector)):
                c = pool.get(chunk_id)
                if c is None:
                    c = pool[chunk_id] = Candidate(
                        chunk_id, payload["doc_id"], payload["title"], payload["text"], payload
                    )
                c.fused = max(c.fused, fused)
                if q_num > 0 and rank < cfg.coverage.covers_top_n:
                    c.covers.add(q_num)
        lap("search")

        candidates = sorted(pool.values(), key=lambda c: c.fused, reverse=True)
        candidates = candidates[: cfg.rerank_top_n]
        best = candidates[0].fused if candidates else 1.0
        for c in candidates:
            c.fused_norm = c.fused / best

        if cfg.rerank and candidates:
            self._rerank(query, candidates)
        lap("rerank")

        if self.titles is not None and candidates:
            candidates += self._follow_links(query, vectors[0], candidates)
        lap("links")

        if cfg.selection == "coverage":
            self._attach_vectors(candidates)
            selection = select_with_coverage(candidates, cfg.final_k, cfg.coverage)
        else:
            selection = select_top_k(candidates, cfg.final_k, cfg.coverage)
        lap("select")

        return RetrievalResult(selection.chunks, selection.stopped_early, len(pool), timings)

    def _search_one(self, query: str, vector: list[float] | None):
        """Fused hits for one query: [(chunk_id, fused score, payload), ...], best first."""
        n = self.cfg.candidates_per_list
        lists = []
        if self.cfg.mode in ("dense", "hybrid"):
            lists.append(self._query(vector, DENSE, n))
        if self.cfg.mode in ("sparse", "hybrid"):
            lists.append(self._query(self.sparse.embed_query(query), SPARSE, n))

        payloads = {str(p.id): p.payload for hits in lists for p in hits}
        if self.cfg.fusion == "rrf":
            fused = reciprocal_rank_fusion(
                [[str(p.id) for p in hits] for hits in lists], self.cfg.rrf_k
            )
        else:
            weights = (
                [self.cfg.dense_weight, 1 - self.cfg.dense_weight] if len(lists) == 2 else [1.0]
            )
            fused = weighted_fusion([{str(p.id): p.score for p in hits} for hits in lists], weights)
        return [(chunk_id, score, payloads[chunk_id]) for chunk_id, score in fused[:n]]

    def _rerank(self, query: str, candidates: list[Candidate]) -> None:
        texts = [f"{c.title}\n{c.text}" for c in candidates]  # same format as indexing
        for c, s in zip(candidates, self.reranker.score(query, texts), strict=True):
            c.ce = s

    def _follow_links(
        self, query: str, vector: list[float] | None, candidates: list[Candidate]
    ) -> list[Candidate]:
        """Documents named in the best `from_top_n` passages, as new candidates.

        A linked document's score is its parent's fused score x `decay`; one that is
        already a candidate keeps the higher of that and its own. Of the linked
        documents not yet among the candidates, the `max_linked` chunks most similar
        to the question (dense) are added and reranked. Returns the added candidates.
        """
        links = self.cfg.links
        best_first = sorted(candidates, key=lambda c: relevance(c, self.cfg.coverage), reverse=True)
        parents = best_first[: links.from_top_n]
        mentions = self.titles.mentioned_in([p.text for p in parents])
        parent_of: dict[str, Candidate] = {}  # linked doc_id -> the best passage naming it
        for parent, doc_ids in zip(parents, mentions, strict=True):
            for doc_id in doc_ids:
                if doc_id != parent.doc_id:
                    parent_of.setdefault(doc_id, parent)

        for c in candidates:
            parent = parent_of.get(c.doc_id)
            if parent is not None and parent.fused_norm * links.decay > c.fused_norm:
                c.fused_norm, c.via = parent.fused_norm * links.decay, parent.title

        known_docs = {c.doc_id for c in candidates}
        new_docs = [d for d in parent_of if d not in known_docs]
        if not new_docs or links.max_linked <= 0:
            return []
        only_linked = models.Filter(
            must=[models.FieldCondition(key="doc_id", match=models.MatchAny(any=new_docs))]
        )
        if vector is not None:
            hits = self.client.query_points(
                self.collection,
                query=vector,
                using=DENSE,
                query_filter=only_linked,
                limit=links.max_linked,
                with_payload=True,
            ).points
        else:  # BM25-only mode: a linked chunk sharing no word with the question has no score
            hits, _ = self.client.scroll(
                self.collection, scroll_filter=only_linked, limit=links.max_linked
            )

        added = []
        for p in hits:
            parent = parent_of[p.payload["doc_id"]]
            c = Candidate(
                str(p.id), p.payload["doc_id"], p.payload["title"], p.payload["text"], p.payload
            )
            c.via = parent.title
            c.fused = parent.fused * links.decay
            c.fused_norm = parent.fused_norm * links.decay
            added.append(c)
        if self.cfg.rerank and added:
            self._rerank(query, added)
        return added

    def _query(self, query, using: str, limit: int):
        return self.client.query_points(
            self.collection, query=query, using=using, limit=limit, with_payload=True
        ).points

    def _attach_vectors(self, candidates: list[Candidate]) -> None:
        """Fetch dense vectors for the redundancy penalty (BM25-only hits arrive without one)."""
        points = self.client.retrieve(
            self.collection, [c.chunk_id for c in candidates], with_vectors=[DENSE]
        )
        by_id = {str(p.id): p.vector[DENSE] for p in points}
        for c in candidates:
            c.vector = by_id[c.chunk_id]
