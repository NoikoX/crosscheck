"""Service layer behind the REST API.

Validation lives here, once, so the HTTP layer stays thin. Errors carry the
HTTP status the API should return.
"""

from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import Protocol

from qdrant_client import QdrantClient

from crosscheck.config import AppConfig, AppSettings, Secrets
from crosscheck.index.qdrant_store import load_example_questions
from crosscheck.index.registry import DocumentIndex, IngestResult
from crosscheck.ingestion.loaders import EmptyDocumentError, UnsupportedFormatError, load_bytes
from crosscheck.rag.schemas import RAGAnswer, Step, final_answer
from crosscheck.tracing import setup_tracing, traced_question


class ServiceError(Exception):
    status_code = 400


class BadRequest(ServiceError):
    status_code = 400


class NotFound(ServiceError):
    status_code = 404


class TooLarge(ServiceError):
    status_code = 413


class QA(Protocol):
    def answer(self, question: str) -> RAGAnswer: ...

    def stream(self, question: str) -> Iterator[Step | RAGAnswer]: ...


MAX_QUESTION_CHARS = 500


@dataclass
class Services:
    qdrant: QdrantClient
    index: DocumentIndex
    systems: dict[str, QA]  # "agent", "baseline"
    settings: AppSettings
    extra_status: dict = field(default_factory=dict)

    def ask(self, question: str, mode: str) -> RAGAnswer:
        return final_answer(self.ask_stream(question, mode))

    def ask_stream(self, question: str, mode: str) -> Iterator[Step | RAGAnswer]:
        """The steps as they happen, ending with the answer, traced as one question.
        Checks the request first, so a bad one fails before anything is streamed."""
        question = self._checked(question, mode)
        return traced_question(self.systems[mode].stream(question), question, mode)

    def _checked(self, question: str, mode: str) -> str:
        question = (question or "").strip()
        if not 3 <= len(question) <= MAX_QUESTION_CHARS:
            raise BadRequest(f"Questions must be 3-{MAX_QUESTION_CHARS} characters long.")
        if mode not in self.systems:
            raise BadRequest(f"Unknown mode '{mode}'. Use one of: {', '.join(self.systems)}.")
        return question

    def upload(self, filename: str, data: bytes) -> IngestResult:
        max_bytes = int(self.settings.max_upload_mb * 1024 * 1024)
        if len(data) > max_bytes:
            raise TooLarge(f"File is larger than {self.settings.max_upload_mb} MB.")
        try:
            doc = load_bytes(filename, data)
        except (UnsupportedFormatError, EmptyDocumentError) as err:
            raise BadRequest(str(err)) from err
        return self.index.add(doc)

    def delete(self, doc_id: str) -> None:
        if not self.index.delete(doc_id):
            raise NotFound(f"No document {doc_id}.")

    def get_document(self, doc_id: str) -> dict:
        entry = self.index.get(doc_id)
        if entry is None:
            raise NotFound(f"No document {doc_id}.")
        return entry

    def example_questions(self) -> list[str]:
        """Questions stored with the index (scripts/quickstart.py); [] if none."""
        return load_example_questions(self.qdrant, self.settings.index_name)

    def list_documents(self, limit: int = 50, offset: str | None = None, uploads_only=False):
        return self.index.list_documents(
            limit=min(max(limit, 1), 200), offset=offset, uploads_only=uploads_only
        )

    def status(self) -> dict:
        from crosscheck.api.health import qdrant_is_reachable, rss_mb

        gateway = self.extra_status.get("gateway")
        usage = gateway.usage if gateway is not None else None
        return {
            "qdrant": "ok" if qdrant_is_reachable(self.qdrant) else "unreachable",
            "memory_mb": round(rss_mb()),
            "default_mode": self.settings.default_mode,
            "rerank": self.extra_status.get("rerank"),
            "tracing": bool(self.extra_status.get("tracing")),
            "llm_calls": usage.calls if usage else 0,
            "llm_cached_calls": usage.cached_calls if usage else 0,
            "llm_cost_usd": round(usage.cost_usd, 4) if usage else 0.0,
        }


def build_services(cfg: AppConfig, secrets: Secrets) -> Services:
    """Wiring: local Qdrant, OpenAI embeddings, local ONNX models, LLM gateway."""
    from crosscheck.agent.graph import InvestigationAgent
    from crosscheck.agent.nodes import Deps
    from crosscheck.index.embeddings import make_openai_embedder
    from crosscheck.index.qdrant_store import connect, ensure_collections
    from crosscheck.index.sparse import BM25Encoder
    from crosscheck.llm.gateway import make_gateway
    from crosscheck.rag.baseline import BaselineRAG
    from crosscheck.retrieval.local_models import load_local_models, warm_up
    from crosscheck.retrieval.rerank import CrossEncoderReranker
    from crosscheck.retrieval.search import HybridRetriever

    tracing = setup_tracing(secrets.phoenix_collector_endpoint)
    client = connect(secrets)
    embedder = make_openai_embedder(secrets, cfg.embeddings)
    local = load_local_models(cfg.local_models, with_reranker=cfg.retrieval.rerank)
    warm_up(local, batch_size=cfg.local_models.rerank_batch_size)
    sparse = BM25Encoder(local.sparse)
    name, strategy = cfg.app.index_name, cfg.index.chunking_strategy
    # Creates empty collections on a fresh Qdrant, so the app starts before data is loaded.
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
    reranker = (
        CrossEncoderReranker(local.reranker, cfg.local_models.rerank_batch_size)
        if local.reranker is not None
        else None
    )
    retriever = HybridRetriever(client, name, cfg.retrieval, embedder, sparse, reranker)
    if retriever.titles is not None:
        retriever.titles.refresh()  # read the titles now, not during the first question
    gateway = make_gateway(cfg.llm, secrets)
    systems = {
        "agent": InvestigationAgent(Deps(gateway, retriever, cfg.agent, cfg.rag.min_relevance)),
        "baseline": BaselineRAG(retriever, gateway, cfg.rag.min_relevance),
    }
    return Services(
        qdrant=client,
        index=index,
        systems=systems,
        settings=cfg.app,
        extra_status={"gateway": gateway, "rerank": cfg.retrieval.rerank, "tracing": tracing},
    )
