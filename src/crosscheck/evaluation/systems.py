"""Wire up the baseline or the agent against a local Qdrant index (evaluation scripts)."""

from qdrant_client import QdrantClient

from crosscheck.agent.graph import InvestigationAgent
from crosscheck.agent.nodes import Deps
from crosscheck.config import RetrievalConfig, load_config, load_secrets, with_overrides
from crosscheck.index.embeddings import make_openai_embedder
from crosscheck.index.sparse import BM25Encoder
from crosscheck.llm.gateway import make_gateway
from crosscheck.rag.baseline import BaselineRAG
from crosscheck.retrieval.local_models import load_local_models
from crosscheck.retrieval.rerank import CrossEncoderReranker
from crosscheck.retrieval.search import HybridRetriever

NO_RERANK = {"rerank": False, "selection": "topk"}
NO_LINKS = {"links": {"enabled": False}}


def retrieval_config(base: RetrievalConfig, no_rerank: bool, no_links: bool) -> RetrievalConfig:
    """The configured retrieval, optionally without the reranker or without title links."""
    return with_overrides(base, (NO_RERANK if no_rerank else {}) | (NO_LINKS if no_links else {}))


def make_parts(
    generator: str,
    index: str,
    qdrant_url: str = "http://localhost:6333",
    no_rerank: bool = False,
    no_links: bool = False,
):
    """(gateway, retriever, judge_gateway, llm_config) for one generator setting.

    generator "gemini" uses the configured roles; any key of llm.comparison_generators
    ("nano", "mini") runs the planner, answer and grader roles on that model instead
    (the LLM comparison). The judge always uses the configured judge model.
    no_rerank=True drops the cross-encoder and coverage selection (hybrid fusion, top-k);
    no_links=True turns title links off (retrieval as before they existed).
    """
    cfg, secrets = load_config(), load_secrets()
    llm_cfg = cfg.llm
    if generator != "gemini":
        spec = cfg.llm.comparison_generators[generator]
        llm_cfg = cfg.llm.model_copy(update={"planner": spec, "answer": spec, "grader": spec})
    retrieval = retrieval_config(cfg.retrieval, no_rerank, no_links)
    local = load_local_models(
        cfg.local_models.model_copy(update={"threads": None}), with_reranker=retrieval.rerank
    )
    reranker = (
        CrossEncoderReranker(local.reranker, cfg.local_models.rerank_batch_size)
        if local.reranker is not None
        else None
    )
    retriever = HybridRetriever(
        QdrantClient(url=qdrant_url, timeout=60), index, retrieval,
        make_openai_embedder(secrets, cfg.embeddings), BM25Encoder(local.sparse), reranker,
    )  # fmt: skip
    return make_gateway(llm_cfg, secrets), retriever, make_gateway(cfg.llm, secrets), llm_cfg


def make_system(name: str, gateway, retriever):
    cfg = load_config()
    if name == "baseline":
        return BaselineRAG(retriever, gateway, cfg.rag.min_relevance)
    return InvestigationAgent(Deps(gateway, retriever, cfg.agent, cfg.rag.min_relevance))
