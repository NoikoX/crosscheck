"""Spans for a question, its agent steps, its searches and its LLM calls (in-memory exporter)."""

from concurrent.futures import ThreadPoolExecutor

import pytest
from opentelemetry import trace
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace import StatusCode

from crosscheck.rag.schemas import RAGAnswer, Step
from crosscheck.tracing import make_provider, setup_tracing, traced_question, tracer

EXPORTER = InMemorySpanExporter()
_provider = TracerProvider()
_provider.add_span_processor(SimpleSpanProcessor(EXPORTER))
trace.set_tracer_provider(_provider)  # once per test process; other tests just add spans


@pytest.fixture
def spans():
    EXPORTER.clear()

    def finished() -> dict:
        return {s.name: s for s in EXPORTER.get_finished_spans()}

    return finished


def parent_name(span, by_name: dict) -> str | None:
    by_id = {s.context.span_id: name for name, s in by_name.items()}
    return by_id.get(span.parent.span_id) if span.parent else None


def stream_with_work(question):
    yield Step("retrieve", "start")
    with tracer.start_as_current_span("work"):
        pass
    yield Step("retrieve", "done", {"ms": 1.0})
    yield RAGAnswer(question, "answered", "John Doman")


def test_question_span_covers_the_stream_across_threads(spans):
    events = traced_question(stream_with_work("Who?"), "Who?", "baseline")
    pool = ThreadPoolExecutor(3)  # the web server resumes the stream from several threads
    got = []
    while True:
        try:
            got.append(pool.submit(next, events).result())
        except StopIteration:
            break
    assert [type(e).__name__ for e in got] == ["Step", "Step", "RAGAnswer"]
    done = spans()
    root = done["question"]
    assert root.attributes["input.value"] == "Who?"
    assert root.attributes["output.value"] == "John Doman"
    assert root.attributes["crosscheck.status"] == "answered"
    assert root.attributes["crosscheck.mode"] == "baseline"
    assert root.attributes["openinference.span.kind"] == "CHAIN"
    assert parent_name(done["work"], done) == "question"


def test_failed_stream_marks_the_question_span_as_an_error(spans):
    def broken(question):
        yield Step("plan", "start")
        raise RuntimeError("boom")

    with pytest.raises(RuntimeError):
        list(traced_question(broken("q"), "q", "agent"))
    assert spans()["question"].status.status_code == StatusCode.ERROR


def test_closing_the_stream_early_still_ends_the_span(spans):
    events = traced_question(stream_with_work("q"), "q", "agent")
    next(events)
    events.close()  # e.g. the browser disconnected
    assert "question" in spans()


def test_agent_steps_are_spans_under_the_question(spans):
    from tests.unit.test_agent import QUESTION, ScriptedGateway, agent, script

    list(traced_question(agent(ScriptedGateway(script()))[0].stream(QUESTION), QUESTION, "agent"))
    done = spans()
    for step in ["plan", "retrieve", "grade", "extract", "answer"]:
        assert parent_name(done[f"agent.{step}"], done) == "question"
    assert '"type": "bridge"' in done["agent.plan"].attributes["output.value"]


def test_retrieval_span_lists_passages_and_times_each_stage(spans):
    from tests.unit.test_search import build_index, retriever

    result = retriever(build_index(), final_k=2).search("HBO series The Wire", ["Rawls"])
    done = spans()
    span = done["retrieval"]
    attrs = span.attributes
    assert attrs["openinference.span.kind"] == "RETRIEVER"
    assert attrs["input.value"] == "HBO series The Wire"
    assert list(attrs["crosscheck.subqueries"]) == ["Rawls"]
    for i, c in enumerate(result.chunks):
        assert attrs[f"retrieval.documents.{i}.document.id"] == c.chunk_id
        assert attrs[f"retrieval.documents.{i}.document.content"].startswith(c.title)
    for stage in ["embed", "search", "rerank", "links", "select"]:
        assert parent_name(done[stage], done) == "retrieval"
    kinds = {s: done[s].attributes["openinference.span.kind"] for s in ["embed", "rerank", "links"]}
    assert kinds == {"embed": "EMBEDDING", "rerank": "RERANKER", "links": "CHAIN"}


def test_llm_span_records_model_tokens_and_the_fallback(spans):
    from tests.unit.test_gateway import FALLBACK, MESSAGES, PRIMARY, make_gateway, ok

    quota = Exception("429 RESOURCE_EXHAUSTED: GenerateRequestsPerDayPerProjectPerModel")
    gateway, _ = make_gateway({PRIMARY: [quota], FALLBACK: [ok("from fallback")]})
    gateway.invoke("answer", MESSAGES)
    span = spans()["llm.answer"]
    attrs = span.attributes
    assert attrs["openinference.span.kind"] == "LLM"
    assert attrs["llm.model_name"] == FALLBACK and attrs["crosscheck.fell_back"] is True
    assert attrs["llm.token_count.prompt"] == 1000 and attrs["llm.token_count.total"] == 1100
    assert attrs["llm.input_messages.0.message.content"] == MESSAGES[0]["content"]
    assert attrs["output.value"] == "from fallback"
    assert [e.name for e in span.events] == ["model failed"]


def test_http_requests_are_not_traces_but_questions_are(spans):
    from fastapi.testclient import TestClient

    from crosscheck.api.main import create_app
    from tests.unit.test_api import make_services

    client = TestClient(create_app(make_services()))
    client.get("/health")
    client.post("/api/ask", json={"question": "Who played Rawls?"})
    assert set(spans()) == {"question"}  # no "GET /health" or "POST /api/ask" spans


def test_tracing_is_off_without_an_endpoint():
    assert setup_tracing(None) is False and setup_tracing("") is False
    provider = make_provider("http://phoenix:6006/")
    assert provider.resource.attributes["openinference.project.name"] == "crosscheck"
    provider.shutdown()
