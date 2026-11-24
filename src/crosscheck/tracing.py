"""OpenTelemetry tracing, viewed in Arize Phoenix.

Off unless PHOENIX_COLLECTOR_ENDPOINT is set (docker compose sets it); without a
tracer provider every span below is a no-op. Spans use OpenInference attribute
names, so Phoenix shows inputs, outputs, retrieved passages and LLM tokens:

    question (CHAIN)                one per question: input, answer, status, mode
      agent.plan (CHAIN)            one per agent step, output = its trace entry
        llm.planner (LLM)           every gateway call: model, messages, tokens, cost,
                                    cache hit, attempts, fallback
      agent.retrieve (CHAIN)
        retrieval (RETRIEVER)       query, sub-queries, passages with scores
          embed, search, rerank, links, select   one per retrieval stage
"""

import json
from collections.abc import Callable, Iterator

from openinference.semconv.resource import ResourceAttributes
from openinference.semconv.trace import (
    DocumentAttributes,
    MessageAttributes,
    OpenInferenceSpanKindValues,
    SpanAttributes,
)
from opentelemetry import context, trace
from opentelemetry.trace import Status, StatusCode

from crosscheck.rag.schemas import RAGAnswer

PROJECT = "crosscheck"
KIND = SpanAttributes.OPENINFERENCE_SPAN_KIND
CHAIN = OpenInferenceSpanKindValues.CHAIN.value
RETRIEVER = OpenInferenceSpanKindValues.RETRIEVER.value
LLM = OpenInferenceSpanKindValues.LLM.value
INPUT = SpanAttributes.INPUT_VALUE
OUTPUT = SpanAttributes.OUTPUT_VALUE
PROVIDERS = {"gemini": "google", "openai": "openai"}  # OpenInference provider names

tracer = trace.get_tracer("crosscheck")


def make_provider(endpoint: str):
    """A tracer provider that sends spans to Phoenix's OTLP/HTTP endpoint in batches."""
    from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
    from opentelemetry.sdk.resources import Resource
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import BatchSpanProcessor

    resource = Resource({"service.name": PROJECT, ResourceAttributes.PROJECT_NAME: PROJECT})
    provider = TracerProvider(resource=resource)
    exporter = OTLPSpanExporter(endpoint=endpoint.rstrip("/") + "/v1/traces")
    provider.add_span_processor(BatchSpanProcessor(exporter))
    return provider


def setup_tracing(endpoint: str | None) -> bool:
    """Turn tracing on if a Phoenix endpoint is configured. Returns whether it is on."""
    if not endpoint:
        return False
    trace.set_tracer_provider(make_provider(endpoint))
    return True


def traced_question(events: Iterator, question: str, mode: str) -> Iterator:
    """Run a system's stream() under one root span for the question.

    The web server resumes the stream from different threads, so the root span is
    made current only while the stream computes its next event (attached and
    detached in the same thread), never across a yield.
    """
    span = tracer.start_span(
        "question", attributes={KIND: CHAIN, INPUT: question, "crosscheck.mode": mode}
    )
    ctx = trace.set_span_in_context(span)
    try:
        while True:
            token = context.attach(ctx)
            try:
                event = next(events)
            except StopIteration:
                return
            finally:
                context.detach(token)
            if isinstance(event, RAGAnswer):  # always the last event
                span.set_attributes({OUTPUT: event.answer, "crosscheck.status": event.status})
            yield event
    except Exception as err:
        span.record_exception(err)
        span.set_status(Status(StatusCode.ERROR, str(err)))
        raise
    finally:
        span.end()


def traced_node(name: str, node: Callable[[dict], dict]) -> Callable[[dict], dict]:
    """An agent node wrapped in a span; its output is the trace entry it appends."""

    def run(state: dict) -> dict:
        with tracer.start_as_current_span(f"agent.{name}", attributes={KIND: CHAIN}) as span:
            update = node(state)
            span.set_attribute(OUTPUT, json.dumps(update["trace"][-1], default=str))
            return update

    return run


STAGE_KINDS = {
    "embed": OpenInferenceSpanKindValues.EMBEDDING.value,
    "rerank": OpenInferenceSpanKindValues.RERANKER.value,
}


def stage_span(name: str, start_ns: int, end_ns: int) -> None:
    """A finished child span for a stage that was timed already (retrieval stages)."""
    kind = STAGE_KINDS.get(name, CHAIN)
    tracer.start_span(name, start_time=start_ns, attributes={KIND: kind}).end(end_time=end_ns)


def retrieval_attributes(query: str, subqueries: list[str], chunks) -> dict:
    """Retriever span attributes: the query and every returned passage with its score."""
    attrs = {KIND: RETRIEVER, INPUT: query, "crosscheck.subqueries": subqueries}
    for i, c in enumerate(chunks):
        prefix = f"{SpanAttributes.RETRIEVAL_DOCUMENTS}.{i}."
        meta = {"title": c.title, "doc_id": c.doc_id, "ce": c.ce, "fused": c.fused_norm,
                "via": c.via, **c.components}  # fmt: skip
        attrs |= {
            prefix + DocumentAttributes.DOCUMENT_ID: c.chunk_id,
            prefix + DocumentAttributes.DOCUMENT_CONTENT: f"{c.title}\n{c.text}",
            prefix + DocumentAttributes.DOCUMENT_SCORE: c.score,
            prefix + DocumentAttributes.DOCUMENT_METADATA: json.dumps(meta),
        }
    return attrs


def llm_input_attributes(role: str, messages: list[dict]) -> dict:
    attrs = {KIND: LLM, "crosscheck.role": role}
    for i, m in enumerate(messages):
        prefix = f"{SpanAttributes.LLM_INPUT_MESSAGES}.{i}."
        attrs[prefix + MessageAttributes.MESSAGE_ROLE] = m["role"]
        attrs[prefix + MessageAttributes.MESSAGE_CONTENT] = m["content"]
    attrs[INPUT] = messages[-1]["content"]
    return attrs


def llm_result_attributes(r, output: str) -> dict:
    """r: the gateway's LLMResult."""
    prefix = f"{SpanAttributes.LLM_OUTPUT_MESSAGES}.0."
    return {
        SpanAttributes.LLM_MODEL_NAME: r.model,
        SpanAttributes.LLM_PROVIDER: PROVIDERS.get(r.provider, r.provider),
        SpanAttributes.LLM_TOKEN_COUNT_PROMPT: r.input_tokens,
        SpanAttributes.LLM_TOKEN_COUNT_COMPLETION: r.output_tokens,
        SpanAttributes.LLM_TOKEN_COUNT_TOTAL: r.input_tokens + r.output_tokens,
        SpanAttributes.LLM_COST_TOTAL: r.cost_usd or 0.0,
        prefix + MessageAttributes.MESSAGE_ROLE: "assistant",
        prefix + MessageAttributes.MESSAGE_CONTENT: output,
        OUTPUT: output,
        "crosscheck.cached": r.cached,
        "crosscheck.attempts": r.attempts,
        "crosscheck.fell_back": r.fell_back,
    }
