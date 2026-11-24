import json

import pytest
from fastapi.testclient import TestClient
from qdrant_client import QdrantClient

from crosscheck.api.main import create_app
from crosscheck.api.services import Services
from crosscheck.config import load_config
from crosscheck.index.qdrant_store import (
    check_embedding_model,
    ensure_collections,
    save_example_questions,
)
from crosscheck.index.registry import DocumentIndex
from crosscheck.ingestion.documents import Document, Section
from crosscheck.rag.schemas import Citation, RAGAnswer, Step
from tests.fakes import FakeSparse, HashEmbedder

CFG = load_config()
SOURCE = Citation("S1", "c1", "hp_1", "John Doman", "John Doman played Rawls in The Wire.",
                  via="Emmett's Mark")  # fmt: skip
CONFLICT = {"subject": "john doman", "attribute": "born",
            "values": {"1945": ["S1"], "1946": ["S2"]}}  # fmt: skip


class FixedQA:
    def __init__(self):
        self.questions = []

    def stream(self, question):
        yield Step("retrieve", "start")
        yield Step("retrieve", "done", {"found": ["John Doman"], "ms": 1.0})
        yield self.answer(question)

    def answer(self, question):
        self.questions.append(question)
        return RAGAnswer(
            question,
            "answered",
            "John Doman",
            claims=[{"text": "John Doman was in The Wire.", "sources": ["S1"]}],
            citations=[SOURCE],
            retrieved=[SOURCE],
            usage={"llm_calls": 5, "llm_call_log": [{"big": "x"}], "hops": 2},
            conflicts=[CONFLICT],
        )


class UnreachableQdrant:
    def get_collections(self):
        raise ConnectionError("cluster paused")


def make_services(qdrant=None):
    client = QdrantClient(":memory:")
    embedder = HashEmbedder()
    ensure_collections(client, "paragraph", embedder.model, embedder.dimensions)
    index = DocumentIndex(client, "paragraph", CFG.chunking, embedder, FakeSparse(), 0.95)
    index.add_many(
        [
            Document(
                "hp_1",
                "John Doman",
                "hotpotqa",
                "hotpotqa",
                [Section("John Doman played Rawls.")],
                sentences=["x"],
            )
        ]
    )
    return Services(
        qdrant=qdrant or client,
        index=index,
        systems={"agent": FixedQA(), "baseline": FixedQA()},
        settings=CFG.app.model_copy(update={"max_upload_mb": 0.001}),  # about 1 KB
    )


@pytest.fixture
def services():
    return make_services()


@pytest.fixture
def client(services):
    return TestClient(create_app(services))


# ---- health -----------------------------------------------------------------


def test_health_reports_memory(client):
    body = client.get("/health").json()
    assert body["status"] == "ok" and body["peak_rss_mb"] >= body["rss_mb"] > 0


def test_deep_health_ok_and_503_when_qdrant_down(client):
    assert client.get("/health/deep").json()["qdrant"] == "ok"
    down = TestClient(create_app(make_services(qdrant=UnreachableQdrant())))
    resp = down.get("/health/deep")
    assert resp.status_code == 503 and resp.json()["qdrant"] == "unreachable"


def test_web_page_is_served_and_never_renders_server_text_as_html(client):
    resp = client.get("/")
    assert resp.status_code == 200 and "text/html" in resp.headers["content-type"]
    page = resp.text
    assert "/api/ask" in page and "/api/documents" in page and "/api/status" in page
    # Document text is untrusted (anyone can upload): the page must insert it as text only.
    script = page.split("<script>")[1]
    assert ".innerHTML" not in script and "insertAdjacentHTML" not in script


def test_status_endpoint(client):
    body = client.get("/api/status").json()
    assert body["qdrant"] == "ok" and body["memory_mb"] > 0
    assert body["default_mode"] == CFG.app.default_mode


# ---- ask ----------------------------------------------------------------------


def test_ask_returns_answer_with_sources_and_default_mode(client, services):
    body = client.post("/api/ask", json={"question": "Who played Rawls?"}).json()
    assert body["status"] == "answered" and body["answer"] == "John Doman"
    assert body["citations"][0]["title"] == "John Doman"
    assert body["citations"][0]["via"] == "Emmett's Mark"  # found through a title link
    assert body["conflicts"] == [CONFLICT]
    assert "llm_call_log" not in body["usage"] and body["usage"]["hops"] == 2
    assert services.systems[CFG.app.default_mode].questions == ["Who played Rawls?"]


def test_example_questions_come_from_the_index(client, services):
    assert client.get("/api/examples").json() == {"questions": []}
    save_example_questions(services.qdrant, CFG.app.index_name, ["Who played Rawls?"])
    assert client.get("/api/examples").json() == {"questions": ["Who played Rawls?"]}
    # Saving examples keeps the index's embedding-model record (searches check it).
    embedder = HashEmbedder()
    check_embedding_model(services.qdrant, "chunks_paragraph", embedder.model, embedder.dimensions)


def test_ask_baseline_mode(client, services):
    client.post("/api/ask", json={"question": "Who played Rawls?", "mode": "baseline"})
    assert services.systems["baseline"].questions == ["Who played Rawls?"]


@pytest.mark.parametrize(
    "body",
    [{"question": "hi"}, {"question": "x" * 501}, {"question": "valid question", "mode": "magic"}],
)
def test_invalid_questions_are_rejected(client, body):
    assert client.post("/api/ask", json=body).status_code == 422


def events(resp) -> list[tuple[str, dict]]:
    """Parse a server-sent event stream into (event, data) pairs."""
    out = []
    for frame in resp.text.strip().split("\n\n"):
        lines = dict(line.split(": ", 1) for line in frame.splitlines())
        out.append((lines["event"], json.loads(lines["data"])))
    return out


def test_stream_sends_steps_then_the_answer(client, services):
    resp = client.post("/api/ask/stream", json={"question": "Who played Rawls?"})
    assert resp.status_code == 200 and resp.headers["content-type"].startswith("text/event-stream")
    got = events(resp)
    assert [e for e, _ in got] == ["step", "step", "answer"]
    assert got[1][1] == {"step": "retrieve", "phase": "done",
                         "detail": {"found": ["John Doman"], "ms": 1.0}}  # fmt: skip
    answer = got[2][1]
    assert answer["answer"] == "John Doman" and "llm_call_log" not in answer["usage"]
    assert services.systems[CFG.app.default_mode].questions == ["Who played Rawls?"]


def test_bad_stream_request_fails_before_streaming(client):
    resp = client.post("/api/ask/stream", json={"question": "     "})  # blank after strip
    assert resp.status_code == 400 and "3-500 characters" in resp.json()["detail"]


def test_failure_while_streaming_arrives_as_an_error_event(services):
    class Broken(FixedQA):
        def stream(self, question):
            yield Step("plan", "start")
            raise RuntimeError("boom")

    services.systems["agent"] = Broken()
    resp = TestClient(create_app(services)).post(
        "/api/ask/stream", json={"question": "Who played Rawls?", "mode": "agent"}
    )
    got = events(resp)
    assert [e for e, _ in got] == ["step", "error"]
    assert "boom" not in got[1][1]["detail"]  # internal errors are logged, not shown


def test_stream_runs_the_real_langgraph_agent():
    from tests.unit.test_agent import QUESTION, ScriptedGateway, agent, script

    services = make_services()
    services.systems["agent"] = agent(ScriptedGateway(script()))[0]
    resp = TestClient(create_app(services)).post(
        "/api/ask/stream", json={"question": QUESTION, "mode": "agent"}
    )
    got = events(resp)
    steps = [(d["step"], d["phase"]) for e, d in got if e == "step"]
    assert steps[:2] == [("plan", "start"), ("plan", "done")] and len(steps) == 14
    assert got[-1][0] == "answer" and got[-1][1]["answer"] == "German-American"


# ---- documents --------------------------------------------------------------------


def upload(client, name="notes.txt", data=b"The outage began on 12 March."):
    return client.post("/api/documents", files={"file": (name, data)})


def test_uploaded_filter_hides_the_corpus(client):
    upload(client)
    everything = client.get("/api/documents").json()["documents"]
    uploads = client.get("/api/documents?uploaded=true").json()["documents"]
    assert {d["doc_id"][:3] for d in everything} == {"hp_", "up_"}
    assert [d["doc_id"][:3] for d in uploads] == ["up_"]


def test_upload_update_and_duplicate(client):
    first = upload(client).json()
    assert first["status"] == "added" and first["doc_id"].startswith("up_")
    assert upload(client).json()["status"] == "unchanged"
    assert upload(client, data=b"The outage began on 14 March.").json()["status"] == "updated"


@pytest.mark.parametrize(
    "name, data, code",
    [
        ("tool.exe", b"MZ", 400),
        ("empty.txt", b"   ", 400),
        ("big.txt", b"x" * 5000, 413),
    ],
)
def test_bad_uploads(client, name, data, code):
    resp = upload(client, name, data)
    assert resp.status_code == code and resp.json()["detail"]


def test_list_and_get_documents(client):
    upload(client)
    docs = client.get("/api/documents").json()["documents"]
    assert {d["doc_id"][:3] for d in docs} == {"hp_", "up_"}
    assert client.get("/api/documents/hp_1").json()["title"] == "John Doman"
    assert client.get("/api/documents/hp_missing").status_code == 404


def test_delete_uploads_and_corpus_documents(client):
    doc_id = upload(client).json()["doc_id"]
    assert client.delete(f"/api/documents/{doc_id}").status_code == 204
    assert client.delete("/api/documents/hp_1").status_code == 204
    assert client.delete("/api/documents/hp_1").status_code == 404
