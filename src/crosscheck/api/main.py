"""FastAPI application: REST API under /api, the web page at /, health checks.

Production entry point:
    uvicorn crosscheck.api.main:build_app --factory

The page (ui/static/index.html) is plain HTML + JavaScript calling the REST API.
It replaced Gradio in M12: Gradio cost ~55 MB on a 512 MB host that ran out of memory.
"""

import json
import logging
from collections.abc import Iterator
from pathlib import Path

from fastapi import FastAPI, File, Request, Response, UploadFile
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse

from crosscheck.api.health import peak_rss_mb, qdrant_is_reachable, rss_mb
from crosscheck.api.schemas import AnswerOut, AskIn, DocumentPage, UploadOut
from crosscheck.api.services import ServiceError, Services, build_services
from crosscheck.config import load_config, load_secrets
from crosscheck.rag.schemas import RAGAnswer, Step

INDEX_HTML = Path(__file__).resolve().parents[1] / "ui" / "static" / "index.html"
logger = logging.getLogger(__name__)


def sse(event: str, data: dict) -> str:
    """One server-sent event. json.dumps escapes newlines, so data stays on one line."""
    return f"event: {event}\ndata: {json.dumps(data)}\n\n"


def sse_events(events: Iterator[Step | RAGAnswer]) -> Iterator[str]:
    try:
        for e in events:
            if isinstance(e, Step):
                yield sse("step", {"step": e.name, "phase": e.phase, "detail": e.detail})
            else:
                yield sse("answer", AnswerOut.from_answer(e).model_dump())
    except Exception:  # the 200 status is already sent, so report the failure as an event
        logger.exception("Answering failed while streaming")
        yield sse("error", {"detail": "Something went wrong while answering. Please try again."})


def create_app(services: Services) -> FastAPI:
    """Build the app from already-created services (tests pass fakes)."""
    app = FastAPI(
        title="Crosscheck",
        description="Multi-hop question answering over documents, with citations.",
        # FastAPI traces every HTTP request once a tracer provider exists, including the
        # health check every 10 s. Each question is traced by our own spans (tracing.py).
        telemetry={"tracing": False, "operation_spans": False},
    )
    app.state.services = services

    @app.exception_handler(ServiceError)
    def service_error(request: Request, err: ServiceError) -> JSONResponse:
        return JSONResponse(status_code=err.status_code, content={"detail": str(err)})

    @app.get("/health")
    def health() -> dict:
        """Liveness: cheap, no external calls."""
        current = rss_mb()
        return {
            "status": "ok",
            "rss_mb": round(current, 1),
            "peak_rss_mb": round(max(peak_rss_mb(), current), 1),
        }

    @app.get("/health/deep")
    def health_deep(response: Response) -> dict:
        """Readiness: runs a real Qdrant call."""
        ok = qdrant_is_reachable(services.qdrant)
        if not ok:
            response.status_code = 503
        return {"status": "ok" if ok else "degraded", "qdrant": "ok" if ok else "unreachable"}

    @app.post("/api/ask", response_model=AnswerOut)
    def ask(body: AskIn) -> AnswerOut:
        mode = body.mode or services.settings.default_mode
        return AnswerOut.from_answer(services.ask(body.question, mode))

    @app.post("/api/ask/stream")
    def ask_stream(body: AskIn) -> StreamingResponse:
        """Server-sent events: `step` when a step starts or finishes, then `answer` (the
        same body as /api/ask). A failure after streaming has begun arrives as `error`."""
        mode = body.mode or services.settings.default_mode
        events = services.ask_stream(body.question, mode)
        return StreamingResponse(
            sse_events(events),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    @app.get("/api/examples")
    def examples() -> dict:
        """Example questions stored with the index; empty if it has none."""
        return {"questions": services.example_questions()}

    @app.get("/api/documents", response_model=DocumentPage)
    def list_documents(
        limit: int = 50, offset: str | None = None, uploaded: bool = False
    ) -> DocumentPage:
        """uploaded=true lists only uploaded files, not the corpus."""
        docs, next_offset = services.list_documents(limit, offset, uploads_only=uploaded)
        return DocumentPage(documents=docs, next_offset=str(next_offset) if next_offset else None)

    @app.get("/api/documents/{doc_id}")
    def get_document(doc_id: str) -> dict:
        return services.get_document(doc_id)

    @app.post("/api/documents", response_model=UploadOut)
    async def upload(file: UploadFile = File(...)) -> UploadOut:  # noqa: B008
        data = await file.read()
        r = services.upload(file.filename or "upload", data)
        return UploadOut(
            doc_id=r.doc_id,
            status=r.status,
            n_chunks=r.n_chunks,
            n_near_duplicates=r.n_near_duplicates,
            n_possible_conflicts=r.n_possible_conflicts,
            duplicate_of=r.duplicate_of,
        )

    @app.delete("/api/documents/{doc_id}", status_code=204)
    def delete(doc_id: str) -> Response:
        services.delete(doc_id)
        return Response(status_code=204)

    @app.get("/api/status")
    def status() -> dict:
        return services.status()

    @app.get("/", include_in_schema=False)
    def page() -> FileResponse:
        return FileResponse(INDEX_HTML, media_type="text/html")

    return app


def build_app() -> FastAPI:
    return create_app(build_services(load_config(), load_secrets()))
