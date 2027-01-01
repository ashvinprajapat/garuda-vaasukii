import json
import queue
import threading
import time
from collections import defaultdict, deque
from datetime import datetime
from pathlib import Path

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from backend.agents.extraction_agent import extract_webpage
from backend.agents.planner import create_research_plan
from backend.agents.query_agent import understand_query
from backend.agents.search_agent import search_web
from backend.agents.verification_agent import verify_claim
from backend.orchestrator import run_research
from backend.schemas.models import (
    ExtractionRequest,
    PlanRequest,
    ResearchRequest,
    VerifyRequest,
)
from backend.services.config import get_settings
from backend.services.llm_service import get_llm_status
from backend.sources.registry import ALL_CONNECTORS

PROJECT_ROOT = Path(__file__).resolve().parent.parent
FRONTEND_DIR = PROJECT_ROOT / "frontend"

settings = get_settings()

app = FastAPI(
    title="GARUDA",
    description="Agentic Academic Research and Verification System (Team Vaasukii — GENISYS '27)",
    version="2.1.0",
)

# Restrict CORS to configured origins + Vercel deployments (no wildcard '*').
app.add_middleware(
    CORSMiddleware,
    allow_origins=list(settings.allowed_origins),
    allow_origin_regex=r"^https://[a-zA-Z0-9-]+\.vercel\.app$",
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Content-Type", "Accept"],
)

# ==================== PUBLIC DEMO RATE LIMITER & CONCURRENCY ====================
_rate_lock = threading.Lock()
_rate_buckets: dict[str, deque[float]] = defaultdict(deque)
_research_semaphore = threading.BoundedSemaphore(value=settings.max_concurrent_research)


def _client_ip(request: Request) -> str:
    forwarded = request.headers.get("x-forwarded-for", "").strip()
    if forwarded:
        return forwarded.split(",")[0].strip()
    return request.client.host if request.client else "unknown"


def _check_rate_limit(request: Request, bucket: str = "research", limit_override: int | None = None) -> None:
    cfg = get_settings()
    limit = limit_override if limit_override is not None else cfg.rate_limit_per_minute
    key = f"{bucket}:{_client_ip(request)}"
    now = time.monotonic()
    window = 60.0
    with _rate_lock:
        q = _rate_buckets[key]
        while q and now - q[0] > window:
            q.popleft()
        if len(q) >= limit:
            raise HTTPException(
                status_code=429,
                detail="Rate limit reached for this public demo. Please wait a minute and try again.",
            )
        q.append(now)


@app.middleware("http")
async def add_security_headers(request: Request, call_next):
    response = await call_next(request)
    response.headers.setdefault("X-Content-Type-Options", "nosniff")
    response.headers.setdefault("X-Frame-Options", "DENY")
    response.headers.setdefault("Referrer-Policy", "strict-origin-when-cross-origin")
    return response


if FRONTEND_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")


def _academic_connectors_info() -> list[dict[str, str]]:
    return [
        {
            "id": conn.provider_name,
            "name": conn.display_name,
            "base_url": conn.base_url,
            "status": "enabled",
        }
        for conn in ALL_CONNECTORS.values()
    ]


@app.get("/")
def serve_home():
    index_file = FRONTEND_DIR / "index.html"
    if index_file.exists():
        return FileResponse(str(index_file))
    return {
        "project": "GARUDA",
        "message": "Welcome to GARUDA AI",
        "status": "Running",
        "version": "2.1.0",
    }


@app.get("/api")
def api_info():
    return {
        "project": "GARUDA",
        "team": "Vasuki",
        "message": "Agentic Academic Research and Verification System",
        "status": "Running",
        "version": "2.1.0",
        "llm": get_llm_status(),
        "academic_sources": _academic_connectors_info(),
    }


@app.get("/health")
def health():
    return {
        "status": "healthy",
        "version": "2.1.0",
        "timestamp": datetime.now().isoformat(),
    }


@app.get("/status")
def status():
    """Return active LLM provider & academic connector status (never exposes API keys)."""
    return {
        "status": "ok",
        "version": "2.1.0",
        "timestamp": datetime.now().isoformat(),
        "llm": get_llm_status(),
        "academic_sources": _academic_connectors_info(),
    }


@app.post("/plan")
def generate_plan(request: PlanRequest, http_req: Request):
    _check_rate_limit(http_req, bucket="api", limit_override=30)
    try:
        qa = understand_query(request.question, use_llm=True)
        return create_research_plan(qa["cleaned_query"], query_analysis=qa, use_llm=True)
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error))


@app.get("/search")
def search(
    http_req: Request,
    query: str = Query(..., min_length=2, max_length=300),
    max_results: int = Query(5, ge=1, le=12),
):
    _check_rate_limit(http_req, bucket="api", limit_override=30)
    try:
        return search_web(query, max_results=max_results)
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error))
    except Exception:
        raise HTTPException(
            status_code=502,
            detail="Search service temporarily unavailable. Please try again in a moment.",
        )


@app.post("/extract")
def extract(request: ExtractionRequest, http_req: Request):
    _check_rate_limit(http_req, bucket="api", limit_override=20)
    try:
        return extract_webpage(str(request.url), resolve_dns=True)
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error))
    except Exception as error:
        raise HTTPException(
            status_code=502,
            detail=f"Could not extract webpage: {str(error)[:160]}",
        )


@app.post("/verify")
def verify(request: VerifyRequest, http_req: Request):
    _check_rate_limit(http_req, bucket="api", limit_override=30)
    try:
        sources_payload = [src.model_dump() for src in request.sources]
        return verify_claim(request.claim, sources_payload)
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error))


@app.post("/research")
def research(request: ResearchRequest, http_req: Request):
    _check_rate_limit(http_req, bucket="research")
    if not _research_semaphore.acquire(blocking=False):
        raise HTTPException(
            status_code=503,
            detail="GARUDA is currently handling multiple live investigations. Please retry in a few seconds.",
        )
    try:
        return run_research(
            question=request.question,
            max_sources=request.max_sources,
            use_llm=request.use_llm,
        )
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error))
    except Exception as error:
        print("GARUDA ERROR:", repr(error))
        raise HTTPException(
            status_code=502,
            detail="Research workflow encountered an error while fetching external sources. Please retry.",
        )
    finally:
        _research_semaphore.release()


@app.post("/research/stream")
def research_stream(request: ResearchRequest, http_req: Request):
    """
    Stream REAL research progress events via Server-Sent Events (SSE),
    ending with a 'result' event containing the complete research payload.
    """
    _check_rate_limit(http_req, bucket="research")
    if not _research_semaphore.acquire(blocking=False):
        raise HTTPException(
            status_code=503,
            detail="GARUDA is currently handling multiple live investigations. Please retry in a few seconds.",
        )

    event_queue: "queue.Queue[tuple[str, dict]]" = queue.Queue()

    def on_progress(event: dict):
        event_queue.put(("progress", event))

    def worker():
        try:
            final_data = run_research(
                question=request.question,
                max_sources=request.max_sources,
                use_llm=request.use_llm,
                progress_callback=on_progress,
            )
            event_queue.put(("result", final_data))
        except ValueError as error:
            event_queue.put(("error", {"detail": str(error), "status_code": 400}))
        except Exception as error:
            print("GARUDA STREAM ERROR:", repr(error))
            event_queue.put(("error", {"detail": str(error)[:220], "status_code": 502}))
        finally:
            _research_semaphore.release()
            event_queue.put(("done", {}))

    thread = threading.Thread(target=worker, daemon=True)
    thread.start()

    def event_generator():
        while True:
            try:
                event_type, payload = event_queue.get(timeout=20)
            except queue.Empty:
                # Keep connection alive during slow academic API / full-text fetches.
                yield ": keep-alive\n\n"
                continue
            if event_type == "done":
                break
            yield f"event: {event_type}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n"

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@app.exception_handler(404)
def not_found_handler(request, exc):
    return JSONResponse(status_code=404, content={"detail": "Endpoint not found"})
