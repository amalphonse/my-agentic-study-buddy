"""FastAPI app: chat API plus the static chat page.

    uvicorn api.app:app --port 8000

Routes
    GET    /                 chat page (static)
    GET    /health           liveness/readiness, public, no data
    GET    /auth/me          who am I (401 when not signed in)
    POST   /chat             one message in, one answer out (router -> agent -> guardrails)
    DELETE /sessions/{id}    forget a conversation

The orchestrator (Pinecone client, BM25 index, embedding model, cross-encoder) is built once at startup.
Endpoints are plain `def`, so FastAPI runs them in a threadpool; a semaphore caps how many run at once so
a small server degrades with a clean 503 instead of thrashing on CPU-bound reranking.
"""

from __future__ import annotations

import logging
import os
import threading
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import Depends, FastAPI, HTTPException, Request, Response
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from api.auth import RevokedTokens, User, build_auth_router, check_auth_config, get_current_user, origin_allowed, verify_google_token
from api.limits import RateLimiter
from api.schemas import ChatRequest, ChatResponse, to_chat_response
from api.sessions import SessionStore
from api.uploads import build_uploads_router, upload_body_limit
from api.usage import UsageStore, limit_message
from buddy.config import Settings
from buddy.observability import hash_user, setup_logging, shutdown

log = logging.getLogger("buddy.api")
STATIC_DIR = Path(__file__).parent / "static"

# No inline scripts or styles anywhere, so the policy can stay strict. The Google entries are for the
# sign-in button added in the auth step.
CSP = (
    "default-src 'self'; "
    "script-src 'self' https://accounts.google.com/gsi/client; "
    "style-src 'self' https://accounts.google.com/gsi/style; "
    "frame-src https://accounts.google.com/gsi/; "
    "connect-src 'self' https://accounts.google.com/gsi/; "
    "img-src 'self' data:; base-uri 'none'; form-action 'self'; frame-ancestors 'none'"
)
SECURITY_HEADERS = {
    "Content-Security-Policy": CSP,
    "X-Content-Type-Options": "nosniff",
    "X-Frame-Options": "DENY",
    "Referrer-Policy": "no-referrer",
}


def _warm_up(orchestrator) -> None:
    """Run one throwaway search so the embedding model and cross-encoder are loaded before the first user.

    Without this the first request pays several extra seconds (the cross-encoder loads lazily). No LLM call.
    """
    t0 = time.perf_counter()
    try:
        orchestrator.retriever.search("warm up")
        log.info("warm-up search done in %.1fs", time.perf_counter() - t0)
    except Exception as e:  # a failed warm-up must not stop the server from starting
        log.warning("warm-up failed: %s", type(e).__name__)


def create_app(
    orchestrator=None, settings: Settings | None = None, google_verifier=verify_google_token, usage: UsageStore | None = None
) -> FastAPI:
    """App factory. Pass an orchestrator (and a fake google_verifier) to skip the real startup, e.g. in tests."""
    settings = settings or Settings.from_env()
    production = os.getenv("APP_ENV", "").lower() == "production"

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        setup_logging(json_logs=settings.log_json, level=settings.log_level)
        check_auth_config(settings)
        if settings.auth_mode == "dev":
            log.warning("AUTH_MODE=dev: authentication is DISABLED (local development only)")
        if app.state.orchestrator is None:
            from buddy.cli import build_orchestrator

            app.state.orchestrator = build_orchestrator(settings)
            _warm_up(app.state.orchestrator)
        app.state.ready = True
        yield
        shutdown()  # flush buffered Langfuse data

    app = FastAPI(
        title="Smart Study Buddy",
        version="2.0",
        lifespan=lifespan,
        docs_url=None if production else "/docs",  # interactive docs are off in production
        redoc_url=None,
        openapi_url=None if production else "/openapi.json",
    )
    app.state.settings = settings
    app.state.orchestrator = orchestrator
    app.state.ready = False
    app.state.sessions = SessionStore(settings.session_ttl_seconds, settings.max_sessions, settings.max_session_turns)
    app.state.slots = threading.BoundedSemaphore(settings.max_concurrent_requests)
    app.state.revoked = RevokedTokens()
    app.state.auth_limiter = RateLimiter(settings.auth_attempts_per_minute, 60)
    app.state.usage = usage or UsageStore(settings.usage_db_path)
    app.state.upload_limiter = RateLimiter(settings.uploads_per_hour, 3600)
    app.state.upload_slots = threading.BoundedSemaphore(1)  # one file parsed + embedded at a time (CPU-heavy)

    @app.middleware("http")
    async def security_headers(request: Request, call_next):
        response = await call_next(request)
        for k, v in SECURITY_HEADERS.items():
            response.headers.setdefault(k, v)
        return response

    @app.middleware("http")
    async def limit_body_size(request: Request, call_next):
        # Reject oversized bodies from the Content-Length header BEFORE anything reads them. Chunked uploads (no
        # length up front) are refused, so a client can't stream an unbounded body past the limit.
        if request.method in ("POST", "PUT", "PATCH"):
            length = request.headers.get("content-length")
            if length is None and "chunked" in request.headers.get("transfer-encoding", "").lower():
                return JSONResponse({"detail": "Content-Length is required."}, status_code=411)
            if length is not None:
                try:
                    size = int(length)
                except ValueError:
                    return JSONResponse({"detail": "Invalid Content-Length."}, status_code=400)
                limit = upload_body_limit(settings) if request.url.path == "/uploads" else 64 * 1024
                if size > limit:
                    return JSONResponse({"detail": "Request body too large."}, status_code=413)
        return await call_next(request)

    @app.middleware("http")
    async def block_cross_site_writes(request: Request, call_next):
        # Defence in depth next to SameSite=Lax: a browser POST/DELETE from another site is refused.
        if request.method in ("POST", "PUT", "PATCH", "DELETE") and not origin_allowed(request, settings.app_url):
            return JSONResponse({"detail": "Cross-origin request blocked."}, status_code=403)
        return await call_next(request)

    @app.exception_handler(Exception)
    async def unhandled(request: Request, exc: Exception):  # backstop: never leak internals
        rid = uuid.uuid4().hex[:16]
        log.error("unhandled error rid=%s: %s", rid, type(exc).__name__, exc_info=exc)
        return JSONResponse({"detail": "Something went wrong. Please try again.", "request_id": rid}, status_code=500)

    # ----------------------------------------------------------------- routes

    @app.get("/health")
    def health():
        return {"status": "ok" if app.state.ready else "starting", "ready": app.state.ready, "version": app.version}

    app.include_router(build_auth_router(settings, google_verifier))
    app.include_router(build_uploads_router(settings))

    @app.post("/chat", response_model=ChatResponse)
    def chat(body: ChatRequest, response: Response, user: User = Depends(get_current_user)):
        if not app.state.ready or app.state.orchestrator is None:
            raise HTTPException(503, "The service is starting up. Please try again shortly.", headers={"Retry-After": "5"})
        # 1) usage limits first: a user who is over a cap is refused immediately, without waiting for a slot
        usage_store: UsageStore = app.state.usage
        user_key = hash_user(user.id)
        decision = usage_store.consume(
            user_key, settings.daily_user_cap, settings.daily_global_cap, settings.daily_global_budget_usd
        )
        if not decision.allowed:
            log.warning("usage limit hit: %s user=%s", decision.reason, user_key)
            raise HTTPException(
                429, limit_message(decision), headers={"Retry-After": str(decision.quota.resets_in_seconds)}
            )
        reservation = decision.reservation

        # 2) concurrency cap: if the server is busy the request is turned away and its count is given back
        if not app.state.slots.acquire(timeout=settings.queue_timeout_seconds):
            usage_store.refund(reservation)
            raise HTTPException(503, "The service is busy. Please try again in a moment.", headers={"Retry-After": "5"})
        try:
            sessions: SessionStore = app.state.sessions
            session = sessions.get_or_create(user.id, body.session_id)
            message = body.message.strip()
            orch = app.state.orchestrator
            use_web = bool(body.use_web and getattr(orch, "web", None) is not None)  # opt-in AND configured
            result = orch.handle(
                message, list(session.history), body.subject, user_id=user.id, session_id=session.id,
                use_web=use_web,
                # each actual web search spends one unit of the user's (and the global) daily web allowance
                web_quota=lambda: usage_store.consume_counter(
                    user_key, "web", settings.daily_web_cap, settings.daily_global_web_cap
                ),
            )
            if result.intent != "blocked":  # rejected input must not enter the model's context later
                sessions.append(session, message, result.text)
        except HTTPException:
            usage_store.refund(reservation)
            raise
        except Exception as e:
            usage_store.refund(reservation)  # a failed request shouldn't cost the user a message
            rid = uuid.uuid4().hex[:16]
            log.error("chat failed rid=%s: %s", rid, type(e).__name__, exc_info=e)
            raise HTTPException(500, f"Something went wrong. Please try again. (ref {rid})")
        finally:
            app.state.slots.release()

        cost = ((result.trace or {}).get("llm") or {}).get("cost_usd")
        usage_store.add_cost(reservation, cost)  # feeds the global daily budget
        quota = usage_store.status(user_key, settings.daily_user_cap)

        out = to_chat_response(session.id, result, quota)
        out.web_enabled = use_web
        if out.request_id:
            response.headers["X-Request-ID"] = out.request_id
        return out

    @app.delete("/sessions/{session_id}", status_code=204)
    def delete_session(session_id: str, user: User = Depends(get_current_user)):
        app.state.sessions.delete(user.id, session_id)  # idempotent: 204 whether or not it existed
        return Response(status_code=204)

    @app.get("/", include_in_schema=False)
    def index():
        return FileResponse(STATIC_DIR / "index.html")

    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
    return app


app = create_app()
