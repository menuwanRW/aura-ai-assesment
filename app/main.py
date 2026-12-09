"""FastAPI entrypoint: auth, rate limiting, SSE streaming of graph activity, human approval resume, feedback."""
from __future__ import annotations

import json
import math
import os
import time
import uuid
from contextlib import asynccontextmanager

import structlog
from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, StreamingResponse
from langgraph.types import Command
from pydantic import BaseModel, Field

from app.config import get_settings
from app.logging_conf import configure_logging
from app.security.auth import authenticate, create_token, current_user
from app.security.rbac import Permission, User
from app.services import build_services, get_services, set_services

configure_logging()
log = structlog.get_logger()


@asynccontextmanager
async def lifespan(app: FastAPI):
    svc = await build_services()
    set_services(svc)
    log.info("startup_complete", llm=svc.llm.provider, vector_backend="pinecone+local" if svc.pinecone_store else "local",
             langsmith=os.getenv("LANGSMITH_TRACING", "false"))
    yield


app = FastAPI(title="Aura - Enterprise Knowledge Assistant", lifespan=lifespan)


@app.middleware("http")
async def request_context(request: Request, call_next):
    rid = request.headers.get("x-request-id") or uuid.uuid4().hex[:12]
    structlog.contextvars.clear_contextvars()
    structlog.contextvars.bind_contextvars(request_id=rid, path=request.url.path)
    t0 = time.perf_counter()
    response = await call_next(request)
    response.headers["x-request-id"] = rid
    log.info("http_request", status=response.status_code, ms=int((time.perf_counter() - t0) * 1000))
    return response


@app.exception_handler(RequestValidationError)
async def validation_handler(_: Request, exc: RequestValidationError):
    return JSONResponse(status_code=422, content={"error": "invalid_request", "details": exc.errors()[:5]})


@app.exception_handler(Exception)
async def unhandled(_: Request, exc: Exception):
    log.exception("unhandled_error")
    return JSONResponse(status_code=500, content={"error": "internal_error", "message": "Something went wrong. Please retry."})


# ------------------------------------------------------------------ models
class LoginRequest(BaseModel):
    username: str = Field(max_length=40)
    password: str = Field(max_length=100)


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=2000)
    session_id: str = Field(default_factory=lambda: uuid.uuid4().hex[:12], pattern=r"^[A-Za-z0-9_-]{4,64}$")


class ApprovalRequest(BaseModel):
    turn_id: str = Field(pattern=r"^[a-f0-9]{32}$")
    approved: bool


class FeedbackRequest(BaseModel):
    turn_id: str = Field(pattern=r"^[a-f0-9]{32}$")
    rating: int = Field(ge=-1, le=1)
    comment: str = Field(default="", max_length=500)


# ------------------------------------------------------------------ basic endpoints
@app.post("/auth/login")
async def login(req: LoginRequest):
    user = authenticate(req.username, req.password)
    if not user:
        raise HTTPException(401, "Invalid credentials")
    return {"access_token": create_token(user), "token_type": "bearer", "user": user.model_dump()}


@app.get("/health")
async def health():
    s = get_services()
    return {"status": "ok", "llm_provider": s.llm.provider, "retrieval": [b.name for b in s.retriever.backends],
            "langsmith_tracing": os.getenv("LANGSMITH_TRACING", "false"), "documents": len(s.catalog.docs)}


@app.get("/me")
async def me(user: User = Depends(current_user)):
    s = get_services()
    return {"user": user.model_dump(), "access_levels": user.access_levels,
            "tools": [t.name for t in s.tools.visible_to(user)]}


@app.get("/memory")
async def memory(user: User = Depends(current_user)):
    return {"long_term": get_services().memory.facts(user.username)[-25:]}


@app.post("/admin/reindex")
async def reindex(user: User = Depends(current_user)):
    if not user.can(Permission.ADMIN_TOOLS):
        raise HTTPException(403, "Administrator role required")
    return await get_services().reindex()


# ------------------------------------------------------------------ streaming chat
def _sse(event: dict) -> str:
    return f"data: {json.dumps(event, default=str)}\n\n"


async def _run_graph(graph_input, config: dict, turn_id: str, run_id: str):
    s = get_services()
    yield {"type": "turn_started", "turn_id": turn_id, "run_id": run_id}
    got_final = False
    try:
        async for mode, chunk in s.graph.astream(graph_input, config, stream_mode=["custom", "updates"]):
            if mode == "custom":
                if chunk.get("type") == "final":
                    got_final = True
                    chunk = {**chunk, "turn_id": turn_id, "run_id": run_id}
                yield chunk
            elif "__interrupt__" in chunk:
                payload = chunk["__interrupt__"][0].value
                s.turns[turn_id]["awaiting"] = True
                yield {"type": "approval_required", "turn_id": turn_id, **payload}
                return
            else:
                for node in chunk:
                    yield {"type": "state_update", "node": node}
    except Exception:
        log.exception("graph_run_failed", turn_id=turn_id)
        yield {"type": "error", "message": "The assistant hit an unexpected problem. Please try again."}
        return
    if not got_final:
        yield {"type": "error", "message": "No answer was produced."}


async def _stream(gen):
    async for ev in gen:
        yield _sse(ev)


def _config(turn_id: str, run_id: str, user: User, session_id: str) -> dict:
    return {"configurable": {"thread_id": turn_id}, "run_id": run_id, "run_name": "aura.chat",
            "tags": ["aura", f"role:{user.role.value}"],
            "metadata": {"user": user.username, "role": user.role.value, "session_id": session_id,
                         "thread_id": session_id, "turn_id": turn_id}}


@app.post("/chat/stream")
async def chat_stream(req: ChatRequest, user: User = Depends(current_user)):
    s = get_services()
    if not user.can(Permission.CHAT):
        raise HTTPException(403, "Chat not permitted for this role")
    allowed, retry_after = await s.rate_limiter.acquire(user.username)
    if not allowed:
        raise HTTPException(429, "Rate limit exceeded. Please slow down.", headers={"Retry-After": str(math.ceil(retry_after))})
    turn_id, run_id = uuid.uuid4().hex, str(uuid.uuid4())
    s.turns[turn_id] = {"user": user.username, "session_id": req.session_id, "run_id": run_id}
    structlog.contextvars.bind_contextvars(user=user.username, role=user.role.value, session_id=req.session_id, turn_id=turn_id)
    state = {"request_id": turn_id[:12], "session_id": req.session_id, "user": user.model_dump(mode="json"),
             "question": req.message, "errors": []}
    return StreamingResponse(_stream(_run_graph(state, _config(turn_id, run_id, user, req.session_id), turn_id, run_id)),
                             media_type="text/event-stream", headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


@app.post("/chat/approve")
async def chat_approve(req: ApprovalRequest, user: User = Depends(current_user)):
    s = get_services()
    turn = s.turns.get(req.turn_id)
    if not turn or turn["user"] != user.username or not turn.get("awaiting"):
        raise HTTPException(404, "No pending approval for this turn")
    turn["awaiting"] = False
    cmd = Command(resume={"approved": req.approved, "approver": user.username})
    config = _config(req.turn_id, turn["run_id"], user, turn["session_id"])
    return StreamingResponse(_stream(_run_graph(cmd, config, req.turn_id, turn["run_id"])),
                             media_type="text/event-stream", headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


@app.post("/feedback")
async def feedback(req: FeedbackRequest, user: User = Depends(current_user)):
    """Feedback loop: stored locally (for offline evaluation sets) and attached to the LangSmith run."""
    s = get_services()
    turn = s.turns.get(req.turn_id)
    if not turn or turn["user"] != user.username:
        raise HTTPException(404, "Unknown turn")
    entry = {"ts": time.time(), "user": user.username, "turn_id": req.turn_id, "run_id": turn["run_id"],
             "rating": req.rating, "comment": req.comment}
    with (s.settings.data_path / "feedback.jsonl").open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(entry) + "\n")
    if os.getenv("LANGSMITH_API_KEY") and os.getenv("LANGSMITH_TRACING", "").lower() == "true":
        try:
            from langsmith import Client
            Client().create_feedback(run_id=turn["run_id"], key="user_rating", score=req.rating, comment=req.comment or None)
        except Exception as exc:  # never fail the request because observability is down
            log.warning("langsmith_feedback_failed", error=str(exc))
    return {"status": "recorded"}
