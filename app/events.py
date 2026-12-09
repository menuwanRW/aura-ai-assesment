"""Real-time activity events. Nodes call emit(); LangGraph's custom stream carries them to the SSE endpoint and
from there to the Streamlit 'Agent Activity' panel. agent_node() gives every node uniform start/end events,
timing, structured logs and *failure isolation* (an exception becomes state, not a crashed graph)."""
from __future__ import annotations

import functools
import time

import structlog
from langgraph.config import get_stream_writer
from langgraph.errors import GraphBubbleUp

log = structlog.get_logger()

PLAN_NODES = {"retrieval_agent", "research_agent", "tool_agent"}


def emit(type_: str, **data) -> None:
    try:
        get_stream_writer()({"type": type_, "ts": round(time.time(), 3), **data})
    except Exception:  # not inside a graph run (unit tests / scripts)
        pass


def agent_node(name: str):
    def deco(fn):
        @functools.wraps(fn)
        async def wrapper(state):
            t0 = time.perf_counter()
            emit("node_start", node=name)
            log.info("node_start", node=name, request_id=state.get("request_id"))
            try:
                out = await fn(state)
            except GraphBubbleUp:  # human-in-the-loop interrupts must propagate
                raise
            except Exception as exc:
                log.exception("node_failed", node=name)
                msg = f"{type(exc).__name__}: {exc}"
                emit("node_error", node=name, error=msg)
                out = {"errors": [f"{name}: {msg}"], "degraded": True}
                # Butterfly-effect containment: a failed worker must still advance the plan, never loop or kill the run.
                if name in PLAN_NODES:
                    out["step"] = state.get("step", 0) + 1
                if name == "hitl_approval":
                    out["pending_action"] = None
                if name == "supervisor":
                    out.update(plan=["retrieval"], step=0, intent="knowledge_qa", standalone=state["question"], filters={})
            emit("node_end", node=name, ms=int((time.perf_counter() - t0) * 1000))
            return out
        return wrapper
    return deco
