from __future__ import annotations

import operator
from typing import Annotated, Any, Optional, TypedDict


class AgentState(TypedDict, total=False):
    # identity / request
    request_id: str
    session_id: str
    user: dict
    question: str
    standalone: str
    # memory
    history: list
    memory_summary: str
    long_term: list
    # guardrails
    blocked: bool
    block_reason: str
    restrict_tools: bool
    guard_findings: list
    # supervisor decisions
    intent: str
    plan: list
    step: int
    filters: dict
    supervisor_reasoning: str
    access_notes: list
    # worker outputs
    evidence: list
    research: dict
    tool_results: list
    pending_action: Optional[dict]
    # response / validation
    draft: str
    answer: str
    citations: list
    validation: dict
    feedback: str
    attempts: int
    # failure bookkeeping (append-only within a turn)
    errors: Annotated[list[str], operator.add]
    degraded: bool


def merge_evidence(old: list[dict], new: list[dict]) -> list[dict]:
    seen = {e["id"]: e for e in old}
    for e in new:
        seen.setdefault(e["id"], e)
    return sorted(seen.values(), key=lambda e: -e.get("score", 0))


Any  # noqa: B018 (re-exported typing helper)
