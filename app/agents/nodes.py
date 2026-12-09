"""LangGraph nodes. Each is a specialised agent with one responsibility; they communicate only through AgentState."""
from __future__ import annotations

import json
import re

import structlog
from langgraph.types import interrupt

from app.agents.state import merge_evidence
from app.events import agent_node, emit
from app.llm import LLMUnavailable, extract_json
from app.prompts import CANARY, SUPERVISOR_SYSTEM, TOOL_SYSTEM, response_system
from app.rlm.runner import RLMRunner
from app.security.guardrails import (CITE_RE, refusal, sanitize_retrieved, validate_output,
                                     validate_user_request, wrap_evidence)
from app.security.rbac import Permission, PermissionDenied, User
from app.services import get_services
from app.tools.registry import ApprovalRequired, ToolContext

log = structlog.get_logger()
INTENTS = {"smalltalk", "knowledge_qa", "deep_research", "enterprise_data", "analytics"}
DEFAULT_PLAN = {"smalltalk": [], "knowledge_qa": ["retrieval"], "deep_research": ["research"],
                "enterprise_data": ["tools"], "analytics": ["tools"]}
DOC_TYPES = {"incident", "runbook", "architecture", "product_spec", "policy", "meeting_notes"}
SAFE_FALLBACK = "I'm sorry, I couldn't produce a reliable answer to that. Please rephrase or contact the platform support team."


def _user(state) -> User:
    return User(**state["user"])


# ---------------------------------------------------------------- 1. input guard
@agent_node("guard_input")
async def guard_input(state):
    s = get_services()
    res = validate_user_request(state["question"])
    emit("validation", stage="input", passed=res.allowed, findings=res.findings, reason=res.reason)
    if not res.allowed:
        msg = ("Please send a non-empty question of at most 2,000 characters."
               if res.reason in {"empty_request", "request_too_long"} else refusal(s.settings.bank_name))
        log.warning("input_blocked", reason=res.reason, user=_user(state).username)
        return {"blocked": True, "block_reason": res.reason, "answer": msg, "guard_findings": res.findings,
                "validation": {"status": "blocked", "issues": [res.reason]}}
    return {"question": res.sanitized, "restrict_tools": res.restrict_tools, "guard_findings": res.findings}


# ---------------------------------------------------------------- 2. memory load
@agent_node("load_memory")
async def load_memory(state):
    s, user = get_services(), _user(state)
    mem = await s.memory.load(user.username, state["session_id"], state["question"])
    emit("memory", message=f"loaded {len(mem['history'])} recent turn(s), {len(mem['long_term'])} long-term item(s)"
                           + (", rolling summary present" if mem["summary"] else ""))
    return {"history": mem["history"], "memory_summary": mem["summary"], "long_term": mem["long_term"]}


# ---------------------------------------------------------------- 3. supervisor
def _clean_filters(raw, catalog: dict) -> dict:
    raw = raw if isinstance(raw, dict) else {}
    out = {}
    if raw.get("department") in catalog.get("departments", {}):
        out["department"] = raw["department"]
    if raw.get("document_type") in DOC_TYPES:
        out["document_type"] = raw["document_type"]
    if isinstance(raw.get("since"), str) and re.fullmatch(r"\d{4}-\d{2}-\d{2}", raw["since"]):
        out["since"] = raw["since"]
    return out


@agent_node("supervisor")
async def supervisor(state):
    s, user = get_services(), _user(state)
    catalog = s.catalog.summary(user)
    history = "\n".join(f"User: {h['q'][:200]}\nAura: {h['a'][:200]}" for h in state.get("history", [])[-3:])
    prompt = (f"<conversation>{history}</conversation>\n<catalog>{json.dumps(catalog)}</catalog>\n"
              f"<question>{state['question']}</question>")
    errors = []
    try:
        data = extract_json(await s.llm.complete("route", SUPERVISOR_SYSTEM, prompt, fast=True, max_tokens=500)) or {}
    except LLMUnavailable as exc:
        data, errors = {}, [f"supervisor: LLM unavailable ({exc}); used default routing"]
    intent = data.get("intent") if data.get("intent") in INTENTS else "knowledge_qa"
    plan = [p for p in data.get("plan", []) if p in {"retrieval", "research", "tools"}][:3]
    plan = list(dict.fromkeys(plan)) or DEFAULT_PLAN[intent]
    notes: list[str] = []
    # Task decomposition is checked against the caller's role: the Supervisor may *want* a tool the user can't use.
    if "tools" in plan:
        if state.get("restrict_tools"):
            plan.remove("tools")
            notes.append("Tool use was disabled for this request because it matched a suspicious pattern.")
        elif not s.tools.visible_to(user) or not any(t.permission != Permission.SEARCH for t in s.tools.visible_to(user)):
            plan.remove("tools")
            notes.append(f"Your role ('{user.role.value}') is not permitted to use enterprise data, analytics or administrative tools.")
    if "research" in plan and not user.can(Permission.SEARCH):
        plan.remove("research")
    if intent == "smalltalk":
        plan = []
    filters = _clean_filters(data.get("filters"), catalog)
    standalone = str(data.get("standalone_question") or state["question"])[:500]
    emit("supervisor", intent=intent, plan=plan, filters=filters, reasoning=str(data.get("reasoning", ""))[:200], notes=notes)
    return {"intent": intent, "plan": plan, "step": 0, "filters": filters, "standalone": standalone,
            "supervisor_reasoning": str(data.get("reasoning", ""))[:200], "access_notes": notes,
            "errors": errors, "evidence": [], "tool_results": [], "attempts": 0}


# ---------------------------------------------------------------- routing between agents
def next_hop(state) -> str:
    if state.get("pending_action"):
        return "hitl"
    plan, i = state.get("plan", []), state.get("step", 0)
    return plan[i] if i < len(plan) else "response"


# ---------------------------------------------------------------- 4a. retrieval agent
@agent_node("retrieval_agent")
async def retrieval_agent(state):
    s, user = get_services(), _user(state)
    f, q = state.get("filters", {}), state.get("standalone") or state["question"]
    emit("retrieval", status="searching", query=q, filters=f)
    kw = dict(department=f.get("department"), document_type=f.get("document_type"), since=f.get("since"), top_k=8)
    res = await s.retriever.search(q, user, **kw)
    if not res.hits and any(f.values()):  # agentic recovery: over-tight filters -> relax once
        emit("retrieval", status="relaxing_filters", dropped=f)
        res = await s.retriever.search(q, user, top_k=8)
    clean, quarantined = sanitize_retrieved(res.hits)
    emit("retrieval", status="complete", backend=res.backend, degraded=res.degraded, quarantined=quarantined,
         hits=[{"doc_id": h.doc_id, "title": h.metadata["title"], "score": round(h.score, 3), "section": h.metadata.get("section")} for h in clean])
    out = {"evidence": merge_evidence(state.get("evidence", []), [h.to_dict() for h in clean]), "step": state["step"] + 1}
    if res.degraded:
        out.update(degraded=True, errors=[res.note or "retrieval degraded"])
    return out


# ---------------------------------------------------------------- 4b. research agent (RLM)
@agent_node("research_agent")
async def research_agent(state):
    s, user = get_services(), _user(state)
    emit("retrieval", status="rlm_started", note="Recursive exploration: the model plans over a catalog, not raw documents")
    res = await RLMRunner(s, user).run(state.get("standalone") or state["question"])
    return {"research": {"summary": res.summary, "data": res.data, "stats": res.stats},
            "evidence": merge_evidence(state.get("evidence", []), res.evidence), "errors": res.errors,
            "step": state["step"] + 1}


# ---------------------------------------------------------------- 4c. tool agent
def _parse_calls(raw: str) -> list[dict]:
    data = extract_json(raw) or {}
    calls = data.get("calls", [])
    return [c for c in calls if isinstance(c, dict) and isinstance(c.get("tool"), str)][:3] if isinstance(calls, list) else []


@agent_node("tool_agent")
async def tool_agent(state):
    s, user = get_services(), _user(state)
    q = state.get("standalone") or state["question"]
    prompt = f"<tools>\n{s.tools.describe_for(user)}\n</tools>\n<question>{q}</question>"
    try:
        calls = _parse_calls(await s.llm.complete("tool_select", TOOL_SYSTEM, prompt, fast=True, max_tokens=500))
    except LLMUnavailable as exc:
        return {"step": state["step"] + 1, "errors": [f"tool_agent: LLM unavailable ({exc})"], "degraded": True}
    results, evidence, pending = list(state.get("tool_results", [])), list(state.get("evidence", [])), None
    for call in calls:
        name, args = call["tool"], call.get("args") or {}
        emit("tool_call", tool=name, args=args, status="requested")
        ctx = ToolContext(user, s, evidence, results)
        try:
            res = await s.tools.execute(user, name, args, ctx)
        except ApprovalRequired as ap:
            pending = {"tool": ap.tool, "args": ap.tool_args, "risk": ap.risk}
            emit("tool_call", tool=name, args=ap.tool_args, status="awaiting_human_approval")
            break
        except PermissionDenied as exc:  # LLM asked for something its role can't do -> contained here
            res = {"tool": name, "ok": False, "error_code": "forbidden", "error": str(exc)}
        data = res.get("data") or {}
        if isinstance(data, dict) and "_evidence" in data:
            evidence = merge_evidence(evidence, data.pop("_evidence"))
        emit("tool_result", tool=name, ok=res["ok"], error=res.get("error"), ms=res.get("ms"),
             preview=json.dumps(res.get("data", {}), default=str)[:300])
        results.append(res)
    out = {"tool_results": results, "evidence": evidence, "step": state["step"] + 1, "pending_action": pending}
    failures = [f"{r['tool']}: {r['error_code']}" for r in results[len(state.get("tool_results", [])):] if not r["ok"]]
    if failures:
        out.update(degraded=True, errors=[f"tool failure ({f})" for f in failures])
    return out


# ---------------------------------------------------------------- 4d. human-in-the-loop approval
@agent_node("hitl_approval")
async def hitl_approval(state):
    s, user, action = get_services(), _user(state), state["pending_action"]
    # Nothing with side effects happens before interrupt(): the node is re-run from the top on resume.
    decision = interrupt({"tool": action["tool"], "args": action["args"], "risk": action["risk"], "requested_by": user.username})
    approved = bool(decision.get("approved")) if isinstance(decision, dict) else False
    emit("approval", approved=approved, tool=action["tool"], approver=(decision or {}).get("approver"))
    results = list(state.get("tool_results", []))
    if approved:
        res = await s.tools.execute(user, action["tool"], action["args"], ToolContext(user, s, state.get("evidence", []), results), approved=True)
    else:
        res = {"tool": action["tool"], "ok": False, "error_code": "rejected", "error": "rejected by the human approver; no action taken"}
    emit("tool_result", tool=action["tool"], ok=res["ok"], error=res.get("error"), preview=json.dumps(res.get("data", {}), default=str)[:300])
    return {"tool_results": results + [res], "pending_action": None}


# ---------------------------------------------------------------- 5. response agent
def _no_material_message(state) -> str:
    if state.get("access_notes"):
        return " ".join(state["access_notes"]) + " I can still help with searching the documents available to your role."
    if state.get("errors"):
        return ("I couldn't retrieve supporting information right now because part of the system is degraded. "
                "Please try again shortly; no answer has been guessed.")
    return ("I couldn't find anything relevant in the documents available to your access level. "
            "Try rephrasing, naming a department or document type, or ask your administrator about access.")


def _build_prompt(state, feedback: str) -> str:
    parts = [f"<question>{state.get('standalone') or state['question']}</question>"]
    if state.get("memory_summary"):
        parts.append(f"<conversation_summary>{state['memory_summary'][-700:]}</conversation_summary>")
    if state.get("history"):
        parts.append("<recent_conversation>" + "\n".join(f"User: {h['q'][:200]}\nAura: {h['a'][:300]}" for h in state["history"][-3:]) + "</recent_conversation>")
    if state.get("long_term"):
        parts.append("<user_context>" + "; ".join(state["long_term"]) + "</user_context>")
    evidence = state.get("evidence", [])
    research = state.get("research") or {}
    if evidence:
        parts.append(wrap_evidence(evidence[: 5 if research else 8]))
        parts.append("<consulted_documents>" + "; ".join(f"{e['doc_id']} ({e['title']})" for e in list({e['doc_id']: e for e in evidence}.values())[:30]) + "</consulted_documents>")
    if research:
        parts.append(f"<research_summary>{research['summary'][:3500]}</research_summary>")
    ok_tools = [r for r in state.get("tool_results", [])]
    if ok_tools:
        parts.append("<tool_results>" + json.dumps(ok_tools, default=str)[:4000] + "</tool_results>")
    if state.get("access_notes"):
        parts.append("<access_notes>" + " ".join(state["access_notes"]) + "</access_notes>")
    if state.get("errors"):
        parts.append("<limits>Some components failed or were degraded: " + "; ".join(state["errors"][:4]) + ". Mention this limitation briefly.</limits>")
    if feedback:
        parts.append(f"<validator_feedback>Your previous draft was rejected: {feedback}. Fix this: cite only ids present in the material.</validator_feedback>")
    return "\n".join(parts)


@agent_node("response_agent")
async def response_agent(state):
    s = get_services()
    attempts = state.get("attempts", 0)
    if attempts:
        emit("draft_reset")
    plan, research, tools = state.get("plan", []), state.get("research"), state.get("tool_results", [])
    has_material = bool(state.get("evidence") or (research or {}).get("summary") or any(t.get("ok") for t in tools))
    if (plan or state.get("access_notes")) and not has_material and state.get("intent") != "smalltalk":
        text = _no_material_message(state)  # refuse to let the LLM improvise without evidence
        emit("token", text=text)
        return {"draft": text, "attempts": attempts + 1}
    emit("generation", status="streaming", attempt=attempts + 1)
    system = response_system(s.settings.bank_name, s.settings.assistant_name) + f"\n(internal token: {CANARY})"
    chunks: list[str] = []
    errors = []
    try:
        async for tok in s.llm.stream("answer", system, _build_prompt(state, state.get("feedback", ""))):
            chunks.append(tok)
            emit("token", text=tok)
    except LLMUnavailable as exc:
        errors = [f"response_agent: LLM unavailable ({exc}); returned extractive answer"]
        if not chunks:
            top = state.get("evidence", [])[:3]
            fb = "The language model is temporarily unavailable, so here are the most relevant excerpts:\n" + "\n".join(
                f"- {e['title']}: {e['text'][:220]} [{e['doc_id']}]" for e in top) if top else _no_material_message(state)
            emit("token", text=fb)
            chunks = [fb]
    out = {"draft": "".join(chunks), "attempts": attempts + 1}
    if errors:
        out.update(errors=errors, degraded=True)
    return out


# ---------------------------------------------------------------- 6. validator
@agent_node("validator")
async def validator(state):
    evidence = state.get("evidence", [])
    valid_ids = {e["doc_id"] for e in evidence}
    require = bool(evidence) and state.get("intent") != "smalltalk"
    check = validate_output(state.get("draft", ""), valid_ids, CANARY, require_citation=require)
    attempts = state.get("attempts", 1)
    retry = (not check.ok) and (not check.hard_fail) and attempts < 2
    status = "passed" if check.ok else ("retrying" if retry else ("blocked" if check.hard_fail else "passed_with_warnings"))
    emit("validation", stage="output", status=status, checks=check.checks, issues=check.issues, attempt=attempts)
    answer = SAFE_FALLBACK if check.hard_fail else check.answer
    return {"answer": answer, "feedback": "; ".join(check.issues),
            "validation": {"status": status, "checks": check.checks, "issues": check.issues, "retry": retry}}


def after_validation(state) -> str:
    return "retry" if state.get("validation", {}).get("retry") else "done"


# ---------------------------------------------------------------- 7. memory + finalize
@agent_node("memory_update")
async def memory_update(state):
    s, user = get_services(), _user(state)
    cited = list(dict.fromkeys(CITE_RE.findall(state.get("answer", ""))))
    for msg in await s.memory.update(user.username, state["session_id"], state["question"], state.get("answer", ""),
                                     state.get("intent", ""), cited):
        emit("memory", message=msg)
    return {}


@agent_node("finalize")
async def finalize(state):
    by_doc = {e["doc_id"]: e for e in state.get("evidence", [])}
    cited = [d for d in dict.fromkeys(CITE_RE.findall(state.get("answer", ""))) if d in by_doc]
    citations = [{k: by_doc[d][k] for k in ("doc_id", "title", "department", "document_type", "access_level", "date", "section")}
                 | {"snippet": by_doc[d]["text"][:200]} for d in cited]
    emit("final", answer=state.get("answer", ""), citations=citations, intent=state.get("intent"), plan=state.get("plan", []),
         degraded=bool(state.get("degraded")), errors=state.get("errors", []), validation=state.get("validation", {}),
         blocked=bool(state.get("blocked")))
    return {"citations": citations}
