"""Recursive Language Model (RLM) runner.

Idea: the model never receives the corpus. It receives a *catalog summary* and writes a small Python plan that
explores the collection with helper functions (list_documents / search / batches / llm_map / ask_sub / count_by).
The plan runs in a restricted sandbox; each llm_map call is a sub-agent over ONE batch (bounded context) and
ask_sub is a *recursive* call of this same runner on a narrower sub-question (department / period).
Results are aggregated bottom-up and returned with every document that was actually consulted (for citations).

Sync-plan / async-helpers bridge: the plan is ordinary blocking Python (easy for an LLM to write and to AST-check),
so it runs in a worker thread; each helper hops back onto the event loop with run_coroutine_threadsafe.
Guard rails: depth limit, LLM-call budget, search budget, plan timeout, sanitised retrieval, AST allow-list."""
from __future__ import annotations

import asyncio
import re
from dataclasses import dataclass, field
from typing import Any

import structlog
from langsmith import traceable

from app.events import emit
from app.llm import LLMUnavailable
from app.prompts import RLM_MAP_SYSTEM, RLM_PLAN_SYSTEM
from app.rlm.sandbox import run_plan_sync, validate_plan
from app.security.guardrails import sanitize_retrieved, wrap_evidence
from app.security.rbac import User
from app.tools.analysis import count_by

log = structlog.get_logger()

# Deterministic plan used when the LLM planner is unavailable or its plan is rejected by the sandbox.
FALLBACK_PLAN = '''
hits = search(QUESTION, top_k=24)
by_doc = {}
for h in hits:
    by_doc.setdefault(h["doc_id"], []).append(h)
items = [{"doc_id": k, "title": v[0]["title"], "department": v[0]["department"], "date": v[0]["date"],
          "section": v[0]["section"], "text": " ".join(x["text"] for x in v[:2])} for k, v in by_doc.items()]
log("found " + str(len(items)) + " candidate documents")
depts = sorted(set(i["department"] for i in items))
if len(items) > 3 * BATCH and len(depts) > 1 and DEPTH < MAX_DEPTH:
    log("task too large for one pass -> recursing per department")
    partials = [ask_sub(QUESTION, department=d) for d in depts]
else:
    partials = [llm_map("Extract the facts relevant to the question (root causes, impact, dates). Keep [DOC-ID] citations.", b)
                for b in batches(items)]
if len(partials) > 1:
    summary = llm_map("Aggregate these partial findings: merge duplicates, rank recurring themes with counts, keep [DOC-ID] citations.", partials)
else:
    summary = partials[0] if partials else "No relevant documents were found."
FINAL(summary, {"documents": [i["doc_id"] for i in items], "by_department": count_by(items, "department")})
'''


@dataclass
class Budget:
    max_llm: int
    max_search: int
    llm: int = 0
    search: int = 0


@dataclass
class RLMResult:
    summary: str
    data: dict
    evidence: list[dict]
    errors: list[str] = field(default_factory=list)
    stats: dict = field(default_factory=dict)


class RLMRunner:
    def __init__(self, services: Any, user: User, budget: Budget | None = None,
                 evidence: dict | None = None, errors: list | None = None) -> None:
        self.s, self.user = services, user
        cfg = services.settings
        self.budget = budget or Budget(cfg.rlm_max_llm_calls, cfg.rlm_max_searches)
        self.evidence: dict[str, dict] = evidence if evidence is not None else {}
        self.errors: list[str] = errors if errors is not None else []

    @traceable(run_type="chain", name="rlm.run", process_inputs=lambda i: {"question": i.get("question"), "depth": i.get("depth")})
    async def run(self, question: str, depth: int = 0, defaults: dict | None = None) -> RLMResult:
        defaults = defaults or {}
        cfg = self.s.settings
        emit("rlm", stage="start", depth=depth, question=question)
        plan = await self._plan(question, depth)
        ok, why = validate_plan(plan)
        if not ok:
            emit("rlm", stage="plan_rejected", depth=depth, reason=why, using="deterministic fallback plan")
            plan = FALLBACK_PLAN
        emit("rlm", stage="plan", depth=depth, code=plan)

        outcome: dict = {}
        variables = {"QUESTION": question, "DEPTH": depth, "MAX_DEPTH": cfg.rlm_max_depth, "BATCH": cfg.rlm_batch_size}
        helpers = self._helpers(depth, defaults, outcome)
        for attempt_code in ([plan] if plan is FALLBACK_PLAN else [plan, FALLBACK_PLAN]):
            try:
                await asyncio.wait_for(asyncio.to_thread(run_plan_sync, attempt_code, helpers, variables), cfg.rlm_plan_timeout_s)
                if outcome:
                    break
            except Exception as exc:
                self.errors.append(f"rlm plan failed: {type(exc).__name__}: {exc}")
                emit("rlm", stage="plan_failed", depth=depth, error=f"{type(exc).__name__}: {exc}")
        summary = outcome.get("summary") or "The research plan produced no findings."
        emit("rlm", stage="done", depth=depth, documents=len(self.evidence), llm_calls=self.budget.llm, searches=self.budget.search)
        return RLMResult(summary, outcome.get("data", {}), list(self.evidence.values()), self.errors,
                         {"depth": depth, "llm_calls": self.budget.llm, "searches": self.budget.search})

    async def _plan(self, question: str, depth: int) -> str:
        user = self.s.catalog.summary(self.user)
        prompt = f"<question>{question}</question>\n<catalog>{user}</catalog>\nDEPTH={depth} MAX_DEPTH={self.s.settings.rlm_max_depth}"
        try:
            raw = await self.s.llm.complete("rlm_plan", RLM_PLAN_SYSTEM, prompt, max_tokens=900)
        except LLMUnavailable as exc:
            self.errors.append(f"rlm planner unavailable: {exc}")
            return ""
        return re.sub(r"^```(?:python)?\s*|\s*```$", "", raw.strip())

    # ------------------------------------------------------------------ helpers exposed to the plan
    def _helpers(self, depth: int, defaults: dict, outcome: dict) -> dict:
        loop = asyncio.get_running_loop()
        cfg = self.s.settings
        known_depts = set(self.s.catalog.namespaces())

        def call(coro):  # worker thread -> event loop
            return asyncio.run_coroutine_threadsafe(coro, loop).result(timeout=cfg.rlm_plan_timeout_s)

        def clean_dept(d):
            return d if d in known_depts else defaults.get("department")

        async def a_search(query, department, document_type, since, top_k):
            if self.budget.search >= self.budget.max_search:
                return []
            self.budget.search += 1
            res = await self.s.retriever.search(str(query)[:300], self.user, department=clean_dept(department),
                                                document_type=document_type, since=since, top_k=min(int(top_k), 30))
            clean, quarantined = sanitize_retrieved(res.hits)
            emit("retrieval", status="rlm_search", depth=depth, query=str(query)[:120], hits=len(clean),
                 backend=res.backend, degraded=res.degraded, quarantined=len(quarantined))
            for h in clean:
                self.evidence.setdefault(h.id, h.to_dict())
            return [h.to_dict(trim=900) for h in clean]

        async def a_llm_map(instruction, batch):
            if self.budget.llm >= self.budget.max_llm:
                return "[llm budget exhausted]"
            self.budget.llm += 1
            items = batch if isinstance(batch, list) else [batch]
            docs = [i for i in items if isinstance(i, dict) and "doc_id" in i]
            blocks = wrap_evidence([{**d, "text": d["text"][:900]} for d in docs]) if docs else ""
            blocks += "\n".join(f"<partial>{str(i)[:1500]}</partial>" for i in items if not (isinstance(i, dict) and "doc_id" in i))
            try:
                out = await self.s.llm.complete("rlm_map", RLM_MAP_SYSTEM,
                                                f"<instruction>{str(instruction)[:300]}</instruction>\n{blocks}", fast=True, max_tokens=700)
            except LLMUnavailable as exc:
                self.errors.append(f"rlm sub-agent unavailable: {exc}")
                return "[sub-agent unavailable]"
            emit("rlm", stage="map", depth=depth, items=len(items), calls_used=self.budget.llm)
            return out

        async def a_ask_sub(question, department):
            if depth + 1 > cfg.rlm_max_depth or self.budget.llm >= self.budget.max_llm:
                return "[recursion limit reached]"
            sub = RLMRunner(self.s, self.user, self.budget, self.evidence, self.errors)
            res = await sub.run(str(question)[:300], depth + 1, {"department": clean_dept(department)})
            return res.summary

        def search(query, department=None, document_type=None, since=None, top_k=10):
            return call(a_search(query, department, document_type, since, top_k))

        def list_documents(department=None, document_type=None, since=None):
            return self.s.catalog.list(self.user, clean_dept(department) if department else None, document_type, since)[:200]

        def batches(items, size=None):
            n = max(1, int(size or cfg.rlm_batch_size))
            return [items[i:i + n] for i in range(0, len(items), n)]

        def log_(msg):
            loop.call_soon_threadsafe(lambda: emit("rlm", stage="log", depth=depth, message=str(msg)[:200]))

        def final(summary, data=None):
            outcome["summary"], outcome["data"] = str(summary), data if isinstance(data, dict) else {"result": data}

        return {
            "catalog": lambda: self.s.catalog.summary(self.user), "list_documents": list_documents, "search": search,
            "batches": batches, "llm_map": lambda instruction, batch: call(a_llm_map(instruction, batch)),
            "ask_sub": lambda question, department=None: call(a_ask_sub(question, department)),
            "count_by": count_by, "log": log_, "FINAL": final,
        }
