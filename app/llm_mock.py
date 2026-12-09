"""Deterministic offline 'LLM' used when no API key is configured (demo, CI, tests).
It is intentionally simple: it proves the *architecture* (routing, RLM, validation) without network access."""
from __future__ import annotations

import json
import re

_DOC = re.compile(r'<document id="([^"]+)" title="([^"]*)"[^>]*>(.*?)</document>', re.S)


def _question(user: str) -> str:
    m = re.search(r"<question>(.*?)</question>", user, re.S)
    return (m.group(1) if m else user).strip()


def mock_complete(task: str, system: str, user: str) -> str:
    q = _question(user).lower()
    if task == "route":
        if re.fullmatch(r"\W*(hi|hello|hey|thanks|thank you)\b.*", q):
            return json.dumps({"intent": "smalltalk", "plan": [], "standalone_question": q, "filters": {}, "reasoning": "greeting"})
        if re.search(r"\b(all|across|recurring|trends?|last year|summari[sz]e)\b", q) and "incident" in q or "root cause" in q:
            intent, plan = "deep_research", ["research"]
        elif re.search(r"\b(who is|employee|owner|on-?call|service catalog|ticket|incident records?|how many)\b", q):
            intent, plan = "enterprise_data", ["tools"]
        else:
            intent, plan = "knowledge_qa", ["retrieval"]
        return json.dumps({"intent": intent, "plan": plan, "standalone_question": _question(user), "filters": {}, "reasoning": "keyword routing (mock LLM)"})
    if task == "tool_select":
        calls = []
        if "create" in q and "ticket" in q:
            calls = [{"tool": "create_incident_ticket", "args": {"service": "payment-gateway", "title": _question(user)[:100], "severity": "SEV3"}}]
        elif re.search(r"who is|employee|on-?call|owner", q):
            calls = [{"tool": "employee_lookup", "args": {"query": _question(user)[:80]}}]
        elif "service" in q:
            calls = [{"tool": "service_catalog", "args": {}}]
        elif "incident" in q:
            calls = [{"tool": "incident_records", "args": {"limit": 50}}]
            if re.search(r"root cause|trend|how many|count|most", q):
                calls.append({"tool": "python_analysis", "args": {"op": "count_by", "field": "root_cause_category", "source": "last_tool"}})
        return json.dumps({"calls": calls})
    if task == "rlm_plan":
        return ""  # forces the deterministic fallback plan
    if task == "rlm_map":
        docs = _DOC.findall(user)
        if docs:
            return "\n".join(f"- {t.strip().replace(chr(10), ' ')[:220]} [{i}]" for i, _, t in docs)
        parts = re.findall(r"<partial>(.*?)</partial>", user, re.S)
        lines = list(dict.fromkeys(l for p in parts for l in p.splitlines() if l.strip()))
        return "\n".join(lines[:25])
    if task == "answer":
        out = ["Here is what the sources say (offline demo mode - no LLM key configured):"]
        m = re.search(r"<research_summary>(.*?)</research_summary>", user, re.S)
        if m:
            out.append(m.group(1).strip()[:1800])
        for i, t, text in _DOC.findall(user)[:3]:
            out.append(f"- {t}: {text.strip().replace(chr(10), ' ')[:240]} [{i}]")
        m = re.search(r"<tool_results>(.*?)</tool_results>", user, re.S)
        if m:
            out.append("Tool results: " + m.group(1).strip()[:900])
        if len(out) == 1:
            out.append("Hello! I'm Aura. Ask me about policies, runbooks, architecture, incidents or product specs.")
        out.append("\nHow I got this: routed by the supervisor, gathered evidence with the agents shown in the activity panel, then validated citations.")
        return "\n".join(out)
    return ""
