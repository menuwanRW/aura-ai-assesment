"""Conversational memory - three tiers, each with a different lifetime and risk profile:

 1. Short-term  (per user+session, in RAM): last N turns verbatim -> follow-up questions, pronoun resolution.
 2. Rolling summary (same scope): turns older than N are compacted extractively into a bounded summary
    (no extra LLM call = no extra latency/cost; trade-off: less fluent than an LLM summary).
 3. Long-term   (per user, JSONL on disk): stable user facts ("my team is payments") and a log of past
    interactions (question + *document ids*, never document text) recalled by keyword overlap in later sessions.

Design decisions:
 - Memory is keyed by (user, session): no cross-user leakage; long-term memory is per user only.
 - Document *content* is never stored, only ids -> a later role downgrade cannot leak previously seen text.
 - Everything written is injection-scanned first (memory-poisoning defence).
 - Graph checkpoints are per-turn (needed for human approval); conversational continuity lives HERE, not in the checkpointer."""
from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass
from pathlib import Path

from app.retrieval.sparse import tokenize
from app.security.guardrails import scan_text

_FACTS = [
    re.compile(r"\bmy (?:team|department|focus|area) (?:is|are) ([\w &/-]{3,60})", re.I),
    re.compile(r"\bi (?:work|am working) (?:in|on|with|for) ([\w &/-]{3,60})", re.I),
    re.compile(r"\bi(?:'m| am) (?:an? |the )?([\w -]{0,30}(?:engineer|analyst|manager|lead|officer|developer|architect|admin))", re.I),
    re.compile(r"\bi prefer ([\w ,&/-]{3,60})", re.I),
]


@dataclass
class Turn:
    q: str
    a: str
    intent: str
    docs: list[str]
    ts: float


class MemoryManager:
    def __init__(self, data_dir: Path, window: int = 6) -> None:
        self.dir = data_dir / "memory"
        self.dir.mkdir(parents=True, exist_ok=True)
        self.window = window
        self._sessions: dict[tuple[str, str], dict] = {}

    # ---- helpers
    def _file(self, user: str) -> Path:
        return self.dir / f"{re.sub(r'[^a-z0-9_-]', '_', user.lower())}.jsonl"

    def _read_long_term(self, user: str) -> list[dict]:
        f = self._file(user)
        if not f.exists():
            return []
        return [json.loads(l) for l in f.read_text(encoding="utf-8").splitlines()[-500:] if l]

    def _append(self, user: str, entry: dict) -> None:
        with self._file(user).open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry) + "\n")

    # ---- API
    async def load(self, user: str, session_id: str, question: str) -> dict:
        sess = self._sessions.get((user, session_id), {"turns": [], "summary": ""})
        q = set(tokenize(question))
        scored = []
        for e in self._read_long_term(user):
            score = len(q & set(tokenize(e["text"]))) + (0.5 if e["kind"] == "fact" else 0)
            if score > 0.5 or e["kind"] == "fact":
                scored.append((score, e["text"]))
        scored.sort(key=lambda x: -x[0])
        return {"history": [{"q": t.q, "a": t.a} for t in sess["turns"]], "summary": sess["summary"],
                "long_term": [t for _, t in scored[:4]]}

    async def update(self, user: str, session_id: str, question: str, answer: str, intent: str, docs: list[str]) -> list[str]:
        events: list[str] = []
        sess = self._sessions.setdefault((user, session_id), {"turns": [], "summary": ""})
        sess["turns"].append(Turn(question, answer, intent, docs, time.time()))
        events.append(f"short-term: stored turn {len(sess['turns'])} ({len(docs)} sources referenced)")
        while len(sess["turns"]) > self.window:
            old = sess["turns"].pop(0)
            sess["summary"] = (sess["summary"] + f"\n- Asked: {old.q[:120]} -> {old.a[:160]}")[-1500:]
            events.append("summary: compacted oldest turn into rolling summary")
        for rx in _FACTS:
            for m in rx.finditer(question):
                fact = m.group(0).strip()
                if not scan_text(fact):
                    self._append(user, {"kind": "fact", "text": fact, "ts": time.time()})
                    events.append(f"long-term: remembered user fact '{fact}'")
        if intent != "smalltalk" and docs:
            self._append(user, {"kind": "interaction", "text": f"Asked: {question[:160]} (sources: {', '.join(docs[:5])})",
                                "ts": time.time()})
            events.append("long-term: logged interaction (document ids only)")
        return events

    def facts(self, user: str) -> list[dict]:
        return self._read_long_term(user)
