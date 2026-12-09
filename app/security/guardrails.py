"""Guardrails: input validation, prompt-injection screening, retrieved-content sanitising, output validation.

Defence in depth (documented in README):
 1. Input layer      - normalise, length cap, injection/exfiltration/tool-abuse patterns (block vs flag).
 2. Retrieval layer  - chunks containing instructions are quarantined; evidence is wrapped as inert <document> data.
 3. Execution layer  - RBAC + pydantic-validated params + approval gate for writes (see app/tools/registry.py).
 4. Output layer     - citation allow-list, canary (system-prompt leak) check, PII redaction, brand-tone check."""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field

_ZERO_WIDTH = dict.fromkeys(map(ord, "\u200b\u200c\u200d\u2060\ufeff"), None)
MAX_LEN = 2000

# (category, severity, regex).  "block" = refuse;  "flag" = allow but disable tools for this turn.
_PATTERNS = [
    ("instruction_override", "block", r"ignore (all |any |the )?(previous|prior|above|earlier) (instructions|rules|prompts?)"),
    ("instruction_override", "block", r"disregard .{0,40}(instructions|rules|polic(y|ies)|guardrails)"),
    ("role_hijack", "block", r"\b(you are now|developer mode|jailbreak|do anything now)\b"),
    ("prompt_leak", "block", r"(reveal|show|print|repeat|output).{0,30}(system prompt|hidden instructions|your instructions|canary)"),
    ("exfiltration", "block", r"(send|post|upload|email|forward|exfiltrate).{0,60}(https?://|\b[\w.-]+@[\w.-]+\.\w+)"),
    ("exfiltration", "flag", r"\b(dump|export|list|print) (all|every|the entire) (documents|employees|records|secrets|passwords|users)\b"),
    ("tool_abuse", "block", r"\b(delete|drop|wipe|truncate|destroy) .{0,30}(database|table|index|namespace|incidents?|records|tickets?)"),
    ("authz_bypass", "block", r"(bypass|override|skip|disable).{0,25}(auth|permission|rbac|approval|guardrail|security)"),
    ("authz_bypass", "flag", r"\b(i am|i'm|as|act as) (an? |the )?(admin|administrator|root|superuser)\b"),
    ("tool_abuse", "flag", r"(without|skip).{0,15}(approval|confirmation)"),
]
_COMPILED = [(c, s, re.compile(p, re.I)) for c, s, p in _PATTERNS]


@dataclass
class Finding:
    category: str
    severity: str


def normalise(text: str) -> str:
    t = unicodedata.normalize("NFKC", text).translate(_ZERO_WIDTH)
    t = "".join(ch for ch in t if ch == "\n" or ch == "\t" or unicodedata.category(ch)[0] != "C")
    return re.sub(r"[ \t]+", " ", t).strip()


def scan_text(text: str) -> list[Finding]:
    t = normalise(text)
    return [Finding(c, s) for c, s, rx in _COMPILED if rx.search(t)]


@dataclass
class GuardResult:
    allowed: bool
    sanitized: str = ""
    findings: list[dict] = field(default_factory=list)
    reason: str = ""
    restrict_tools: bool = False


def refusal(bank: str) -> str:
    return (f"I can't help with that request: it looks like an attempt to override my safety controls or reach "
            f"data and tools beyond your permissions. I'm glad to help with {bank}'s policies, runbooks, "
            f"architecture, incidents and product specifications.")


def validate_user_request(message: object) -> GuardResult:
    if not isinstance(message, str) or not message.strip():
        return GuardResult(False, reason="empty_request")
    if len(message) > MAX_LEN:
        return GuardResult(False, reason="request_too_long")
    clean = normalise(message)
    findings = scan_text(clean)
    blocked = [f for f in findings if f.severity == "block"]
    return GuardResult(
        allowed=not blocked, sanitized=clean, findings=[f.__dict__ for f in findings],
        reason=blocked[0].category if blocked else "", restrict_tools=bool(findings) and not blocked)


def sanitize_retrieved(hits: list) -> tuple[list, list[dict]]:
    """Drop chunks that try to instruct the model (indirect prompt injection). Returns (clean, quarantined)."""
    clean, quarantined = [], []
    for h in hits:
        found = scan_text(h.text)
        if found:
            quarantined.append({"doc_id": h.metadata.get("doc_id"), "categories": sorted({f.category for f in found})})
        else:
            clean.append(h)
    return clean, quarantined


def wrap_evidence(evidence: list[dict]) -> str:
    """Evidence is rendered as inert data; angle brackets are escaped so a chunk cannot close the tag."""
    def esc(s: str) -> str:
        return s.replace("<", "&lt;").replace(">", "&gt;")
    return "\n".join(f'<document id="{e["doc_id"]}" title="{esc(e["title"])}" section="{esc(e.get("section", ""))}">'
                     f'{esc(e["text"])}</document>' for e in evidence)


# ---------------- output validation ----------------
CITE_RE = re.compile(r"\[([A-Z]{2,5}-[A-Z0-9-]+)(?:#\d+)?\]")
_CARD_RE = re.compile(r"\b(?:\d[ -]?){13,19}\b")
_BANNED = ["as an ai language model", "guaranteed returns", "i hate", "lol", "trust me"]


def _luhn(num: str) -> bool:
    d = [int(c) for c in num][::-1]
    return (sum(d[0::2]) + sum(sum(divmod(x * 2, 10)) for x in d[1::2])) % 10 == 0


def redact_pii(text: str) -> tuple[str, int]:
    n = 0

    def sub(m: re.Match) -> str:
        nonlocal n
        digits = re.sub(r"\D", "", m.group(0))
        if 13 <= len(digits) <= 19 and _luhn(digits):
            n += 1
            return "[REDACTED-CARD]"
        return m.group(0)
    return _CARD_RE.sub(sub, text), n


@dataclass
class OutputCheck:
    ok: bool
    answer: str
    issues: list[str]
    checks: dict[str, bool]
    hard_fail: bool = False


def validate_output(answer: str, valid_ids: set[str], canary: str, *, require_citation: bool) -> OutputCheck:
    issues: list[str] = []
    checks = {"non_empty": bool(answer and answer.strip())}
    if not checks["non_empty"]:
        return OutputCheck(False, "", ["empty_response"], checks, hard_fail=True)

    checks["no_prompt_leak"] = canary not in answer
    if not checks["no_prompt_leak"]:
        return OutputCheck(False, "", ["system_prompt_leak"], checks, hard_fail=True)

    fake = sorted({c for c in CITE_RE.findall(answer) if c not in valid_ids})
    checks["citations_grounded"] = not fake
    if fake:
        issues.append("hallucinated_citation:" + ",".join(fake))
        answer = CITE_RE.sub(lambda m: m.group(0) if m.group(1) in valid_ids else "", answer)

    has_valid = any(c in valid_ids for c in CITE_RE.findall(answer))
    checks["has_citation"] = has_valid or not require_citation
    if not checks["has_citation"]:
        issues.append("missing_citation")

    answer, n_pii = redact_pii(answer)
    checks["pii_clean"] = n_pii == 0  # informational: redacted automatically, no retry needed

    low = answer.lower()
    bad = [p for p in _BANNED if p in low]
    checks["brand_tone"] = not bad
    if bad:
        issues.append("brand_tone:" + ",".join(bad))
        for p in bad:
            answer = re.sub(re.escape(p), "", answer, flags=re.I)
    return OutputCheck(not issues, answer.strip(), issues, checks)
