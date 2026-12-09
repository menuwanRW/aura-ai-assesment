"""Document catalog = metadata only (no text). It is what the RLM 'explores' instead of loading documents,
and what the supervisor uses to learn valid filter values. Always filtered by the caller's clearance."""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

from app.security.rbac import User


class Catalog:
    def __init__(self, path: Path) -> None:
        self.docs: list[dict] = json.loads(path.read_text())["documents"] if path.exists() else []

    def namespaces(self) -> list[str]:
        return sorted({d["department"] for d in self.docs})

    def visible(self, user: User) -> list[dict]:
        return [d for d in self.docs if d["access_level"] in user.access_levels]

    def list(self, user: User, department=None, document_type=None, since=None) -> list[dict]:
        return [d for d in self.visible(user)
                if (not department or d["department"] == department)
                and (not document_type or d["document_type"] == document_type)
                and (not since or d["created_date"] >= since)]

    def summary(self, user: User) -> dict:
        v = self.visible(user)
        dates = sorted(d["created_date"] for d in v)
        return {
            "total_documents": len(v),
            "departments": dict(Counter(d["department"] for d in v)),
            "document_types": dict(Counter(d["document_type"] for d in v)),
            "date_range": [dates[0], dates[-1]] if dates else [],
        }
