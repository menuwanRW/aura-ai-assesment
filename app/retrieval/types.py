from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class Hit:
    id: str
    score: float
    text: str
    metadata: dict = field(default_factory=dict)

    @property
    def doc_id(self) -> str:
        return self.metadata["doc_id"]

    def to_dict(self, trim: int | None = None) -> dict:
        m = self.metadata
        return {
            "id": self.id, "doc_id": m["doc_id"], "title": m["title"], "department": m["department"],
            "document_type": m["document_type"], "access_level": m["access_level"], "date": m["created_date"],
            "section": m.get("section", ""), "score": round(self.score, 4),
            "text": self.text[:trim] if trim else self.text,
        }


@dataclass
class SearchResult:
    hits: list[Hit]
    backend: str
    degraded: bool = False
    note: str = ""
