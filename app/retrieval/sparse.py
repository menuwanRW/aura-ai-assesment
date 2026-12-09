"""Sparse (keyword / BM25-style) encoder.

Why our own instead of a library: Pinecone hybrid search needs a *sparse vector* ({indices, values}) per chunk.
We hash tokens into a 2^20 space and weight them with BM25 term saturation (documents) and IDF (queries).
Both sides are L2-normalised so sparse and dense scores live on the same [0,1] scale and the convex
combination  alpha*dense + (1-alpha)*sparse  is meaningful. The dot product of these vectors approximates BM25."""
from __future__ import annotations

import json
import math
import re
import zlib
from collections import Counter
from pathlib import Path

_TOKEN = re.compile(r"[a-z0-9]+")
STOP = {"the", "a", "an", "of", "to", "and", "or", "in", "on", "for", "is", "are", "was", "were", "be", "by", "with",
        "as", "at", "that", "this", "it", "from", "what", "which", "how", "did", "do", "does", "me", "my", "all"}
DIM = 1 << 20


def tokenize(text: str) -> list[str]:
    return [t for t in _TOKEN.findall(text.lower()) if t not in STOP and len(t) > 1]


def _idx(tok: str) -> int:
    return zlib.crc32(tok.encode()) % DIM


def _l2(d: dict[int, float]) -> dict[str, list]:
    norm = math.sqrt(sum(v * v for v in d.values())) or 1.0
    items = sorted(d.items())
    return {"indices": [k for k, _ in items], "values": [v / norm for _, v in items]}


class SparseEncoder:
    k1, b = 1.5, 0.75

    def __init__(self) -> None:
        self.df: dict[int, int] = {}
        self.n = 0
        self.avgdl = 1.0

    def fit(self, texts: list[str]) -> "SparseEncoder":
        self.n = len(texts)
        total = 0
        df: Counter = Counter()
        for t in texts:
            toks = tokenize(t)
            total += len(toks)
            df.update({_idx(x) for x in toks})
        self.df, self.avgdl = dict(df), (total / max(self.n, 1)) or 1.0
        return self

    def _idf(self, i: int) -> float:
        n_t = self.df.get(i, 0)
        return math.log(1 + (self.n - n_t + 0.5) / (n_t + 0.5))

    def encode_document(self, text: str) -> dict[str, list]:
        toks = tokenize(text)
        dl = len(toks) or 1
        w: dict[int, float] = {}
        for tok, tf in Counter(toks).items():
            w[_idx(tok)] = tf * (self.k1 + 1) / (tf + self.k1 * (1 - self.b + self.b * dl / self.avgdl))
        return _l2(w) if w else {"indices": [], "values": []}

    def encode_query(self, text: str) -> dict[str, list]:
        w = {_idx(t): self._idf(_idx(t)) for t in set(tokenize(text)) if _idx(t) in self.df}
        return _l2(w) if w else {"indices": [], "values": []}

    def save(self, path: Path) -> None:
        path.write_text(json.dumps({"df": self.df, "n": self.n, "avgdl": self.avgdl}))

    @classmethod
    def load(cls, path: Path) -> "SparseEncoder":
        raw = json.loads(path.read_text())
        enc = cls()
        enc.df, enc.n, enc.avgdl = {int(k): v for k, v in raw["df"].items()}, raw["n"], raw["avgdl"]
        return enc
