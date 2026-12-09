"""Dense embeddings. Pinecone Inference (multilingual-e5-large) in production; a deterministic feature-hashing
embedder as an offline / degraded-mode fallback (lexical-ish, but keeps the system alive when the vendor is down)."""
from __future__ import annotations

import asyncio
import math
import zlib

from app.retrieval.sparse import tokenize


def _norm(v: list[float]) -> list[float]:
    n = math.sqrt(sum(x * x for x in v)) or 1.0
    return [x / n for x in v]


class HashEmbedder:
    dim = 384

    def vec(self, text: str) -> list[float]:
        toks = tokenize(text)
        feats = toks + [f"{a}_{b}" for a, b in zip(toks, toks[1:])]
        v = [0.0] * self.dim
        for f in feats:
            h = zlib.crc32(f.encode())
            v[h % self.dim] += 1.0 if (h >> 16) & 1 else -1.0
        return _norm(v)

    async def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self.vec(t) for t in texts]

    async def embed_query(self, text: str) -> list[float]:
        return self.vec(text)


class PineconeEmbedder:
    dim = 1024  # multilingual-e5-large

    def __init__(self, pc, model: str) -> None:
        self.pc, self.model = pc, model

    async def _embed(self, texts: list[str], input_type: str) -> list[list[float]]:
        def run() -> list[list[float]]:
            out: list[list[float]] = []
            for i in range(0, len(texts), 90):
                r = self.pc.inference.embed(model=self.model, inputs=texts[i:i + 90],
                                            parameters={"input_type": input_type, "truncate": "END"})
                out.extend(_norm(list(e["values"])) for e in r)
            return out
        return await asyncio.to_thread(run)

    async def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return await self._embed(texts, "passage")

    async def embed_query(self, text: str) -> list[float]:
        return (await self._embed([text], "query"))[0]
