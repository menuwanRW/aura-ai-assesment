"""Vector store backends behind one tiny interface:  query(namespace, dense, sparse, top_k, filter) -> [Hit]

PineconeStore : production. Serverless index, metric=dotproduct (required for hybrid), one namespace per department.
LocalStore    : in-process hybrid index over the same chunks. Used for tests, offline demos and as the
                graceful-degradation fallback when Pinecone fails."""
from __future__ import annotations

import asyncio
import time

import structlog

from app.config import Settings
from app.retrieval.embeddings import HashEmbedder, PineconeEmbedder
from app.retrieval.sparse import SparseEncoder
from app.retrieval.types import Hit

log = structlog.get_logger()


def match_filter(meta: dict, flt: dict) -> bool:
    """Evaluates the Pinecone filter subset we use: equality, $in, $gte, $lte (implicit AND)."""
    for key, cond in flt.items():
        val = meta.get(key)
        if isinstance(cond, dict):
            if "$in" in cond and val not in cond["$in"]:
                return False
            if "$gte" in cond and not (val is not None and val >= cond["$gte"]):
                return False
            if "$lte" in cond and not (val is not None and val <= cond["$lte"]):
                return False
        elif val != cond:
            return False
    return True


class LocalStore:
    name = "local"

    def __init__(self) -> None:
        self.embedder = HashEmbedder()
        self._ns: dict[str, list[dict]] = {}

    def load(self, chunks: list[dict], sparse: SparseEncoder) -> None:
        self._ns.clear()
        for c in chunks:
            sp = sparse.encode_document(c["text"])
            self._ns.setdefault(c["namespace"], []).append({
                "id": c["id"], "text": c["text"], "metadata": c["metadata"],
                "dense": self.embedder.vec(c["text"]), "sparse": dict(zip(sp["indices"], sp["values"])),
            })

    async def query(self, namespace: str, dense: list[float], sparse: dict, top_k: int, flt: dict) -> list[Hit]:
        q_sparse = dict(zip(sparse.get("indices", []), sparse.get("values", [])))
        scored = []
        for r in self._ns.get(namespace, []):
            if not match_filter(r["metadata"], flt):
                continue
            s = sum(a * b for a, b in zip(dense, r["dense"])) + sum(v * r["sparse"].get(i, 0.0) for i, v in q_sparse.items())
            scored.append(Hit(r["id"], s, r["text"], r["metadata"]))
        scored.sort(key=lambda h: -h.score)
        return scored[:top_k]


class PineconeStore:
    name = "pinecone"

    def __init__(self, settings: Settings) -> None:
        from pinecone import Pinecone
        self.s = settings
        self.pc = Pinecone(api_key=settings.pinecone_api_key)
        self.embedder = PineconeEmbedder(self.pc, settings.embed_model)
        self._index = None

    def _ensure_index_sync(self):
        if self._index is None:
            from pinecone import ServerlessSpec
            if self.s.pinecone_index not in self.pc.list_indexes().names():
                self.pc.create_index(name=self.s.pinecone_index, dimension=self.embedder.dim, metric="dotproduct",
                                     spec=ServerlessSpec(cloud=self.s.pinecone_cloud, region=self.s.pinecone_region))
                while not self.pc.describe_index(self.s.pinecone_index).status["ready"]:
                    time.sleep(1)
            self._index = self.pc.Index(self.s.pinecone_index)
        return self._index

    async def upsert(self, namespace: str, records: list[dict]) -> None:
        def run() -> None:
            idx = self._ensure_index_sync()
            for i in range(0, len(records), 100):
                idx.upsert(namespace=namespace, vectors=[
                    {"id": r["id"], "values": r["dense"], "sparse_values": r["sparse"], "metadata": r["metadata"]}
                    for r in records[i:i + 100]])
        await asyncio.to_thread(run)

    async def query(self, namespace: str, dense: list[float], sparse: dict, top_k: int, flt: dict) -> list[Hit]:
        def run():
            kwargs = dict(vector=dense, top_k=top_k, namespace=namespace, filter=flt, include_metadata=True)
            if sparse.get("indices"):
                kwargs["sparse_vector"] = sparse
            return self._ensure_index_sync().query(**kwargs)
        res = await asyncio.to_thread(run)
        return [Hit(m["id"], float(m["score"]), m["metadata"].get("text", ""), dict(m["metadata"])) for m in res["matches"]]
