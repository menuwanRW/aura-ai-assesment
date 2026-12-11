"""Hybrid retriever: dense + sparse (alpha-weighted), namespace fan-out, metadata/RBAC filtering, reranking,
and graceful degradation Pinecone -> local index."""
from __future__ import annotations

import asyncio

import structlog
from langsmith import traceable

from app.config import Settings
from app.retrieval.catalog import Catalog
from app.retrieval.sparse import SparseEncoder, tokenize
from app.retrieval.types import Hit, SearchResult
from app.security.rbac import User

log = structlog.get_logger()


def rerank(query: str, hits: list[Hit], top_k: int, per_doc: int = 2) -> list[Hit]:
    """Light cross-feature reranker: hybrid score + query-term coverage (text and title) + per-document diversity.
    Pluggable: swap for Pinecone's hosted bge-reranker or a cross-encoder without touching callers."""
    q = set(tokenize(query)) or {""}
    for h in hits:
        cov = len(q & set(tokenize(h.text))) / len(q)
        tcov = len(q & set(tokenize(h.metadata["title"]))) / len(q)
        h.score = 0.7 * h.score + 0.2 * cov + 0.1 * tcov
    hits = sorted(hits, key=lambda h: -h.score)
    out, per = [], {}
    for h in hits:
        if per.get(h.doc_id, 0) >= per_doc:
            continue
        per[h.doc_id] = per.get(h.doc_id, 0) + 1
        out.append(h)
    return out[:top_k]


def build_filter(user: User, document_type: str | None, since: str | None) -> dict:
    flt: dict = {"access_level": {"$in": user.access_levels}}  # RBAC enforced at the DB, not only in the prompt
    if document_type:
        flt["document_type"] = document_type
    if since:
        flt["created_int"] = {"$gte": int(since.replace("-", ""))}
    return flt


class HybridRetriever:
    def __init__(self, settings: Settings, catalog: Catalog, sparse: SparseEncoder, local_store, pinecone_store=None):
        self.s, self.catalog, self.sparse = settings, catalog, sparse
        self.backends = [b for b in (pinecone_store, local_store) if b is not None]

    @traceable(run_type="retriever", name="retrieval.hybrid_search",
               process_inputs=lambda i: {"query": i.get("query"), "department": i.get("department"),
                                         "document_type": i.get("document_type"), "since": i.get("since"),
                                         "user": getattr(i.get("user"), "username", None)},
               process_outputs=lambda o: {"backend": o.backend, "degraded": o.degraded,
                                          "hits": [h.to_dict(trim=100) for h in o.hits]})
    async def search(self, query: str, user: User, *, department: str | None = None,
                     document_type: str | None = None, since: str | None = None, top_k: int = 8) -> SearchResult:
        known = self.catalog.namespaces()
        namespaces = [department] if department in known else ([] if department else known)
        if not namespaces:
            return SearchResult([], self.backends[0].name if self.backends else "none")
        flt = build_filter(user, document_type, since)
        sparse_q = self.sparse.encode_query(query)
        alpha = self.s.hybrid_alpha
        note = ""
        for n, backend in enumerate(self.backends):
            try:
                dense = [x * alpha for x in await backend.embedder.embed_query(query)]
                sp = {"indices": sparse_q["indices"], "values": [v * (1 - alpha) for v in sparse_q["values"]]}
                per_ns = await asyncio.wait_for(
                    asyncio.gather(*(backend.query(ns, dense, sp, top_k * 2, flt) for ns in namespaces)),
                    timeout=self.s.retrieval_timeout_s)
                hits = rerank(query, [h for chunk in per_ns for h in chunk], top_k)
                if not hits and n < len(self.backends) - 1:
                    note = f"{backend.name} returned no results; fell back"
                    continue
                return SearchResult(hits, backend.name, degraded=n > 0, note=note)
                # return SearchResult(hits, backend.name, degraded=n > 0, note=note)
            except Exception as exc:  # vendor outage, timeout, auth... -> try next backend
                note = f"{backend.name} failed ({type(exc).__name__}); fell back"
                log.warning("retrieval_backend_failed", backend=backend.name, error=str(exc))
        return SearchResult([], "none", degraded=True, note="all retrieval backends failed")
