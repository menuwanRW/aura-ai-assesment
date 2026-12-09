"""Service container (built once at startup, shared by API and graph nodes)."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import structlog

from app.config import Settings, get_settings
from app.llm import LLMClient
from app.memory import MemoryManager
from app.retrieval.catalog import Catalog
from app.retrieval.hybrid import HybridRetriever
from app.retrieval.ingest import build_corpus, load_chunks, push_to_pinecone
from app.retrieval.sparse import SparseEncoder
from app.retrieval.stores import LocalStore
from app.security.rate_limit import RateLimiter
from app.tools.builtin import build_registry
from app.tools.mcp_client import MCPClient

log = structlog.get_logger()


@dataclass
class Services:
    settings: Settings
    llm: LLMClient
    memory: MemoryManager
    tools: Any
    mcp: MCPClient
    rate_limiter: RateLimiter
    catalog: Catalog = None
    retriever: HybridRetriever = None
    local_store: LocalStore = None
    pinecone_store: Any = None
    sparse: SparseEncoder = None
    graph: Any = None
    turns: dict = field(default_factory=dict)  # turn_id -> {user, session_id, run_id}

    def load_index(self) -> None:
        s = self.settings
        self.sparse = SparseEncoder.load(s.data_path / "bm25.json")
        self.catalog = Catalog(s.data_path / "catalog.json")
        self.local_store = LocalStore()
        self.local_store.load(load_chunks(s), self.sparse)
        self.retriever = HybridRetriever(s, self.catalog, self.sparse, self.local_store, self.pinecone_store)

    async def reindex(self) -> dict:
        stats = build_corpus(self.settings)
        self.load_index()
        if self.pinecone_store:
            stats["pinecone_vectors"] = await push_to_pinecone(self.pinecone_store, load_chunks(self.settings), self.sparse)
        return stats


_services: Services | None = None


def get_services() -> Services:
    if _services is None:
        raise RuntimeError("services not initialised")
    return _services


def set_services(s: Services | None) -> None:
    global _services
    _services = s


async def build_services(settings: Settings | None = None) -> Services:
    s = settings or get_settings()
    svc = Services(settings=s, llm=LLMClient(s), memory=MemoryManager(s.data_path), tools=build_registry(s.tool_timeout_s),
                   mcp=MCPClient(), rate_limiter=RateLimiter(s.rate_limit_capacity, s.rate_limit_refill_per_s))
    if s.pinecone_api_key:
        try:
            from app.retrieval.stores import PineconeStore
            svc.pinecone_store = PineconeStore(s)
        except Exception as exc:
            log.warning("pinecone_init_failed", error=str(exc))
    fresh = not (s.data_path / "chunks.jsonl").exists()
    if fresh:
        from scripts.generate_docs import generate
        if not (s.data_path / "docs").exists():
            generate(s.data_dir)
        build_corpus(s)
    svc.load_index()
    if fresh and svc.pinecone_store:
        try:
            await push_to_pinecone(svc.pinecone_store, load_chunks(s), svc.sparse)
        except Exception as exc:
            log.warning("pinecone_initial_upsert_failed", error=str(exc))
    from app.agents.graph import build_graph
    svc.graph = build_graph()
    return svc
