"""Ingestion: markdown docs -> section-aware chunks -> (chunks.jsonl, bm25.json, catalog.json) -> Pinecone."""
from __future__ import annotations

import json
import re
from pathlib import Path

import structlog

from app.config import Settings
from app.retrieval.sparse import SparseEncoder

log = structlog.get_logger()
MAX_CHARS = 900


def parse_front_matter(raw: str) -> tuple[dict, str]:
    m = re.match(r"^---\n(.*?)\n---\n(.*)$", raw, re.S)
    if not m:
        raise ValueError("missing front matter")
    meta = dict(line.split(": ", 1) for line in m.group(1).splitlines() if ": " in line)
    return meta, m.group(2)


def chunk_body(body: str) -> list[tuple[str, str]]:
    """Split on '## ' headings, then pack paragraphs up to MAX_CHARS. Returns (section, text)."""
    out: list[tuple[str, str]] = []
    for sec in re.split(r"(?m)^## ", body):
        if not sec.strip():
            continue
        title, _, text = sec.partition("\n")
        buf = ""
        for para in [p.strip() for p in text.split("\n\n") if p.strip()]:
            if buf and len(buf) + len(para) > MAX_CHARS:
                out.append((title.strip(), buf))
                buf = ""
            buf = f"{buf}\n\n{para}".strip()
        if buf:
            out.append((title.strip(), buf))
    return out


def build_corpus(settings: Settings) -> dict:
    root = settings.data_path
    chunks, docs = [], []
    for path in sorted((root / "docs").rglob("*.md")):
        meta, body = parse_front_matter(path.read_text(encoding="utf-8"))
        docs.append({k: meta[k] for k in ("doc_id", "title", "department", "document_type", "access_level", "created_date")})
        for i, (section, text) in enumerate(chunk_body(body)):
            m = {**meta, "created_int": int(meta["created_date"].replace("-", "")), "section": section,
                 "source": str(path.relative_to(root)), "chunk": i, "text": f"{section}: {text}"}
            chunks.append({"id": f"{meta['doc_id']}#{i}", "namespace": meta["department"], "text": m["text"], "metadata": m})
    sparse = SparseEncoder().fit([c["text"] for c in chunks])
    sparse.save(root / "bm25.json")
    (root / "chunks.jsonl").write_text("\n".join(json.dumps(c) for c in chunks), encoding="utf-8")
    (root / "catalog.json").write_text(json.dumps({"documents": docs}), encoding="utf-8")
    log.info("corpus_built", documents=len(docs), chunks=len(chunks))
    return {"documents": len(docs), "chunks": len(chunks)}


def load_chunks(settings: Settings) -> list[dict]:
    p = settings.data_path / "chunks.jsonl"
    return [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line]


async def push_to_pinecone(store, chunks: list[dict], sparse: SparseEncoder) -> int:
    by_ns: dict[str, list[dict]] = {}
    for c in chunks:
        by_ns.setdefault(c["namespace"], []).append(c)
    total = 0
    for ns, items in by_ns.items():
        dense = await store.embedder.embed_documents([c["text"] for c in items])
        records = [{"id": c["id"], "dense": d, "sparse": sparse.encode_document(c["text"]), "metadata": c["metadata"]}
                   for c, d in zip(items, dense)]
        await store.upsert(ns, records)
        total += len(records)
        log.info("pinecone_upserted", namespace=ns, vectors=len(records))
    return total
