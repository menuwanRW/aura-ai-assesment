"""Build the corpus and (if configured) push it to Pinecone.   python -m scripts.ingest"""
import asyncio

from app.config import get_settings
from app.logging_conf import configure_logging
from app.retrieval.ingest import build_corpus, load_chunks, push_to_pinecone
from app.retrieval.sparse import SparseEncoder
from scripts.generate_docs import generate


async def main() -> None:
    configure_logging()
    s = get_settings()
    if not (s.data_path / "docs").exists():
        generate(s.data_dir)
    print(build_corpus(s))
    if s.pinecone_api_key:
        from app.retrieval.stores import PineconeStore
        n = await push_to_pinecone(PineconeStore(s), load_chunks(s), SparseEncoder.load(s.data_path / "bm25.json"))
        print(f"pushed {n} vectors to Pinecone index '{s.pinecone_index}'")
    else:
        print("PINECONE_API_KEY not set -> local hybrid index only")


if __name__ == "__main__":
    asyncio.run(main())
