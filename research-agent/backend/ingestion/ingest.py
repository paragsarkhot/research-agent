"""
Main ingestion pipeline: fetch -> chunk -> embed -> upsert to Vectroid.
Run: python -m backend.ingestion.ingest --query "cancer detection" --max 500
"""
import argparse
import uuid
from backend.ingestion.arxiv_fetcher import fetch_papers
from backend.ingestion.embedder import embed_texts, chunk_text
from backend.db.local_db import upsert_chunks

def ingest(query: str, max_results: int = 100):
    print(f"Fetching {max_results} papers for: '{query}'")
    papers = fetch_papers(query, max_results)
    print(f"Fetched {len(papers)} papers. Chunking & embedding...")

    all_chunks = []
    all_metadata = []

    for paper in papers:
        tac = f"{paper['title']}. {paper['abstract']}"
        chunks = chunk_text(tac)
        for chunk in chunks:
            all_chunks.append(chunk)
            all_metadata.append({
                "paper_id": paper["id"],
                "title": paper["title"],
                "url": paper["url"],
                "published": paper["published"],
                "categories": paper["categories"],
                "text": chunk,
            })

    print(f"Total chunks: {len(all_chunks)}. Embedding...")
    embeddings = embed_texts(all_chunks)

    records = [
        {"id": str(uuid.uuid4()), "vector": emb, "metadata": meta}
        for emb, meta in zip(embeddings, all_metadata)
    ]

    upsert_chunks(records)
    print(f"Upserted {len(records)} chunks to Vectroid.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--query", type=str, default="machine learning")
    parser.add_argument("--max", type=int, default=100)
    args = parser.parse_args()
    ingest(args.query, args.max)
