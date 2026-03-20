"""
Retrieval agent: embeds user query, fetches relevant chunks from Vectroid.
"""
from backend.ingestion.embedder import embed_texts
from backend.db.local_db import query_similar


def retrieve(query: str, top_k: int = 20) -> list[dict]:
    """Embed query and retrieve top-k relevant paper chunks."""
    vector = embed_texts([query])[0]
    matches = query_similar(vector, top_k=top_k)
    return matches
