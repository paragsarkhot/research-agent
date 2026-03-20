"""
Local vector database using FAISS + JSON metadata store.
Drop-in replacement for Vectroid. Persists to disk at DB_PATH.
"""
import os
import json
import numpy as np
from pathlib import Path

DB_PATH = os.getenv("LOCAL_DB_PATH", "backend/db/data")
VECTORS_FILE = os.path.join(DB_PATH, "vectors.npy")
METADATA_FILE = os.path.join(DB_PATH, "metadata.json")

Path(DB_PATH).mkdir(parents=True, exist_ok=True)


def _load() -> tuple[np.ndarray | None, list[dict]]:
    vectors = np.load(VECTORS_FILE) if os.path.exists(VECTORS_FILE) else None
    metadata = json.loads(Path(METADATA_FILE).read_text()) if os.path.exists(METADATA_FILE) else []
    return vectors, metadata


def _save(vectors: np.ndarray, metadata: list[dict]):
    np.save(VECTORS_FILE, vectors)
    Path(METADATA_FILE).write_text(json.dumps(metadata))


def upsert_chunks(records: list[dict]):
    """Insert vector records. Each record: {id, vector, metadata}"""
    vectors, metadata = _load()

    new_vecs = np.array([r["vector"] for r in records], dtype=np.float32)
    new_meta = [{"id": r["id"], **r["metadata"]} for r in records]

    if vectors is None:
        vectors = new_vecs
    else:
        vectors = np.vstack([vectors, new_vecs])

    metadata.extend(new_meta)
    _save(vectors, metadata)
    print(f"[LocalDB] Upserted {len(records)} chunks. Total: {len(metadata)}")


def query_similar(vector: list[float], top_k: int = 20) -> list[dict]:
    """Return top-k most similar chunks using cosine similarity."""
    vectors, metadata = _load()

    if vectors is None or len(metadata) == 0:
        return []

    q = np.array(vector, dtype=np.float32)
    # Cosine similarity
    norms = np.linalg.norm(vectors, axis=1) * np.linalg.norm(q)
    norms = np.where(norms == 0, 1e-10, norms)
    scores = (vectors @ q) / norms

    top_indices = np.argsort(scores)[::-1][:top_k]
    return [
        {"score": float(scores[i]), "metadata": metadata[i]}
        for i in top_indices
    ]


def clear():
    """Wipe the local database."""
    for f in [VECTORS_FILE, METADATA_FILE]:
        if os.path.exists(f):
            os.remove(f)
    print("[LocalDB] Cleared.")


def stats() -> dict:
    vectors, metadata = _load()
    return {
        "total_chunks": len(metadata),
        "vector_shape": list(vectors.shape) if vectors is not None else None,
    }
