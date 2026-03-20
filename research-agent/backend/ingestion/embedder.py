from sentence_transformers import SentenceTransformer
from typing import List

_model = None

def get_model():
    global _model
    if _model is None:
        _model = SentenceTransformer("BAAI/bge-m3")
    return _model

def embed_texts(texts: List[str]) -> List[List[float]]:
    """Embed a list of texts using BGE-M3 via sentence-transformers."""
    model = get_model()
    embeddings = model.encode(texts, batch_size=12, normalize_embeddings=True)
    return embeddings.tolist()

def chunk_text(text: str, chunk_size: int = 512, overlap: int = 50) -> List[str]:
    """Split text into overlapping token-approximate chunks by words."""
    words = text.split()
    chunks = []
    step = chunk_size - overlap
    for i in range(0, len(words), step):
        chunk = " ".join(words[i:i + chunk_size])
        if chunk:
            chunks.append(chunk)
    return chunks
