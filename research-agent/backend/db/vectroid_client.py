"""
Vectroid vector database client.
Docs: https://vectroid.com/docs
Set VECTROID_API_KEY and VECTROID_INDEX_NAME in your .env
"""
import os
import requests
from typing import List, Dict

API_KEY = os.getenv("VECTROID_API_KEY", "")
INDEX_NAME = os.getenv("VECTROID_INDEX_NAME", "research-agent")
BASE_URL = os.getenv("VECTROID_BASE_URL", "https://api.vectroid.com")

HEADERS = {"Authorization": f"Bearer {API_KEY}", "Content-Type": "application/json"}


def upsert_chunks(records: List[Dict]):
    """Upsert vector records into Vectroid index."""
    payload = {"index": INDEX_NAME, "vectors": records}
    resp = requests.post(f"{BASE_URL}/upsert", json=payload, headers=HEADERS)
    resp.raise_for_status()
    return resp.json()


def query_similar(vector: List[float], top_k: int = 20) -> List[Dict]:
    """Query top-k similar chunks from Vectroid."""
    payload = {"index": INDEX_NAME, "vector": vector, "top_k": top_k}
    resp = requests.post(f"{BASE_URL}/query", json=payload, headers=HEADERS)
    resp.raise_for_status()
    return resp.json().get("matches", [])
