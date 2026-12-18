import json
import re
import numpy as np
from sentence_transformers import SentenceTransformer

MODEL_NAME = "all-MiniLM-L6-v2"
_embedder = None

def get_embedder():
    global _embedder
    if _embedder is None:
        _embedder = SentenceTransformer(MODEL_NAME)
    return _embedder

def section_chunker(md_text: str) -> list[dict]:
    sections = re.split(r"(?=^## P\d{2})", md_text.strip(), flags=re.MULTILINE)
    chunks = []
    for sec in sections:
        sec = sec.strip()
        if sec.startswith("## P"):
            pid = sec.split()[1]  # e.g., P01
            chunks.append({"chunk_id": pid, "text": sec})
    return chunks

def fixed_size_chunker(md_text: str, size: int = 200) -> list[dict]:
    return [
        {"chunk_id": f"FIX_{i:03d}", "text": md_text[start:start + size]}
        for i, start in enumerate(range(0, len(md_text), size))
    ]

def cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    return float(np.dot(a, b) / denom) if denom > 0 else 0.0

def retrieve(query: str, k: int = 3, store_path: str = "data/processed/policy_store.json") -> list[dict]:
    with open(store_path, "r", encoding="utf-8") as f:
        store = json.load(f)
    q_vec = get_embedder().encode([query])[0]
    scored = []
    for item in store:
        score = cosine_sim(q_vec, np.array(item["vector"]))
        scored.append({"chunk_id": item["chunk_id"], "text": item["text"], "score": score})
    scored.sort(key=lambda x: x["score"], reverse=True)
    return scored[:k]
