import os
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
    md_text = md_text.replace("\r\n", "\n").strip()
    sections = re.split(r"(?=^(?:#+\s*)?P\d{2}\s*-)", md_text, flags=re.MULTILINE)
    chunks = []
    for sec in sections:
        sec = sec.strip()
        m = re.match(r"^(?:#+\s*)?(P\d{2})\s*-", sec)
        if m:
            chunks.append({"chunk_id": m.group(1), "text": sec})
    return chunks




def fixed_size_chunker(md_text: str, size: int = 200) -> list[dict]:
    return [
        {"chunk_id": f"FIX_{i:03d}", "text": md_text[start:start + size]}
        for i, start in enumerate(range(0, len(md_text), size))
    ]

def cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    return float(np.dot(a, b) / denom) if denom > 0 else 0.0

def build_policy_store(
    md_path: str = "data/raw/policies.md",
    out_path: str = "data/processed/policy_store.json",
    chunk_fn=section_chunker,
) -> list[dict]:
    with open(md_path, "r", encoding="utf-8") as f:
        md_text = f.read()
    chunks = chunk_fn(md_text)
    embeddings = get_embedder().encode([c["text"] for c in chunks])
    store = [
        {
            "chunk_id": c["chunk_id"],
            "text": c["text"],
            "vector": emb.tolist(),
        }
        for c, emb in zip(chunks, embeddings)
    ]
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(store, f, indent=2)
    return store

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
if __name__ == "__main__":
    store = build_policy_store()
    print(f"Built policy store with {len(store)} chunks -> data/processed/policy_store.json")
    for hit in retrieve("how long do upi refunds take", k=2):
        print(f"  {hit['chunk_id']} (score={hit['score']:.4f})")
