import re
from src.rag import retrieve

MIN_SCORE = 0.35

def build_prompt(query: str, chunks: list[dict], history: str = "") -> str:
    ctx_lines = [f"[{c['chunk_id']}] {c['text']}" for c in chunks]
    context_block = "\n".join(ctx_lines) if ctx_lines else "INSUFFICIENT_CONTEXT"
    return f"""Goal: Answer the customer care query accurately using only the provided context.

Context:
{context_block}

History:
{history}

Constraint: Answer only from the context, cite the policy ID in square brackets (e.g. [P01]), say so plainly when the context does not contain the answer, and keep the answer under 80 words.

Format: Direct answer followed by [SOURCE_TAG].

Example:
Query: How long do UPI refunds take?
Answer: Approved UPI refunds take 2 to 3 business days from the date of approval [P02].

Query: What is the capital of Australia?
Answer: No policy found for this question.

User Query: {query}"""

def mock_llm(prompt: str) -> str:
    if "INSUFFICIENT_CONTEXT" in prompt:
        return "No policy found for this question."
    m = re.search(r"Context:\n(\[([A-Z0-9_]+)\]\s*(.+))", prompt, flags=re.DOTALL)
    if not m:
        return "No policy found for this question."
    first_chunk = m.group(1).split("\n[P")[0]
    tag = m.group(2)
    lines = [ln.strip() for ln in first_chunk.splitlines() if ln.strip()]
    body_lines = [ln for ln in lines[1:] if not ln.startswith("#")]
    body = " ".join(body_lines) if body_lines else lines[0]
    words = body.split()[:65]
    return f"{' '.join(words)} [{tag}]"

def answer_with_rag(query: str, k: int = 3, min_score: float = MIN_SCORE, history: str = "") -> dict:
    hits = retrieve(query, k=k)
    if not hits or hits[0]["score"] < min_score:
        prompt = build_prompt(query, [], history=history)
        return {
            "query": query,
            "top_score": hits[0]["score"] if hits else 0.0,
            "retrieved_ids": [h["chunk_id"] for h in hits],
            "answer": mock_llm(prompt),
        }
    prompt = build_prompt(query, hits, history=history)
    return {
        "query": query,
        "top_score": hits[0]["score"],
        "retrieved_ids": [h["chunk_id"] for h in hits],
        "answer": mock_llm(prompt),
    }

if __name__ == "__main__":
    print(answer_with_rag("How long do UPI refunds take?"))
    print(answer_with_rag("What is the capital of Australia?"))

