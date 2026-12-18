import re

MIN_SCORE = 0.35  # Tune based on your 12 in-scope vs 3 out-of-scope scores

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
    m = re.search(r"Context:\n(\[([A-Z0-9_]+)\]\s*(.+))", prompt)
    if not m:
        return "No policy found for this question."
    tag, text = m.group(2), m.group(3).strip()
    # Clean markdown header if present
    lines = [ln.strip() for ln in text.splitlines() if not ln.startswith("#") and ln.strip()]
    body = " ".join(lines) if lines else text
    words = body.split()[:65]
    return f"{' '.join(words)} [{tag}]"
