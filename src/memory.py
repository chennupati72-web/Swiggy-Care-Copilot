import re
from src.rag import get_embedder, cosine_sim

MAX_CONTEXT_TOKENS = 150

class Memory:
    def __init__(self, max_tokens: int = MAX_CONTEXT_TOKENS):
        self.max_tokens = max_tokens
        self.turns: list[dict] = []
        self.entities: dict[str, str] = {}

    def _estimate_tokens(self, text: str) -> int:
        return max(1, int(len(text.split()) * 1.3))

    def add_turn(self, role: str, content: str):
        m = re.search(r"\bORD\d{6}\b", content.upper())
        if m:
            self.entities["order_id"] = m.group(0)

        emb = get_embedder().encode([content])[0]
        self.turns.append({
            "role": role,
            "content": content,
            "tokens": self._estimate_tokens(content),
            "vector": emb,
        })

    def get_context(self, query: str) -> str:
        if not self.turns:
            return ""

        selected_indices = []
        used_tokens = 0

        # 1. Retain up to 2 most recent turns verbatim within token budget
        for idx in range(len(self.turns) - 1, max(-1, len(self.turns) - 3), -1):
            t_cost = self.turns[idx]["tokens"]
            if used_tokens + t_cost <= self.max_tokens:
                selected_indices.append(idx)
                used_tokens += t_cost

        # 2. Fill remaining budget via cosine-similarity recall over older turns
        older_indices = [i for i in range(len(self.turns)) if i not in selected_indices]
        if older_indices and used_tokens < self.max_tokens:
            q_vec = get_embedder().encode([query])[0]
            scored = [
                (cosine_sim(q_vec, self.turns[i]["vector"]), i)
                for i in older_indices
            ]
            scored.sort(reverse=True)
            for _, idx in scored:
                t_cost = self.turns[idx]["tokens"]
                if used_tokens + t_cost <= self.max_tokens:
                    selected_indices.append(idx)
                    used_tokens += t_cost

        selected_indices.sort()
        lines = [f"{self.turns[i]['role']}: {self.turns[i]['content']}" for i in selected_indices]
        return "\n".join(lines)
