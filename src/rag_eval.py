import os
from src.rag import (
    section_chunker,
    fixed_size_chunker,
    build_policy_store,
    retrieve,
)
from src.llm import answer_with_rag, MIN_SCORE

IN_SCOPE_QUERIES = [
    ("How much wallet credit do I get if my order is 45 minutes late?", "P01"),
    ("How many business days does a UPI refund take after approval?", "P02"),
    ("Within how many hours must I report a missing item from my delivery?", "P03"),
    ("What happens if I report cold or stale food within 1 hour of delivery?", "P04"),
    ("Money was deducted from my bank but the order was not confirmed, how long for automatic reversal?", "P05"),
    ("What is the maximum order amount allowed for Cash on Delivery?", "P06"),
    ("Is there a cancellation fee if I cancel my order after the restaurant accepts it?", "P07"),
    ("Can I apply two promo codes or combine a discount with wallet cashback?", "P08"),
    ("How do I change my registered mobile number in the app?", "P09"),
    ("What should I do if the app keeps crashing or freezing on my phone?", "P10"),
    ("How many orders in 90 days are required to get Gold membership benefits?", "P11"),
    ("When does an unresolved ticket get escalated to a senior care executive?", "P12"),
]

OUT_OF_SCOPE_QUERIES = [
    "Do you deliver groceries or medicines in tier-3 towns?",
    "How can a restaurant partner register on the merchant portal?",
    "What is the delivery partner's per-kilometer payout rate during rain?",
]

def evaluate_store(store_path: str, is_section: bool = True):
    hit1 = 0
    hit3 = 0
    rows = []
    for query, expected_pid in IN_SCOPE_QUERIES:
        hits = retrieve(query, k=3, store_path=store_path)
        if is_section:
            top1_match = hits[0]["chunk_id"] == expected_pid
            top3_match = any(h["chunk_id"] == expected_pid for h in hits)
        else:
            top1_match = expected_pid in hits[0]["text"]
            top3_match = any(expected_pid in h["text"] for h in hits)
        hit1 += int(top1_match)
        hit3 += int(top3_match)
        rows.append((query, expected_pid, hits[0]["chunk_id"], hits[0]["score"], [h["chunk_id"] for h in hits], top1_match, top3_match))
    return hit1 / len(IN_SCOPE_QUERIES), hit3 / len(IN_SCOPE_QUERIES), rows

def main():
    sec_store_path = "data/processed/policy_store.json"
    fix_store_path = "data/processed/policy_store_fixed_tmp.json"

    sec_chunks = build_policy_store(out_path=sec_store_path, chunk_fn=section_chunker)
    fix_chunks = build_policy_store(out_path=fix_store_path, chunk_fn=fixed_size_chunker)

    sec_h1, sec_h3, sec_rows = evaluate_store(sec_store_path, is_section=True)
    fix_h1, fix_h3, _ = evaluate_store(fix_store_path, is_section=False)

    print("=== CHUNKING STRATEGY COMPARISON ===")
    print("| Strategy | Num Chunks | Hit@1 (12 Qs) | Hit@3 (12 Qs) |")
    print("| :--- | :--- | :--- | :--- |")
    print(f"| Section Chunker (`P01`..`P12`) | {len(sec_chunks)} | {sec_h1:.2%} ({int(sec_h1*12)}/12) | {sec_h3:.2%} ({int(sec_h3*12)}/12) |")
    print(f"| Fixed-Size Chunker (200 chars) | {len(fix_chunks)} | {fix_h1:.2%} ({int(fix_h1*12)}/12) | {fix_h3:.2%} ({int(fix_h3*12)}/12) |")

    print(f"\n=== IN-SCOPE RAG EVALUATION (MIN_SCORE = {MIN_SCORE}) ===")
    print("| Expected | Top-1 ID | Top-1 Score | Top-3 IDs | Hit@1 | Grounded Answer |")
    print("| :--- | :--- | :--- | :--- | :--- | :--- |")
    in_scores = []
    for query, expected_pid, top1_id, score, top3_ids, h1, _ in sec_rows:
        in_scores.append(score)
        res = answer_with_rag(query, k=3, min_score=MIN_SCORE)
        print(f"| {expected_pid} | {top1_id} | {score:.4f} | {', '.join(top3_ids)} | {h1} | {res['answer']} |")

    print("\n=== OUT-OF-SCOPE ABSTENTION EVALUATION ===")
    print("| Query | Top-1 ID | Top-1 Score | Grounded Answer |")
    print("| :--- | :--- | :--- | :--- |")
    out_scores = []
    for query in OUT_OF_SCOPE_QUERIES:
        res = answer_with_rag(query, k=3, min_score=MIN_SCORE)
        out_scores.append(res["top_score"])
        print(f"| {query} | {res['retrieved_ids'][0]} | {res['top_score']:.4f} | {res['answer']} |")

    print(f"\nMin In-Scope Top-1 Score:  {min(in_scores):.4f}")
    print(f"Max Out-of-Scope Top-1 Score: {max(out_scores):.4f}")

    if os.path.exists(fix_store_path):
        os.remove(fix_store_path)

if __name__ == "__main__":
    main()
