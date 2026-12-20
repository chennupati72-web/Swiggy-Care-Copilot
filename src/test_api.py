import os
import json
import time
import pandas as pd
from fastapi.testclient import TestClient
from app import app
from src.predict import predict_one, predict_batch

def main():
    os.makedirs("docs", exist_ok=True)
    client = TestClient(app)

    # 1. Health Check
    t0 = time.perf_counter()
    health_res = client.get("/health")
    health_ms = round((time.perf_counter() - t0) * 1000, 2)

    # 2. Load 3 real cleaned orders for /predict-risk tests
    df_clean = pd.read_csv("data/processed/orders_clean.csv")
    sample_orders = df_clean.drop(columns=["refund_requested"]).head(3).to_dict(orient="records")

    predict_logs = []
    for i, ord_payload in enumerate(sample_orders, 1):
        t0 = time.perf_counter()
        res = client.post("/predict-risk", json=ord_payload)
        elapsed_ms = round((time.perf_counter() - t0) * 1000, 2)
        predict_logs.append((i, ord_payload["order_id"], res.status_code, elapsed_ms, res.json()))

    # 3. 3 requests for /triage
    sample_tickets = [
        {"ticket_text": "My food arrived 55 minutes late and the tracker was stuck! order #ORD000012"},
        {"ticket_text": "Money got deducted from my UPI account twice but order failed."},
        {"ticket_text": "The biryani was cold and stale when delivered, very disappointed."},
    ]
    triage_logs = []
    for i, tk_payload in enumerate(sample_tickets, 1):
        t0 = time.perf_counter()
        res = client.post("/triage", json=tk_payload)
        elapsed_ms = round((time.perf_counter() - t0) * 1000, 2)
        triage_logs.append((i, tk_payload["ticket_text"], res.status_code, elapsed_ms, res.json()))

    # 4. 3 multi-turn requests for /ask (same session_id to verify memory)
    sample_asks = [
        {"session_id": "demo_sess_01", "message": "Check order details for ORD000001"},
        {"session_id": "demo_sess_01", "message": "Does it qualify for late delivery compensation?"},
        {"session_id": "demo_sess_01", "message": "How many business days do UPI refunds take?"},
    ]
    ask_logs = []
    for i, ask_payload in enumerate(sample_asks, 1):
        t0 = time.perf_counter()
        res = client.post("/ask", json=ask_payload)
        elapsed_ms = round((time.perf_counter() - t0) * 1000, 2)
        ask_logs.append((i, ask_payload, res.status_code, elapsed_ms, res.json()))

    # 5. Negative Validation Check (Empty Ticket -> HTTP 422)
    bad_res = client.post("/triage", json={"ticket_text": ""})

    # 6. Latency Benchmark: predict_one (loop of 100) vs predict_batch (100 rows)
    bench_df = df_clean.drop(columns=["refund_requested"]).head(100)
    bench_records = bench_df.to_dict(orient="records")

    t0 = time.perf_counter()
    for rec in bench_records:
        _ = predict_one(rec)
    one_total_ms = round((time.perf_counter() - t0) * 1000, 2)

    t0 = time.perf_counter()
    _ = predict_batch(bench_df)
    batch_total_ms = round((time.perf_counter() - t0) * 1000, 2)
    speedup = round(one_total_ms / max(batch_total_ms, 0.01), 1)

    # 7. Format and write docs/api_log.md
    lines = [
        "# FastAPI Endpoint Verification & Latency Benchmark Log",
        "",
        "## 1. Health Check (`GET /health`)",
        f"- **Status:** `{health_res.status_code}` | **Latency:** `{health_ms} ms`",
        "```json",
        json.dumps(health_res.json(), indent=2),
        "```",
        "",
        "## 2. Refund Risk Endpoint (`POST /predict-risk` — 3 Requests)",
    ]
    for idx, oid, code, ms, body in predict_logs:
        lines.extend([
            f"### Request {idx} (`order_id`: `{oid}` | HTTP `{code}` | `{ms} ms`)",
            "```json",
            json.dumps(body, indent=2),
            "```",
        ])

    lines.append("\n## 3. Ticket Triage Endpoint (`POST /triage` — 3 Requests)")
    for idx, txt, code, ms, body in triage_logs:
        lines.extend([
            f"### Request {idx} (HTTP `{code}` | `{ms} ms`)",
            f"- **Input:** `\"{txt}\"`",
            "```json",
            json.dumps(body, indent=2),
            "```",
        ])

    lines.append("\n## 4. Care Copilot Agent Endpoint (`POST /ask` — 3 Multi-Turn Requests)")
    for idx, payload, code, ms, body in ask_logs:
        lines.extend([
            f"### Turn {idx} (HTTP `{code}` | `{ms} ms`)",
            f"- **Request:** `{json.dumps(payload)}`",
            "```json",
            json.dumps({
                "reply": body["reply"],
                "tool_used": body["tool_used"],
                "active_entities": body["active_entities"],
            }, indent=2),
            "```",
        ])

    lines.extend([
        "",
        "## 5. Input Validation Guardrail Check",
        f"- **Empty `ticket_text` on `POST /triage`:** Returned HTTP `{bad_res.status_code}` (Pydantic `min_length=1` validation).",
        "",
        "## 6. Inference Latency Benchmark (100 Orders)",
        "",
        "| Inference Method | Batch Size | Total Time (ms) | Per-Order Avg (ms) | Speedup |",
        "| :--- | :--- | :--- | :--- | :--- |",
        f"| `predict_one()` (sequential loop) | 100 | `{one_total_ms}` | `{round(one_total_ms/100, 2)}` | `1.0x` |",
        f"| `predict_batch()` (vectorized DataFrame) | 100 | `{batch_total_ms}` | `{round(batch_total_ms/100, 2)}` | **`{speedup}x`** |",
        "",
        "**Takeaway:** `predict_batch()` avoids repeated `joblib.load()` disk I/O and single-row pandas overhead, achieving a substantial speedup for bulk scoring jobs.",
    ])

    with open("docs/api_log.md", "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    print("Generated docs/api_log.md successfully.")
    print(f"Benchmark (100 rows): predict_one = {one_total_ms} ms vs predict_batch = {batch_total_ms} ms ({speedup}x faster)")

if __name__ == "__main__":
    main()
