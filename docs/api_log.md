# FastAPI Endpoint Verification & Latency Benchmark Log

## 1. Health Check (`GET /health`)
- **Status:** `200` | **Latency:** `56.36 ms`
```json
{
  "status": "ok",
  "model_version": "v2"
}
```

## 2. Refund Risk Endpoint (`POST /predict-risk` — 3 Requests)
### Request 1 (`order_id`: `ORD001627` | HTTP `200` | `298.9 ms`)
```json
{
  "order_id": "ORD001627",
  "refund_probability": 0.7815,
  "risk_threshold": 0.45,
  "high_risk": true
}
```
### Request 2 (`order_id`: `ORD001259` | HTTP `200` | `81.89 ms`)
```json
{
  "order_id": "ORD001259",
  "refund_probability": 0.2283,
  "risk_threshold": 0.45,
  "high_risk": false
}
```
### Request 3 (`order_id`: `ORD003630` | HTTP `200` | `81.56 ms`)
```json
{
  "order_id": "ORD003630",
  "refund_probability": 0.1253,
  "risk_threshold": 0.45,
  "high_risk": false
}
```

## 3. Ticket Triage Endpoint (`POST /triage` — 3 Requests)
### Request 1 (HTTP `200` | `108.67 ms`)
- **Input:** `"My food arrived 55 minutes late and the tracker was stuck! order #ORD000012"`
```json
{
  "category": "late_delivery",
  "confidence": 0.7564
}
```
### Request 2 (HTTP `200` | `17.76 ms`)
- **Input:** `"Money got deducted from my UPI account twice but order failed."`
```json
{
  "category": "payment_failure",
  "confidence": 0.7331
}
```
### Request 3 (HTTP `200` | `17.31 ms`)
- **Input:** `"The biryani was cold and stale when delivered, very disappointed."`
```json
{
  "category": "food_quality",
  "confidence": 0.4104
}
```

## 4. Care Copilot Agent Endpoint (`POST /ask` — 3 Multi-Turn Requests)
### Turn 1 (HTTP `200` | `2976.99 ms`)
- **Request:** `{"session_id": "demo_sess_01", "message": "Check order details for ORD000001"}`
```json
{
  "reply": "Order ORD000001 (Bengaluru, UPI) had a promised ETA of 31 min and arrived in 60 min (delay: 29 min, value: 334 INR).",
  "tool_used": "get_order_details",
  "active_entities": {
    "order_id": "ORD000001"
  }
}
```
### Turn 2 (HTTP `200` | `74.42 ms`)
- **Request:** `{"session_id": "demo_sess_01", "message": "Does it qualify for late delivery compensation?"}`
```json
{
  "reply": "Order ORD000001 had a delay of 29 min (under the 30-minute threshold), so no late-delivery credit applies [P01].",
  "tool_used": "check_delay_compensation",
  "active_entities": {
    "order_id": "ORD000001"
  }
}
```
### Turn 3 (HTTP `200` | `156.37 ms`)
- **Request:** `{"session_id": "demo_sess_01", "message": "How many business days do UPI refunds take?"}`
```json
{
  "reply": "Approved refunds go back to the original payment method. Wallet refunds are instant, UPI refunds take 2 to 3 business days, and card refunds take 5 to 7 business days. Refund timelines start when the refund is approved, not when the order was placed. [P02]",
  "tool_used": "search_policy",
  "active_entities": {
    "order_id": "ORD000001"
  }
}
```

## 5. Input Validation Guardrail Check
- **Empty `ticket_text` on `POST /triage`:** Returned HTTP `422` (Pydantic `min_length=1` validation).

## 6. Inference Latency Benchmark (100 Orders)

| Inference Method | Batch Size | Total Time (ms) | Per-Order Avg (ms) | Speedup |
| :--- | :--- | :--- | :--- | :--- |
| `predict_one()` (sequential loop) | 100 | `6716.38` | `67.16` | `1.0x` |
| `predict_batch()` (vectorized DataFrame) | 100 | `86.07` | `0.86` | **`78.0x`** |

**Takeaway:** `predict_batch()` avoids repeated `joblib.load()` disk I/O and single-row pandas overhead, achieving a substantial speedup for bulk scoring jobs.
