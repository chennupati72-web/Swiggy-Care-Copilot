import re
import pandas as pd
from src.rag import retrieve

def get_order_details(order_id: str) -> dict:
    """Look up cleaned order details by order_id (format ORD000000)."""
    if not re.fullmatch(r"ORD\d{6}", str(order_id)):
        return {"error": f"Malformed order ID: {order_id}. Expected ORD followed by 6 digits."}
    df = pd.read_csv("data/processed/orders_clean.csv")
    row = df[df["order_id"] == order_id]
    if row.empty:
        return {"error": f"Order {order_id} not found."}
    r = row.iloc[0]
    delay = int(r["actual_delivery_min"] - r["promised_eta_min"])
    return {
        "order_id": r["order_id"],
        "city": r["city"],
        "payment_mode": r["payment_mode"],
        "promised_eta_min": int(r["promised_eta_min"]),
        "actual_delivery_min": int(r["actual_delivery_min"]),
        "delay_min": delay,
        "order_value_inr": int(r["order_value_inr"]),
        "membership_level": r["membership_level"],
    }

def check_delay_compensation(order_id: str) -> dict:
    """Calculate late delivery compensation under Policy P01."""
    details = get_order_details(order_id)
    if "error" in details:
        return details
    delay = details["delay_min"]
    inr = 100 if delay >= 60 else (50 if delay >= 30 else 0)
    return {"order_id": order_id, "delay_min": delay, "compensation_inr": inr, "policy_id": "P01"}

def predict_refund_risk(order_id: str) -> dict:
    """Predict refund probability and risk flag using the trained model."""
    from src.predict import predict_one, RISK_THRESHOLD
    if not re.fullmatch(r"ORD\d{6}", str(order_id)):
        return {"error": f"Malformed order ID: {order_id}. Expected ORD followed by 6 digits."}
    df = pd.read_csv("data/processed/orders_clean.csv")
    row = df[df["order_id"] == order_id]
    if row.empty:
        return {"error": f"Order {order_id} not found."}
    order_dict = row.drop(columns=["refund_requested"]).iloc[0].to_dict()
    prob = predict_one(order_dict)
    return {"order_id": order_id, "refund_probability": round(prob, 4), "is_high_risk": prob >= RISK_THRESHOLD}

def search_policy(query: str) -> list[dict]:
    """Retrieve the top 3 matching care policy sections."""
    return retrieve(query, k=3)
