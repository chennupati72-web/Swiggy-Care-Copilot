import pandas as pd
import numpy as np

def build_features(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame()

    # Retain identifiers and target
    out["order_id"] = df["order_id"]
    out["customer_id"] = df["customer_id"]
    if "refund_requested" in df.columns:
        out["refund_requested"] = df["refund_requested"]

    # Date-time features
    dt = pd.to_datetime(df["order_date"], format="mixed", dayfirst=True)
    out["order_month"] = dt.dt.month
    out["order_dayofweek"] = dt.dt.dayofweek
    out["is_weekend"] = (out["order_dayofweek"] >= 5).astype(int)

    # Numeric pass-throughs needed for modelling/segmentation
    num_cols = ["order_hour", "items_count", "order_value_inr", "delivery_distance_km",
                "promised_eta_min", "actual_delivery_min", "restaurant_rating",
                "customer_age", "customer_tenure_days", "orders_last_90d", "avg_order_value_inr"]
    for c in num_cols:
        out[c] = df[c]
    out["is_high_value_order"] = df["is_high_value_order"].astype(int)

    # Derived features
    out["delay_min"] = df["actual_delivery_min"] - df["promised_eta_min"]
    out["delay_ratio"] = out["delay_min"] / df["promised_eta_min"]
    out["value_per_item"] = df["order_value_inr"] / df["items_count"]

    # Binned distance_band covering full range (0.4 to 14 km)
    bins = [0, 3, 6, 10, np.inf]
    labels = ["short", "medium", "long", "very_long"]
    out["distance_band"] = pd.cut(df["delivery_distance_km"], bins=bins, labels=labels, include_lowest=True)

    # Ordinal encoding: Basic (0) < Silver (1) < Gold (2)
    mem_map = {"Basic": 0, "Silver": 1, "Gold": 2}
    out["membership_level_code"] = df["membership_level"].map(mem_map)

    # One-hot columns (fixed categories so single-row inference matches training columns)
    cat_specs = {
        "city_tier": ["Metro", "Tier-2"],
        "cuisine_category": ["North Indian", "South Indian", "Biryani", "Fast Food", "Desserts", "Chinese"],
        "payment_mode": ["UPI", "Card", "Cash on Delivery", "Wallet"],
        "weather": ["Clear", "Rain"],
        "distance_band": labels
    }
    for col, cats in cat_specs.items():
        s = pd.Categorical(out[col] if col in out else df[col], categories=cats)
        dummies = pd.get_dummies(s, prefix=col, dtype=int)
        out = pd.concat([out, dummies], axis=1)
        if col in out:
            out = out.drop(columns=[col])

    return out
if __name__ == "__main__":
    import os
    import src.data

    os.makedirs("data/processed", exist_ok=True)

    # 1. Load and audit raw orders
    raw_df = src.data.read_orders("data/raw/orders.csv")
    audit = src.data.audit_orders(raw_df)

    print("=== RAW DATA AUDIT ===")
    print("Shape:", audit["shape"])
    print("Duplicates:", audit["duplicates"])
    print("\nMissing values:\n", audit["missing"])
    print("\nData types:\n", audit["dtypes"])
    print("\nSummary statistics:\n", audit["describe"])

    # 2. Clean orders and save
    clean_df = src.data.clean_orders(raw_df)
    clean_df.to_csv("data/processed/orders_clean.csv", index=False)
    print(f"\nSaved data/processed/orders_clean.csv -> shape: {clean_df.shape}")

    # 3. Build features and save
    feat_df = build_features(clean_df)
    feat_df.to_csv("data/processed/orders_features.csv", index=False)
    print(f"Saved data/processed/orders_features.csv -> shape: {feat_df.shape}")

