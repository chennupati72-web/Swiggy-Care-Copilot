import os
import joblib
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

SEG_COLS = ["orders_last_90d", "avg_order_value_inr", "customer_tenure_days"]

def run_segmentation(
    clean_orders_path: str = "data/processed/orders_clean.csv",
    model_out: str = "models/segmenter.pkl",
    csv_out: str = "data/processed/customer_segments.csv",
) -> pd.DataFrame:
    df = pd.read_csv(clean_orders_path)

    # Deduplicate to customer level (1 row per customer_id)
    cust = (
        df.groupby("customer_id", as_index=False)
        .agg(
            orders_last_90d=("orders_last_90d", "first"),
            avg_order_value_inr=("avg_order_value_inr", "first"),
            customer_tenure_days=("customer_tenure_days", "first"),
            membership_level=("membership_level", "first"),
            city_tier=("city_tier", "first"),
            refund_rate=("refund_requested", "mean"),
            total_orders_in_sample=("order_id", "count"),
        )
    )

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(cust[SEG_COLS])

    print("=== K-Means Elbow & Silhouette Table (K = 2..6) ===")
    print(f"{'K':<4} | {'Inertia':<12} | {'Silhouette':<10}")
    print("-" * 32)
    for k in range(2, 7):
        km = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels = km.fit_predict(X_scaled)
        sil = silhouette_score(X_scaled, labels)
        print(f"{k:<4} | {km.inertia_:<12.2f} | {sil:<10.4f}")

    # Fit final K=3 model
    km3 = KMeans(n_clusters=3, random_state=42, n_init=10)
    cust["cluster_id"] = km3.fit_predict(X_scaled)

    # Assign deterministic business labels based on cluster centroids
    summary = cust.groupby("cluster_id")[SEG_COLS].mean()
    # Highest orders_last_90d -> Power_Frequent_Users
    # Highest avg_order_value_inr -> High_Ticket_Occasional
    # Lowest tenure -> New_Low_Frequency
    power_id = int(summary["orders_last_90d"].idxmax())
    high_aov_id = int(summary["avg_order_value_inr"].idxmax())
    remaining_ids = [c for c in [0, 1, 2] if c not in (power_id, high_aov_id)]
    new_id = remaining_ids[0]

    label_map = {
        power_id: "Frequent_Loyalists",
        high_aov_id: "High_AOV_Spenders",
        new_id: "New_Casual_Users",
    }
    cust["segment_name"] = cust["cluster_id"].map(label_map)

    print("\n=== K=3 Cluster Profile Summary ===")
    profile = cust.groupby(["cluster_id", "segment_name"]).agg(
        customers=("customer_id", "count"),
        mean_orders_90d=("orders_last_90d", "mean"),
        mean_aov_inr=("avg_order_value_inr", "mean"),
        mean_tenure_days=("customer_tenure_days", "mean"),
        refund_rate=("refund_rate", "mean"),
    )
    print(profile.round(2).to_markdown())

    os.makedirs(os.path.dirname(model_out), exist_ok=True)
    os.makedirs(os.path.dirname(csv_out), exist_ok=True)

    artifact = {
        "scaler": scaler,
        "kmeans": km3,
        "features": SEG_COLS,
        "label_map": label_map,
    }
    joblib.dump(artifact, model_out)
    cust.to_csv(csv_out, index=False)
    print(f"\nSaved {model_out} and {csv_out}")
    return cust

if __name__ == "__main__":
    run_segmentation()
