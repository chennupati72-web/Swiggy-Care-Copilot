import os
import joblib
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

SEED = 42
SEG_COLS = ["orders_last_90d", "avg_order_value_inr", "customer_tenure_days"]

def run_segmentation(orders_path: str = "data/processed/orders_clean.csv"):
    os.makedirs("models", exist_ok=True)
    os.makedirs("data/processed", exist_ok=True)

    df = pd.read_csv(orders_path)
    cust = df.groupby("customer_id", as_index=False)[SEG_COLS].first()

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(cust[SEG_COLS])

    eval_rows = []
    best_k, best_sil, best_km = 3, -1.0, None
    for k in range(2, 7):
        km = KMeans(n_clusters=k, random_state=SEED, n_init=10)
        labels = km.fit_predict(X_scaled)
        sil = silhouette_score(X_scaled, labels)
        eval_rows.append({"K": k, "Inertia": round(km.inertia_, 2), "Silhouette": round(sil, 4)})
        if k == 3:  # K=3 matches the 3 behavioral archetypes in the customer base
            best_k, best_sil, best_km = k, sil, km

    cust["cluster"] = best_km.predict(X_scaled)
    profiles = cust.groupby("cluster")[SEG_COLS].mean().round(1)

    # Assign descriptive names based on cluster centroids
    name_map = {}
    for cid, row in profiles.iterrows():
        if row["orders_last_90d"] >= 10:
            name_map[cid] = "Frequent Everyday Loyalists"
        elif row["avg_order_value_inr"] >= 550:
            name_map[cid] = "High-Basket Occasional Spenders"
        else:
            name_map[cid] = "New / Low-Frequency Users"

    cust["segment_name"] = cust["cluster"].map(name_map)
    cust.to_csv("data/processed/customer_segments.csv", index=False)

    joblib.dump({"scaler": scaler, "kmeans": best_km, "name_map": name_map, "cols": SEG_COLS}, "models/segmenter.pkl")

    eval_df = pd.DataFrame(eval_rows)
    profiles["segment_name"] = profiles.index.map(name_map)
    profiles["customer_count"] = cust.groupby("cluster").size()
    return eval_df, profiles

if __name__ == "__main__":
    eval_df, profiles = run_segmentation()
    print("=== K-MEANS EVALUATION (K=2..6) ===")
    print(eval_df.to_markdown(index=False))
    print("\n=== CHOSEN K=3 CLUSTER PROFILES ===")
    print(profiles.to_markdown())
