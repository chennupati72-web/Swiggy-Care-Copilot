import time
import joblib
import pandas as pd
import numpy as np
from src.features import build_features

MODEL_PATH = "models/model_v2.pkl"
_ARTIFACT = None

def _load_artifact() -> dict:
    global _ARTIFACT
    if _ARTIFACT is None:
        _ARTIFACT = joblib.load(MODEL_PATH)
    return _ARTIFACT

def get_risk_threshold() -> float:
    try:
        return float(_load_artifact()["threshold"])
    except FileNotFoundError:
        return 0.25

RISK_THRESHOLD = get_risk_threshold()

def _prepare_single_df(order_dict: dict) -> pd.DataFrame:
    df = pd.DataFrame([order_dict])
    if "is_high_value_order" not in df.columns:
        df["is_high_value_order"] = df["order_value_inr"] > 1000
    feat = build_features(df)
    feature_cols = _load_artifact()["feature_cols"]
    return feat[feature_cols]

def predict_one(order_dict: dict) -> float:
    """Predict refund probability for a single order dictionary."""
    artifact = _load_artifact()
    X_one = _prepare_single_df(order_dict)
    prob = artifact["model"].predict_proba(X_one)[0, 1]
    return float(prob)

def predict_batch(df: pd.DataFrame) -> np.ndarray:
    """Predict refund probabilities for a DataFrame of orders in one vectorized pass."""
    artifact = _load_artifact()
    work = df.copy()
    if "is_high_value_order" not in work.columns:
        work["is_high_value_order"] = work["order_value_inr"] > 1000
    feat = build_features(work)
    feature_cols = artifact["feature_cols"]
    return artifact["model"].predict_proba(feat[feature_cols])[:, 1]

if __name__ == "__main__":
    # Benchmark predict_one in a loop vs predict_batch on 200 rows
    sample_df = pd.read_csv("data/processed/orders_clean.csv").head(200)
    records = sample_df.drop(columns=["refund_requested"]).to_dict(orient="records")

    t0 = time.perf_counter()
    one_preds = [predict_one(r) for r in records]
    t_one_ms = (time.perf_counter() - t0) * 1000

    t1 = time.perf_counter()
    batch_preds = predict_batch(sample_df.drop(columns=["refund_requested"]))
    t_batch_ms = (time.perf_counter() - t1) * 1000

    max_diff = float(np.max(np.abs(np.array(one_preds) - batch_preds)))
    print(f"200-row loop predict_one : {t_one_ms:.2f} ms ({t_one_ms/200:.3f} ms/row)")
    print(f"200-row vectorized batch : {t_batch_ms:.2f} ms ({t_batch_ms/200:.3f} ms/row)")
    print(f"Speedup factor           : {t_one_ms / t_batch_ms:.1f}x")
    print(f"Max prediction diff      : {max_diff:.2e}")
