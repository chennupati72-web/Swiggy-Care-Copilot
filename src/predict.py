import joblib
import pandas as pd
from src.features import build_features

RISK_THRESHOLD = 0.45  # Updated after running src.train threshold cost analysis

def _prepare_row(order_dict: dict, feature_cols: list[str]) -> pd.DataFrame:
    df = pd.DataFrame([order_dict])
    if "is_high_value_order" not in df.columns:
        df["is_high_value_order"] = df["order_value_inr"] > 1200
    feat = build_features(df)
    for col in feature_cols:
        if col not in feat.columns:
            feat[col] = 0
    return feat[feature_cols]

def predict_one(order_dict: dict, model_path: str = "models/model_v2.pkl") -> float:
    bundle = joblib.load(model_path)
    X = _prepare_row(order_dict, bundle["feature_cols"])
    return float(bundle["model"].predict_proba(X)[0, 1])

def predict_batch(df_orders: pd.DataFrame, model_path: str = "models/model_v2.pkl") -> list[float]:
    bundle = joblib.load(model_path)
    df = df_orders.copy()
    if "is_high_value_order" not in df.columns:
        df["is_high_value_order"] = df["order_value_inr"] > 1200
    feat = build_features(df)
    for col in bundle["feature_cols"]:
        if col not in feat.columns:
            feat[col] = 0
    X = feat[bundle["feature_cols"]]
    return bundle["model"].predict_proba(X)[:, 1].tolist()
