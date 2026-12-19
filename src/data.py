import pandas as pd
import numpy as np

def read_orders(path: str = "data/raw/orders.csv") -> pd.DataFrame:
    return pd.read_csv(path)

def read_tickets(path: str = "data/raw/tickets.csv") -> pd.DataFrame:
    return pd.read_csv(path)

def audit_orders(df: pd.DataFrame) -> dict:
    return {
        "shape": df.shape,
        "dtypes": df.dtypes.astype(str).to_dict(),
        "missing": df.isna().sum().to_dict(),
        "duplicates": int(df.duplicated().sum()),
        "describe": df.describe().to_markdown()
    }

def clean_orders(df: pd.DataFrame) -> pd.DataFrame:
    df = df.drop_duplicates(keep="first").copy()
    df["order_date"] = pd.to_datetime(df["order_date"], format="%d-%m-%Y")

    # Median imputation is robust against skew/outliers
    df["restaurant_rating"] = df["restaurant_rating"].fillna(df["restaurant_rating"].median())
    df["customer_age"] = df["customer_age"].fillna(df["customer_age"].median())

    q1 = df["order_value_inr"].quantile(0.25)
    q3 = df["order_value_inr"].quantile(0.75)
    iqr = q3 - q1
    upper_fence = q3 + 1.5 * iqr
    lower_fence = q1 - 1.5 * iqr
    df["is_high_value_order"] = (df["order_value_inr"] > upper_fence) | (df["order_value_inr"] < lower_fence)

    return df.reset_index(drop=True)
if __name__ == "__main__":
    import os
    from src.features import build_features

    os.makedirs("data/processed", exist_ok=True)
    raw_df = read_orders()
    audit = audit_orders(raw_df)

    print("=== DATA AUDIT ===")
    print("Shape:", audit["shape"])
    print("Duplicates:", audit["duplicates"])
    print("Missing values:", {k: v for k, v in audit["missing"].items() if v > 0})
    print("\nSummary Stats:\n", audit["describe"])

    clean_df = clean_orders(raw_df)
    clean_df.to_csv("data/processed/orders_clean.csv", index=False)

    feat_df = build_features(clean_df)
    feat_df.to_csv("data/processed/orders_features.csv", index=False)

    print(f"\nSaved data/processed/orders_clean.csv {clean_df.shape}")
    print(f"Saved data/processed/orders_features.csv {feat_df.shape}")
