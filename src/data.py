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