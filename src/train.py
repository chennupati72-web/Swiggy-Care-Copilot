import os
import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, GridSearchCV, RandomizedSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    confusion_matrix,
)

DROP_COLS = ["order_id", "customer_id", "refund_requested"]
THRESHOLDS = [0.15, 0.25, 0.35, 0.45, 0.55]
FP_COST = 15
FN_COST = 120


def eval_metrics(y_true: np.ndarray, y_prob: np.ndarray, threshold: float = 0.5) -> dict:
    y_pred = (y_prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    total_cost = FP_COST * fp + FN_COST * fn
    return {
        "roc_auc": roc_auc_score(y_true, y_prob),
        "pr_auc": average_precision_score(y_true, y_prob),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "cost_inr": int(total_cost),
    }


def run_training(
    features_path: str = "data/processed/orders_features.csv",
    clean_path: str = "data/processed/orders_clean.csv",
):
    feat_df = pd.read_csv(features_path)
    clean_df = pd.read_csv(clean_path)

    feature_cols = [c for c in feat_df.columns if c not in DROP_COLS]
    X = feat_df[feature_cols]
    y = feat_df["refund_requested"].to_numpy()

    # 80/20 stratified split with random_state=42
    idx_train, idx_test = train_test_split(
        np.arange(len(feat_df)), test_size=0.20, stratify=y, random_state=42
    )
    X_train, X_test = X.iloc[idx_train], X.iloc[idx_test]
    y_train, y_test = y[idx_train], y[idx_test]
    clean_test = clean_df.iloc[idx_test].reset_index(drop=True)

    print(f"Train shape: {X_train.shape}, Test shape: {X_test.shape}")
    print(f"Train positive rate: {y_train.mean():.4f}, Test positive rate: {y_test.mean():.4f}\n")

    # 1. Baseline Models
    lr_pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(max_iter=1000, random_state=42)),
    ])
    rf_base = RandomForestClassifier(
        n_estimators=200, oob_score=True, random_state=42, n_jobs=-1
    )
    xgb_base = XGBClassifier(
        n_estimators=200,
        learning_rate=0.05,
        max_depth=4,
        subsample=0.8,
        colsample_bytree=0.8,
        eval_metric="logloss",
        random_state=42,
    )

    models = {
        "LogisticRegression": lr_pipe,
        "RandomForest_Base": rf_base,
        "XGBoost_Base": xgb_base,
    }

    print("=== Baseline Model Comparison (Threshold = 0.50) ===")
    rows = []
    for name, model in models.items():
        model.fit(X_train, y_train)
        probs = model.predict_proba(X_test)[:, 1]
        m = eval_metrics(y_test, probs, threshold=0.50)
        m["model"] = name
        if hasattr(model, "oob_score_"):
            print(f"RandomForest OOB Score: {model.oob_score_:.4f}")
        rows.append(m)

    base_summary = pd.DataFrame(rows)[
        ["model", "roc_auc", "pr_auc", "precision", "recall", "f1", "fp", "fn", "cost_inr"]
    ]
    print(base_summary.round(4).to_markdown(index=False))

    # Save v1 baseline artifact (XGBoost_Base)
    os.makedirs("models", exist_ok=True)
    joblib.dump(
        {"model": xgb_base, "feature_cols": feature_cols, "threshold": 0.50, "version": "v1"},
        "models/model_v1.pkl",
    )

    # 2. Hyperparameter Tuning
    print("\n=== Tuning Random Forest (GridSearchCV) ===")
    rf_grid = GridSearchCV(
        RandomForestClassifier(oob_score=True, random_state=42, n_jobs=-1),
        param_grid={
            "n_estimators":[100,200],
            "max_depth": [6, 10, None],
            "min_samples_leaf":[1,2,5],
        },
        scoring="average_precision",
        cv=5,
        n_jobs=-1,
    )
    rf_grid.fit(X_train, y_train)
    print("Best RF Params:", rf_grid.best_params_, "CV PR-AUC:", round(rf_grid.best_score_, 4))

    print("\n=== Tuning XGBoost (RandomizedSearchCV) ===")
    xgb_search = RandomizedSearchCV(
        XGBClassifier(eval_metric="logloss", random_state=42),
        param_distributions={
            "n_estimators": [100, 200,300],
            "max_depth":[3,5,7],
            "learning_rate": [0.02, 0.05, 0.1],
            "subsample": [0.7, 0.85, 1.0],
            "colsample_bytree": [0.7, 0.85, 1.0],
            "min_child_weight": [1,3,5],
        },
        n_iter=15,
        scoring="average_precision",
        cv=5,
        random_state=42,
        n_jobs=-1,
    )
    xgb_search.fit(X_train, y_train)
    print("Best XGB Params:", xgb_search.best_params_, "CV PR-AUC:", round(xgb_search.best_score_, 4))

    # Pick winning tuned model by test PR-AUC
    rf_tuned = rf_grid.best_estimator_
    xgb_tuned = xgb_search.best_estimator_

    rf_probs = rf_tuned.predict_proba(X_test)[:, 1]
    xgb_probs = xgb_tuned.predict_proba(X_test)[:, 1]

    print(f"\nTuned RF  Test ROC-AUC: {roc_auc_score(y_test, rf_probs):.4f}, PR-AUC: {average_precision_score(y_test, rf_probs):.4f}")
    print(f"Tuned XGB Test ROC-AUC: {roc_auc_score(y_test, xgb_probs):.4f}, PR-AUC: {average_precision_score(y_test, xgb_probs):.4f}")

    if average_precision_score(y_test, xgb_probs) >= average_precision_score(y_test, rf_probs):
        best_model = xgb_tuned
        best_probs = xgb_probs
        best_name = "XGBoost_Tuned"
    else:
        best_model = rf_tuned
        best_probs = rf_probs
        best_name = "RandomForest_Tuned"

    # 3. Threshold Cost Analysis (15 * FP + 120 * FN)
    print(f"\n=== Threshold Cost Analysis for {best_name} (FP=15 INR, FN=120 INR) ===")
    t_rows = []
    for t in THRESHOLDS:
        m = eval_metrics(y_test, best_probs, threshold=t)
        m["threshold"] = t
        t_rows.append(m)

    t_df = pd.DataFrame(t_rows)[
        ["threshold", "precision", "recall", "f1", "tp", "fp", "tn", "fn", "cost_inr"]
    ]
    print(t_df.round(4).to_markdown(index=False))

    best_row = t_df.loc[t_df["cost_inr"].idxmin()]
    opt_threshold = float(best_row["threshold"])
    print(f"\nOptimal Cost-Minimizing Threshold: {opt_threshold} (Total Cost: {int(best_row['cost_inr'])} INR)")

    # 4. Top 10 Feature Importances
    importances = pd.Series(best_model.feature_importances_, index=feature_cols).sort_values(ascending=False)
    print("\n=== Top 10 Feature Importances ===")
    print(importances.head(10).round(4).to_markdown())

    # 5. Subgroup Fairness & Error Slice Audit
    print(f"\n=== Subgroup Fairness Audit (Threshold = {opt_threshold}) ===")
    clean_test["y_true"] = y_test
    clean_test["y_prob"] = best_probs
    clean_test["y_pred"] = (best_probs >= opt_threshold).astype(int)

    for group_col in ["city_tier", "membership_level"]:
        print(f"\n--- Slice by {group_col} ---")
        slice_rows = []
        for grp, sub in clean_test.groupby(group_col):
            tn, fp, fn, tp = confusion_matrix(sub["y_true"], sub["y_pred"], labels=[0, 1]).ravel()
            fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
            fnr = fn / (fn + tp) if (fn + tp) > 0 else 0.0
            slice_rows.append({
                group_col: grp,
                "n": len(sub),
                "actual_refund_rate": sub["y_true"].mean(),
                "flagged_rate": sub["y_pred"].mean(),
                "FPR": fpr,
                "FNR": fnr,
                "precision": precision_score(sub["y_true"], sub["y_pred"], zero_division=0),
                "recall": recall_score(sub["y_true"], sub["y_pred"], zero_division=0),
            })
        print(pd.DataFrame(slice_rows).round(4).to_markdown(index=False))

    # Save winning model v2
    joblib.dump(
        {
            "model": best_model,
            "model_name": best_name,
            "feature_cols": feature_cols,
            "threshold": opt_threshold,
            "version": "v2",
        },
        "models/model_v2.pkl",
    )
    print(f"\nSaved models/model_v1.pkl and models/model_v2.pkl (threshold={opt_threshold})")


if __name__ == "__main__":
    run_training()
