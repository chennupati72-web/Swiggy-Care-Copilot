# Model Registry

| Version | Artifact | Algorithm | Optimal Threshold | Test PR-AUC | Notes |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `v1` | `models/model_v1.pkl` | RandomForestClassifier (Baseline) | `0.50` | `0.4334` | Initial un-tuned baseline with OOB=0.8931 |
| `v2` | `models/model_v2.pkl` | XGBoost (Tuned) | `0.45` | `0.4679` | Tuned champion minimizing 15*FP + 120*FN cost |
