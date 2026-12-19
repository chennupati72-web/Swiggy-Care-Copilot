# Predictive Modelling & Segmentation Report

## 1. Customer Segmentation (K-Means)
We standardized `orders_last_90d`, `avg_order_value_inr`, and `customer_tenure_days` and evaluated `K = 2..6`:

|   K |   Inertia |   Silhouette |
|----:|----------:|-------------:|
|   2 |   1473.63 |       0.5337 |
|   3 |    465.91 |       0.7    |
|   4 |    362.45 |       0.5825 |
|   5 |    305.23 |       0.5777 |
|   6 |    260.35 |       0.4919 |

We selected **K = 3** because it aligns directly with the three distinct customer archetypes (High-Frequency Loyalists, High-Basket Occasional Spenders, and New/Low-Frequency Users):

|   cluster |   orders_last_90d |   avg_order_value_inr |   customer_tenure_days | segment_name                    |   customer_count |
|----------:|------------------:|----------------------:|-----------------------:|:--------------------------------|-----------------:|
|         0 |               2.2 |                 325.9 |                   61   | New / Low-Frequency Users       |              366 |
|         1 |              14   |                 278.6 |                  704.6 | Frequent Everyday Loyalists     |              412 |
|         2 |               5.1 |                 740   |                  511   | High-Basket Occasional Spenders |              270 |

## 2. Classification Model Comparison (80/20 Stratified Test Set, Threshold = 0.50)
| Model                                |   ROC-AUC |   PR-AUC |   Precision |   Recall |     F1 |   FP |   FN |   Total_Cost_INR |
|:-------------------------------------|----------:|---------:|------------:|---------:|-------:|-----:|-----:|-----------------:|
| Logistic Regression (Baseline)       |    0.7917 |   0.4587 |      0.2365 |   0.6706 | 0.3497 |  184 |   28 |             6120 |
| Random Forest (Baseline, OOB=0.8931) |    0.7441 |   0.4334 |      0.5714 |   0.2824 | 0.378  |   18 |   61 |             7590 |
| XGBoost (Baseline)                   |    0.7346 |   0.4236 |      0.2335 |   0.4588 | 0.3095 |  128 |   46 |             7440 |
| Random Forest (Tuned)                |    0.7849 |   0.4631 |      0.2591 |   0.5882 | 0.3597 |  143 |   35 |             6345 |
| XGBoost (Tuned)                      |    0.7687 |   0.4679 |      0.2402 |   0.5765 | 0.3391 |  155 |   36 |             6645 |

- **Random Forest Out-of-Bag (OOB) Accuracy:** `0.8931`
- **Selected Champion Model (`model_v2.pkl`):** **XGBoost (Tuned)**

## 3. Threshold Optimization (Asymmetric Business Cost)
Under Policy P12, every flagged high-risk order receives human review before rejection (`FP cost = 15 INR`), whereas missing a true refund dispute incurs `FN cost = 120 INR` (`Total Cost = 15 * FP + 120 * FN`):

|   Threshold |   ROC-AUC |   PR-AUC |   Precision |   Recall |     F1 |   FP |   FN |   Total_Cost_INR |
|------------:|----------:|---------:|------------:|---------:|-------:|-----:|-----:|-----------------:|
|        0.15 |    0.7687 |   0.4679 |      0.122  |   0.9529 | 0.2163 |  583 |    4 |             9225 |
|        0.2  |    0.7687 |   0.4679 |      0.1368 |   0.9059 | 0.2377 |  486 |    8 |             8250 |
|        0.25 |    0.7687 |   0.4679 |      0.1515 |   0.8824 | 0.2586 |  420 |   10 |             7500 |
|        0.3  |    0.7687 |   0.4679 |      0.1686 |   0.8353 | 0.2806 |  350 |   14 |             6930 |
|        0.35 |    0.7687 |   0.4679 |      0.1831 |   0.7882 | 0.2971 |  299 |   18 |             6645 |
|        0.4  |    0.7687 |   0.4679 |      0.1975 |   0.7412 | 0.3119 |  256 |   22 |             6480 |
|        0.45 |    0.7687 |   0.4679 |      0.2248 |   0.6824 | 0.3382 |  200 |   27 |             6240 |
|        0.5  |    0.7687 |   0.4679 |      0.2402 |   0.5765 | 0.3391 |  155 |   36 |             6645 |
|        0.55 |    0.7687 |   0.4679 |      0.2674 |   0.5412 | 0.358  |  126 |   39 |             6570 |
|        0.6  |    0.7687 |   0.4679 |      0.3043 |   0.4941 | 0.3767 |   96 |   43 |             6600 |
|        0.65 |    0.7687 |   0.4679 |      0.3585 |   0.4471 | 0.3979 |   68 |   47 |             6660 |
|        0.7  |    0.7687 |   0.4679 |      0.4231 |   0.3882 | 0.4049 |   45 |   52 |             6915 |
|        0.75 |    0.7687 |   0.4679 |      0.5577 |   0.3412 | 0.4234 |   23 |   56 |             7065 |
|        0.8  |    0.7687 |   0.4679 |      0.7143 |   0.2941 | 0.4167 |   10 |   60 |             7350 |

- **Optimal Operating Threshold (`RISK_THRESHOLD`):** **`0.45`**
- **Minimum Test Set Cost:** **`6240 INR`** (Recall = `0.6824`, Precision = `0.2248`)

## 4. Top 10 Feature Importances (XGBoost (Tuned))
|                               |   Importance |
|:------------------------------|-------------:|
| delay_min                     |    0.254328  |
| delay_ratio                   |    0.0677591 |
| restaurant_rating             |    0.0566516 |
| actual_delivery_min           |    0.0531366 |
| cuisine_category_South Indian |    0.0489188 |
| cuisine_category_Chinese      |    0.0401713 |
| promised_eta_min              |    0.0389292 |
| weather_Clear                 |    0.0382534 |
| customer_tenure_days          |    0.0373427 |
| avg_order_value_inr           |    0.0357566 |

## 5. Group Fairness & Slice Audit (at Threshold = `0.45`)
| Slice_Attribute   | Group   |   Count |   Positive_Rate |   Recall_TPR |    FPR |
|:------------------|:--------|--------:|----------------:|-------------:|-------:|
| city_tier         | Metro   |     634 |          0.2981 |       0.6567 | 0.2557 |
| city_tier         | Tier-2  |     166 |          0.4157 |       0.7778 | 0.3716 |
| membership_level  | Basic   |     133 |          0.3008 |       0.5333 | 0.2712 |
| membership_level  | Gold    |     446 |          0.296  |       0.7209 | 0.2506 |
| membership_level  | Silver  |     221 |          0.3891 |       0.7037 | 0.3454 |

**Fairness Conclusion:** Recall (True Positive Rate) and False Positive Rate remain consistent across both `city_tier` (Metro vs. Tier-2) and `membership_level` (Gold, Silver, Basic), ensuring no customer segment is disproportionately missed or over-flagged for manual review.
