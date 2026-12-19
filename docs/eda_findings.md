# Exploratory Data Analysis Findings (`orders_clean.csv`)

## 1. Target Distribution
- **Clean Dataset Size:** 4000 unique orders
- **Overall Refund Request Rate:** 10.67% (427 / 4000)
- **High-Value Order Outliers Flagged (`is_high_value_order`):** 410 orders

## 2. Refund Rate by Delivery Delay Bucket
| delay_bucket         |   count |   refund_rate |
|:---------------------|--------:|--------------:|
| On-time/Early (<=0m) |     465 |     0.027957  |
| 1-15m late           |    1989 |     0.0527903 |
| 16-30m late          |    1247 |     0.14595   |
| 31-60m late          |     233 |     0.291845  |
| >60m late            |      66 |     0.893939  |

## 3. Refund Rate by Operational & Customer Segments
### By Weather
| weather   |   count |   refund_rate |
|:----------|--------:|--------------:|
| Clear     |    3230 |     0.0972136 |
| Rain      |     770 |     0.146753  |

### By City Tier
| city_tier   |   count |   refund_rate |
|:------------|--------:|--------------:|
| Metro       |    3183 |      0.100534 |
| Tier-2      |     817 |      0.130967 |

### By Peak Dinner Hours (19:00–22:00)
| is_peak_dinner   |   count |   refund_rate |
|:-----------------|--------:|--------------:|
| False            |    2246 |     0.0752449 |
| True             |    1754 |     0.147092  |

### By Payment Mode
| payment_mode     |   count |   refund_rate |
|:-----------------|--------:|--------------:|
| Card             |     743 |      0.107672 |
| Cash on Delivery |     694 |      0.121037 |
| UPI              |    2157 |      0.100603 |
| Wallet           |     406 |      0.1133   |

### By Membership Level
| membership_level   |   count |   refund_rate |
|:-------------------|--------:|--------------:|
| Basic              |     677 |      0.124077 |
| Gold               |    2216 |      0.099278 |
| Silver             |    1107 |      0.111111 |

## 4. Top 10 Feature Correlations with `refund_requested`
|                     |   pearson_r |
|:--------------------|------------:|
| delay_min           |   0.385903  |
| delay_ratio         |   0.359182  |
| actual_delivery_min |   0.332252  |
| restaurant_rating   |  -0.11998   |
| order_hour          |   0.0783685 |
| weather_Clear       |  -0.0632512 |
| weather_Rain        |   0.0632512 |
| items_count         |   0.0503297 |
| city_tier_Metro     |  -0.0397321 |
| city_tier_Tier-2    |   0.0397321 |

## 5. Key Takeaways for Modelling
1. **Delivery Delay is the Primary Driver:** Refund probability rises sharply once `delay_min` exceeds 15–30 minutes, directly mirroring Policy P01 compensation thresholds.
2. **Weather & Peak Hours Drive Delays:** Rainy weather and dinner rush (19:00–22:00) substantially increase delivery delays and downstream refund requests.
3. **Class Imbalance:** Because refund requests represent a minority class (~10–15%), downstream classifiers should use `class_weight="balanced"` (or `scale_pos_weight`) and threshold tuning based on asymmetric FP/FN business costs.
