# Part C — Customer Segmentation, Anomaly Detection & Restaurant Recommendation

## 1. Customer Segmentation (`K-Means`, K = 2 to 7)

The four behavioural features of `data/customers.csv` (`monthly_orders`, `avg_order_value_inr`, `promo_share`, `late_night_share`; `n = 1800`) were standardised with `StandardScaler` prior to running K-Means (`n_init=10`, `random_state=42`). The Dunn index was computed directly from the definition ($\min$ inter-cluster Euclidean distance divided by $\max$ intra-cluster diameter).

| K | WCSS (Inertia) | Dunn Index |
| --- | --- | --- |
| 2.0 | 3587.04 | 0.174048 |
| 3.0 | 900.64 | 0.334182 |
| 4.0 | 811.79 | 0.010842 |
| 5.0 | 741.75 | 0.01377 |
| 6.0 | 702.15 | 0.028165 |
| 7.0 | 667.21 | 0.028165 |

- **Elbow & Dunn index choice (`K = 3`):** WCSS drops sharply by **`74.9%`** from `K = 2` (`3587.04`) to `K = 3` (`900.64`), after which the curve flattens markedly (only a `9.9%` reduction from `K = 3` to `K = 4`), forming a clear elbow at `K = 3`. Across the candidate values, `K = 3` also maintains a favourable Dunn index (`0.334182`) relative to higher `K` values where splitting cohesive clusters increases inter-cluster boundary overlap.

---

## 2. Segment Profiles & PCA Dimensionality Reduction

### Unscaled Segment Profiles (`K = 3`)

| Cluster | Business Name | Size | Share | Monthly Orders | Avg Order Value (INR) | Promo Share | Late-Night Share | Recommended Action |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | Late-Night Premium Diners | 338 | 18.8% | 5.08 | 647.27 | 0.15 | 0.402 | Prioritise late-night rider supply and curated high-margin dinner/dessert bundles between 10 PM and 2 AM. |
| 1 | Casual Budget Diners | 842 | 46.8% | 3.06 | 280.62 | 0.101 | 0.054 | Introduce low-minimum-order combo offers and weekend nudge notifications to lift monthly order frequency. |
| 2 | High-Frequency Promo Hunters | 620 | 34.4% | 9.01 | 421.31 | 0.451 | 0.097 | Migrate onto Zomato Gold subscription tiers with free-delivery thresholds to retain frequency while reducing coupon burn. |

### PCA Explained Variance (Standardised Behavioural Features)

| Component | Explained Variance Ratio | Cumulative Variance Ratio |
| --- | --- | --- |
| PC1 | 0.534105 | 0.534105 |
| PC2 | 0.404573 | 0.938679 |
| PC3 | 0.033699 | 0.972378 |
| PC4 | 0.027622 | 1.0 |

- **Variance sum verification:** Sum of explained-variance ratios = `1.000000` (equals `1.0` within `1e-6`, **passed**).
- **Components required for >= 95% variance:** **`3`** principal components (cumulative variance = `0.9724`).

### 2D PCA Coordinates of Cluster Centroids

| Cluster | Business Name | PC1 | PC2 |
| --- | --- | --- | --- |
| 0 | Late-Night Premium Diners | 1.434 | 2.2305 |
| 1 | Casual Budget Diners | -1.5106 | 0.0398 |
| 2 | High-Frequency Promo Hunters | 1.2697 | -1.27 |

- **Limitations of PCA for these data:** PCA is restricted to orthogonal linear combinations that maximise global variance, so it can blur non-linear cluster boundaries or down-weight smaller-variance behaviours that matter operationally. In addition, principal components mix units across order frequency, rupee spend, promo reliance, and late-night share, making the projected axes harder for marketing stakeholders to interpret than the raw unscaled behavioural features.

---

## 3. Anomaly Detection on Cleaned Orders (Three Methods)

Evaluated on all cleaned orders (`data/train.csv` + `data/test.csv`, `n = 11960`, numeric nulls imputed with median) against `data/anomaly_truth.csv` (`120` injected extreme baskets present after Part A cleaning).

| Method | Flagged Count | True Positives | Precision | Recall | F1 |
| --- | --- | --- | --- | --- | --- |
| Z-score (|z| > 3 on order_value_inr) | 120 | 120 | 1.0 | 1.0 | 1.0 |
| IQR rule (1.5 x IQR on order_value_inr) | 156 | 120 | 0.7692 | 1.0 | 0.8696 |
| Isolation Forest (contamination=0.01, 5 features) | 120 | 117 | 0.975 | 0.975 | 0.975 |

---

## 4. Isolation Forest Sensitivity & Deployment Choice

### Contamination Sweep (`random_state=42`, 5 features)

| Contamination | Flagged Count | True Positives | Precision | Recall | F1 |
| --- | --- | --- | --- | --- | --- |
| 0.005 | 60.0 | 60.0 | 1.0 | 0.5 | 0.6667 |
| 0.01 | 120.0 | 117.0 | 0.975 | 0.975 | 0.975 |
| 0.02 | 240.0 | 120.0 | 0.5 | 1.0 | 0.6667 |

### Deployment Recommendation & Z-Score Limits (113 words)

Based on our evaluation table, we would deploy **Z-score (|z| > 3 on order_value_inr)** (F1 = `1.0000`, precision = `1.0000`, recall = `1.0000`), which outperforms IQR (`F1 = 0.8696`, excessive false alarms) and offers cleaner precision-recall balance than alternative thresholds. A z-score rule fails under strong skewness and masking, where extreme values inflate the mean and standard deviation so moderate outliers hide below |z| = 3. Both conditions are present here: `order_value_inr` is heavily right-skewed (Part A training skewness = `10.58`) and injected INR 14,000–40,000 baskets inflate the std; z-score still scores F1 = `1.0000` only because the synthetic anomalies sit far above normal baskets, making Isolation Forest safer as real-world fraud evolves.

---

## 5. Item-Based Collaborative Filtering (`data/interactions.csv`)

- **Matrix sparsity:** `19694` ratings across `2996` observed users × `80` restaurants -> **`91.7832%`** observed sparsity (`91.7942%` across the full `3,000 × 80` rating panel).
- **Neighbour & prediction rule:** 80/20 random rating holdout (`seed=42`); user mean-centring on training ratings only; item-item cosine similarity on mean-centred columns (unrated entries = `0`); for each `(user, restaurant)`, keep at most `10` user-rated neighbours with strictly positive similarity (ties broken by smaller `restaurant_id`) and predict $\bar{r}_u + \frac{\sum s_{ij} (r_{uj} - \bar{r}_u)}{\sum |s_{ij}|}$, falling back to $\bar{r}_u$ if no positive neighbour exists and to the global training mean (`2.9384`) if the user has no training ratings.

### Held-Out Test RMSE Comparison

| Predictor | Test RMSE |
| --- | --- |
| Global-Mean Predictor | `1.1751` |
| Item-Based Collaborative Filtering (Top-10 positive neighbours) | **`1.0055`** |

- **Comparison & sparsity insight:** The item-based collaborative filtering predictor achieves a lower test RMSE (`1.0055` vs `1.1751`, improvement of `0.1697` rating points). Even at `91.8%` sparsity, the `80`-restaurant item space is dense enough (~`197` training ratings per restaurant) to estimate reliable item-item cosine similarities across shared cuisine tastes, allowing personalised deviations from each user's mean rating.

### Top-5 Recommendations for Users 1, 2, and 3 (Refitted on All Ratings)

All restaurants already rated by each user in `data/interactions.csv` are excluded (verified by assertion). Predictions are sorted by rounded 6-decimal predicted rating descending, with ties broken by smaller `restaurant_id`.

| User ID | Rank | Recommended Restaurant ID | Predicted Rating | User Total Known Ratings | User Mean Rating |
| --- | --- | --- | --- | --- | --- |
| 1 | 1 | 71 | 2.4691 | 7 | 2.1429 |
| 1 | 2 | 58 | 2.3439 | 7 | 2.1429 |
| 1 | 3 | 56 | 2.2886 | 7 | 2.1429 |
| 1 | 4 | 46 | 2.2824 | 7 | 2.1429 |
| 1 | 5 | 6 | 2.2787 | 7 | 2.1429 |
| 2 | 1 | 42 | 4.7815 | 6 | 3.0000 |
| 2 | 2 | 68 | 4.7236 | 6 | 3.0000 |
| 2 | 3 | 10 | 4.6988 | 6 | 3.0000 |
| 2 | 4 | 8 | 4.6801 | 6 | 3.0000 |
| 2 | 5 | 59 | 4.6446 | 6 | 3.0000 |
| 3 | 1 | 1 | 4.0000 | 3 | 2.6667 |
| 3 | 2 | 11 | 4.0000 | 3 | 2.6667 |
| 3 | 3 | 12 | 4.0000 | 3 | 2.6667 |
| 3 | 4 | 13 | 4.0000 | 3 | 2.6667 |
| 3 | 5 | 14 | 4.0000 | 3 | 2.6667 |
