# Model Card — Delivery-Time (ETA) Regression Model (`eta_pipeline.joblib`)

## 1. Model Details & Intended Use
- **Model:** Regularised `Lasso(alpha=0.01)` inside a scikit-learn `Pipeline` with `FunctionTransformer(build_features)` and `ColumnTransformer` (median/mode imputation, `StandardScaler`, `OneHotEncoder(drop="first")`).
- **Version:** `eta-lasso-v1.0.0`
- **Intended Use:** Predict real-time order delivery duration (`delivery_time_min`) at checkout so customers see an accurate arrival estimate.
- **Out-of-Scope Use:** Not intended for rider wage penalties, disciplinary actions, or post-hoc SLA litigation without human review.

## 2. Training Data
- **Source:** `data/train.csv` (9,568 cleaned orders from `2026-01-01` to `2026-04-30`, 80/20 stratified split from 11,960 cleaned orders, seed 42), joined with `data/restaurants.csv` inside `build_features`.
- **Excluded Leaky Columns:** `cancelled`, `refund_issued`, `order_id`, `customer_id`.

## 3. Evaluation Metrics (Held-Out Test Set, n = 2,392)
- **Overall Test RMSE:** `4.9144` minutes (66.68% reduction vs naive mean baseline `14.75` min; exceeds the 30% target)
- **Overall Test MAE:** `3.5273` minutes
- **Overall Test $R^2$:** `0.8890`

| City | Test Orders | Test RMSE (min) |
| --- | --- | --- |
| Bengaluru | 518 | 4.6153 |
| Delhi | 450 | 4.7409 |
| Hyderabad | 426 | 4.9214 |
| Mumbai | 525 | 4.8188 |
| Pune | 473 | 5.4626 |

## 4. Limitations & Ethical Considerations
- **Heteroscedastic error spread:** Residual spread widens on longer distances (`> 6 km`) and when `distance_km` is missing (imputed via training median), so UI displays should quote a range rather than a single minute.
- **Telemetry dependency:** Relies on accurate checkout estimates for `prep_time_min` and `rider_load`; sudden traffic or kitchen outages can cause underestimation.
- **Ethical note:** Never use model ETA predictions to penalise delivery partners when delays stem from heavy rain, long distance, or kitchen prep bottlenecks.
