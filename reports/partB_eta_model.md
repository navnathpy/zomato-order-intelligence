# Part B, Stage 1 — Delivery-Time (ETA) Regression Model

## 1. Problem Framing & Baseline

- **Business goal:** Show customers a delivery-time estimate at checkout they can trust.
- **ML formulation:** Supervised regression predicting continuous `delivery_time_min` (minutes).
- **Primary success metric:** Root Mean Squared Error (RMSE, in minutes), which penalises large ETA misses more heavily than MAE.
- **Naive baseline:** Predict the training-set mean (`53.92` minutes) for every order.
  - **Baseline Test RMSE (reporting figure only):** `14.7496` minutes.
  - **Success criterion:** Final model must reduce test RMSE by **at least 30%** relative to the baseline (target Test RMSE `<= 10.3247` minutes).
- **Result (`FINAL` row of `experiments/experiment_log.csv`):** The chosen `Lasso` achieves a Test RMSE of **`4.9144` minutes** (`66.68%` reduction vs baseline), **meeting** the 30% reduction criterion.

---

## 2. Feature Engineering, Pipeline & Leakage Register

`src/features.py::build_features(df, freq_counts)` is embedded as the first step of every saved pipeline via `FunctionTransformer(build_features, kw_args={"freq_counts": freq_counts})`. Because `freq_counts` uses only training-set `restaurant_id` frequencies and no target values, computing it once on `data/train.csv` introduces no target leakage and ensures the lookup dictionary travels inside the pickled artefact for identical serving behaviour in Part E.

- **Engineered features:** Joined restaurant metadata (`cuisine`, `rating`, `avg_prep_min`, `price_tier`), `hour`, `is_peak_hour` (19–21 inclusive), cyclical `hour_sin` and `hour_cos`, `restaurant_freq`, interaction `dist_x_rain` (`distance_km` × rain/heavy_rain indicator), and binned `distance_band` (`short <= 3.0 km`, `medium 3.0–6.0 km`, `long > 6.0 km`).
- **Preprocessing:** Numeric median imputation + `StandardScaler`; categorical mode imputation + `OneHotEncoder(drop="first", handle_unknown="ignore")` for linear models (and full one-hot for tree ensembles), fitted strictly inside training/CV folds.
- **Linear design-matrix full-rank check:** `np.linalg.matrix_rank([1, X]) = 32` vs `X.shape[1] + 1 = 32` (**full column rank confirmed**).
- **Dropped one-hot baseline categories (linear family):** `city=Bengaluru`, `weather=clear`, `payment_mode=card`, `cuisine=Biryani`, `distance_band=long`.

### Leakage & Feature Availability Register

| Column (`orders.csv`) | Status | Reason |
| --- | --- | --- |
| `delivery_time_min` | Excluded (Target) | Prediction target for Part B Stage 1 (ETA regression). |
| `order_id` | Excluded | Surrogate sequential identifier with no generalisable predictive signal. |
| `customer_id` | Excluded | High-cardinality user ID not used as a model feature; customer behaviour is analysed in Part C. |
| `cancelled` | Excluded (Leakage) | Post-order outcome unknown when the ETA is shown at checkout (target of Stage 2). |
| `refund_issued` | Excluded (Leakage) | Recorded only after cancellation or post-delivery dispute; severe target leakage. |
| `is_value_outlier` | Excluded | Part A/C audit flag derived offline; raw `order_value_inr` is already provided directly. |
| `order_ts` | Transformed | Raw timestamp replaced by `hour`, `is_peak_hour`, `hour_sin`, and `hour_cos` inside `build_features`. |
| `restaurant_id` | Transformed | Raw ID replaced by training-only `restaurant_freq` lookup and joined restaurant metadata. |
| `prep_time_min` | Kept (Available) | Estimated kitchen preparation time is available from restaurant kitchen-capacity telemetry at order placement; Part E serving accepts it as an input. |
| `rider_load` | Kept (Available) | Active assignments on nearby dispatch riders are known from live fleet telemetry at checkout; Part E serving accepts it as an input. |

---

## 3. Linear Regression & KNN (5-Fold CV on Training Set)

- **Linear Regression 5-fold CV RMSE:** `4.7965` ± `0.1450` min (Validation RMSE: `4.7902` min).

### Top 3 Largest Linear Regression Coefficients (by Absolute Value)

| Feature | Coefficient (min) | Interpretation |
| --- | --- | --- |
| `weather_heavy_rain` | 14.0762 | Orders with `weather=heavy_rain` take +14.08 min compared to the dropped baseline category `weather=clear`, holding all other features constant. |
| `distance_km` | 11.3172 | A +1 standard deviation increase in `distance_km` changes predicted ETA by +11.32 min, holding all other features constant. |
| `weather_rain` | 6.0254 | Orders with `weather=rain` take +6.03 min compared to the dropped baseline category `weather=clear`, holding all other features constant. |

### KNN Regressor — 5-Fold CV RMSE Across Odd `k` (3 to 31)

| k | CV RMSE Mean (min) | CV RMSE Std (min) |
| --- | --- | --- |
| 3.0 | 7.9101 | 0.2293 |
| 5.0 | 7.4836 | 0.2439 |
| 7.0 | 7.3 | 0.2601 |
| 9.0 | 7.2284 | 0.2537 |
| 11.0 | 7.1882 | 0.2571 |
| 13.0 | 7.187 | 0.2606 |
| 15.0 | 7.1866 | 0.2651 |
| 17.0 | 7.1933 | 0.255 |
| 19.0 | 7.2033 | 0.2584 |
| 21.0 | 7.2071 | 0.2532 |
| 23.0 | 7.22 | 0.2482 |
| 25.0 | 7.2377 | 0.2479 |
| 27.0 | 7.2545 | 0.2451 |
| 29.0 | 7.2677 | 0.2505 |
| 31.0 | 7.2887 | 0.2508 |

- **Chosen KNN `k`:** `k = 15` with mean 5-fold CV RMSE `7.1866` ± `0.2651` min (Validation RMSE: `7.0086` min).

---

## 4. Regularisation (Ridge, Lasso, ElasticNet)

All three models were evaluated across a 10-point logarithmic `alpha` grid (`1e-4` to `1e2`, 5-fold CV on training set; ElasticNet also searched `l1_ratio` in `[0.2, 0.5, 0.8]` via exhaustive `GridSearchCV`):

| alpha | Ridge CV RMSE | Lasso CV RMSE | ElasticNet (l1=0.8) CV RMSE |
| --- | --- | --- | --- |
| 0.0001 | 4.7965 | 4.7964 | 4.7964 |
| 0.0004642 | 4.7965 | 4.7962 | 4.7962 |
| 0.002154 | 4.7965 | 4.7952 | 4.7956 |
| 0.01 | 4.7965 | 4.7937 | 4.7987 |
| 0.04642 | 4.7965 | 4.8027 | 4.8653 |
| 0.2154 | 4.7965 | 5.0356 | 5.2766 |
| 1 | 4.7965 | 5.9899 | 6.4615 |
| 4.642 | 4.7966 | 9.8175 | 11.0129 |
| 21.54 | 4.8017 | 14.5551 | 14.5551 |
| 100 | 4.8689 | 14.5551 | 14.5551 |

- **Chosen Ridge:** `alpha = 1` -> CV RMSE `4.7965` ± `0.1452` min (Val RMSE `4.7899` min).
- **Chosen Lasso:** `alpha = 0.01` -> CV RMSE `4.7937` ± `0.1468` min (Val RMSE `4.7841` min).
- **Chosen ElasticNet:** `alpha = 0.00215443`, `l1_ratio = 0.8` -> CV RMSE `4.7956` ± `0.1460` min (Val RMSE `4.7877` min).
- **Lasso feature selection:** At the chosen penalty (`alpha = 0.01`), Lasso sets **9** coefficients to exact zero: `items`, `price_tier`, `hour_sin`, `hour_cos`, `city_Mumbai`, `payment_mode_cod`, `payment_mode_wallet`, `cuisine_Pizza`, `distance_band_short`. (Any zeroed one-hot dummy indicates no statistically useful difference from its dropped baseline category.)
- **Why Lasso zeroes coefficients while Ridge does not:** Lasso adds an $L_1$ penalty ($\lambda \sum |\beta_j|$) whose diamond-shaped constraint region has sharp corners on the coordinate axes where the residual-sum-of-squares contours often intersect first, driving weak coefficients to exact zero; Ridge adds a smooth spherical $L_2$ penalty ($\lambda \sum \beta_j^2$) whose gradient approaches zero as $\beta_j \to 0$, shrinking coefficients toward zero without setting them exactly to zero.

---

## 5. Tree Ensembles (Canonical 80/20 ETA Validation Split, Seed 42)

- **Random Forest (`n_estimators=200, min_samples_leaf=5, oob_score=True`):**
  - Out-of-Bag $R^2$: **`0.8681`**
  - ETA Validation Split $R^2$: **`0.8649`** (Validation RMSE: `5.2586` min)
  - Test Set $R^2$ (reporting figure only, not in experiment log): **`0.8653`**
- **XGBoost with Early Stopping (`early_stopping_rounds=30` on ETA validation split only, never inside CV):**
  - Best iteration: **`176`** (Validation RMSE: `4.8929` min; 5-fold CV RMSE at `n_estimators=177` without early stopping: `4.9371` ± `0.1369` min).

### Random Forest Top-5 Feature Importance: Impurity vs. Permutationrpo

| Rank | Impurity-Based Feature | Impurity Importance | Permutation Feature | Permutation Importance (RMSE delta) |
| --- | --- | --- | --- | --- |
| 1 | distance_km | 0.6545 | distance_km | 10.2196 |
| 2 | prep_time_min | 0.1492 | prep_time_min | 3.2668 |
| 3 | dist_x_rain | 0.0583 | dist_x_rain | 1.5407 |
| 4 | rider_load | 0.0271 | rider_load | 0.7424 |
| 5 | is_peak_hour | 0.0228 | is_peak_hour | 0.7172 |

- **Why the two rankings can disagree:** Impurity-based importance is measured on training splits and systematically favours high-cardinality continuous features that offer many split points, whereas permutation importance measures the actual out-of-sample RMSE increase on the validation set and can split credit across correlated predictors such as `distance_km` and `dist_x_rain`.

---

## 6. Validation Protocol, Tuning & Experiment Log Summary

- **Protocol:** `data/test.csv` was strictly withheld from all preprocessing, model selection, hyperparameter tuning, and early stopping. Exhaustive `GridSearchCV` was used for `ElasticNet` (30 configs) and `RandomForestRegressor` (8 configs), and `RandomizedSearchCV` (`n_iter=20`) was used for `XGBRegressor` (without `early_stopping_rounds`).
- **Dataset version (`data/train.csv` SHA-256):** `6562cc15e32b27fb224cf0a0f5969257d14c6c5bbd044721afbdfeaa6167a411`
- **Total logged runs (`experiments/experiment_log.csv`):** `16` rows (test metrics present **only** in the single `FINAL` row).
- **Selected champion model:** `Lasso` (`RUN-04`, params: `{"alpha": 0.01}`), chosen strictly by lowest 5-fold CV RMSE (`4.7937` ± `0.1468` min; ETA Val RMSE `4.7841` min).
- **Final Test Set Performance (single evaluation):**
  - **Test RMSE:** `4.9144` minutes (`66.68%` reduction vs baseline `14.7496` min)
  - **Test MAE:** `3.5273` minutes
  - **Test $R^2$:** `0.8890`

---

## 7. Residual & Segment Analysis (Test Set)

- **Overall test residuals (`actual - predicted`):** mean = `-0.0471` min (near-zero bias), standard deviation = `4.9152` min.

### Test RMSE by City

| City | Test Orders | RMSE (min) | Residual Std (min) |
| --- | --- | --- | --- |
| Bengaluru | 518 | 4.6153 | 4.6195 |
| Delhi | 450 | 4.7409 | 4.7453 |
| Hyderabad | 426 | 4.9214 | 4.9271 |
| Mumbai | 525 | 4.8188 | 4.8234 |
| Pune | 473 | 5.4626 | 5.456 |

### Test RMSE & Residual Spread by Distance Band

Cut points: `short` (`<= 3.0 km`), `medium` (`3.0 < d <= 6.0 km`), `long` (`> 6.0 km`), with missing-distance orders reported separately.

| Distance Band | Test Orders | RMSE (min) | Residual Std (min) |
| --- | --- | --- | --- |
| short (<= 3.0 km) | 950 | 3.5906 | 3.5881 |
| medium (3.0 - 6.0 km) | 866 | 4.1525 | 4.1546 |
| long (> 6.0 km) | 485 | 5.2288 | 5.2342 |
| distance missing | 91 | 13.8001 | 13.8392 |

- **Error spread vs. distance:** Residual standard deviation widens steadily with distance (`short`: `3.59` min, `medium`: `4.15` min, `long`: `5.23` min). Because uncertainty grows on longer trips, the customer-facing app should display a **dynamic ETA window** (e.g., ±5 min for short orders widening to ±8–10 min for long-distance orders) rather than a single false-precision minute value.
- **Business translation:** A typical delivery-time estimate is off by about **`3.5` minutes** (MAE), with root-mean-squared error of **`4.9` minutes**—cutting error by `66.7%` compared to quoting an average delivery time.
- **Model limitations:** The model is least reliable on the **`distance missing`** segment (RMSE `13.80` min, `91` test orders), where missing GPS distance forces median imputation or long routes accumulate unpredictable road noise. In addition, the model assumes live `prep_time_min` and `rider_load` telemetry are reasonably accurate at checkout and does not yet capture sudden hyper-local traffic incidents or kitchen outages.

---

## 8. Saved Artefact & Security Note

- **Saved pipeline path:** `models/eta_pipeline.joblib`
- **File size:** `0.0035 MB` (limit: `< 25 MB`)
- **SHA-256 hash:** `b3f121fe80e8d801b48d1175f382acafb42f5a2f631019e203b742d00532ce2a`
- **Reload verification:** Reloaded `models/eta_pipeline.joblib` and verified exact prediction parity (`atol=1e-9`) on the first 5 rows of `data/test.csv`: `[49.44, 57.2, 58.73, 35.41, 58.65]`.
- **Security warning:** `joblib` relies on Python's `pickle` serialisation format, which can execute arbitrary code during deserialisation; **a `.joblib` model file must never be loaded from an untrusted source**, and its SHA-256 checksum should be verified before deployment.
