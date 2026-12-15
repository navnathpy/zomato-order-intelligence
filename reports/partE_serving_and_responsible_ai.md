# Part E — Serving, MLOps, Monitoring & Responsible AI

## 1. FastAPI Service & Container Packaging (Tasks 1–2)

- **Service (`app/main.py`):** Exposes `GET /`, `GET /health`, `GET /info`, `POST /predict/eta`, `POST /predict/cancel-risk`, and `POST /support/ask` with Pydantic v2 request/response validation (`items >= 1`, `weather` restricted to `clear`/`rain`/`heavy_rain`, etc.).
- **Zero training–serving skew:** Both pickled pipelines (`models/eta_pipeline.joblib` and `models/cancel_pipeline.joblib`) embed `src.features.build_features` with training-set `freq_counts` as their first step, achieving `0.00e+00` maximum prediction difference between offline inference and live FastAPI endpoints (`tests/api_checks.py`).
- **Packaging (`Dockerfile`, `.dockerignore`, `requirements.txt`):** Uses `python:3.12-slim`, caches dependency installation with `--extra-index-url https://download.pytorch.org/whl/cpu` before copying source files, excludes `.venv/`, `chroma_store/`, and `logs/` via `.dockerignore`, and launches Uvicorn on `0.0.0.0:8000`. Verbatim verification logs are recorded in `docs/verification_log.md`.

---

## 2. Release Gates (Task 3)

Implemented in `mlops/pipeline_gates.py` (exits with status `0` on pass and non-zero status `1` on failure):
1. **Data-quality gate:** Checks `0` missing values after imputation, exact expected feature count (`20`), binary `cancelled` target, `0` constant features, and minority-class share `>= 5.0%` (`6.54%` actual).
2. **Model gate:** Checks ETA test RMSE `<= 10.3247` min (`4.9144` actual), cancel-risk PR-AUC `>= 2x` base rate (`0.3443 >= 0.1313`), and `0` NaN probabilities.
3. **Output gate:** Checks cancel-risk predictions are strictly in `{0, 1}` and ETA predictions are strictly positive (`min = 19.22` min).

- **Why the 5% minority-share threshold is configurable and relaxed for rare events:** In fraud, churn, or order-cancellation problems, the true positive rate often sits around 1%–7%, so a rigid 20%–50% balance check would falsely block valid training runs while making the threshold configurable lets teams still catch broken ingestion pipelines where positive labels drop near 0%.

---

## 3. Structured Prediction Logging & Latency Monitoring (Task 4)

Implemented in `mlops/monitoring.py` and verified over 200 simulated requests in `docs/verification_log.md`:

| Metric | Value |
| --- | --- |
| Total Predictions Logged | `200` |
| Total Errors | `0` |
| Cancel-Risk Flagged Rate (Last 100 Gauge) | `21.00%` |
| Mean Latency | `43.6760` ms |
| **P50 Latency** | **`43.4441` ms** |
| **P95 Latency** | **`46.4971` ms** |
| **P99 Latency** | **`82.0599` ms** |

- **Why P99 latency matters more than average latency:** In a high-throughput checkout pipeline where each order triggers multiple sequential calls, the average hides tail stalls—if P99 latency spikes, thousands of peak-hour customers experience frozen checkout screens or timeout fallbacks even when the mean looks fast.

---

## 4. Data Drift Detection (Task 5)

Reference distribution: `data/train.csv` (`n = 9,568`). Quantile bin edges are computed on the reference set with duplicate edges dropped (`promo_used` collapses to `1` bin with `PSI = 0.0` by definition), and `1e-4` smoothing applied to empty bins.

### 4a. Reference (`train.csv`) vs. Unshifted Test Set (`data/test.csv`, n = 2,392)

| Feature | Feature Role | Bins Used | KS Statistic | KS p-value | PSI | Drift Flag |
| --- | --- | --- | --- | --- | --- | --- |
| `items` | Model feature | 6 | 0.008 | 0.9996 | 0.0007 | no drift |
| `order_value_inr` | Model feature | 10 | 0.0133 | 0.8861 | 0.0017 | no drift |
| `distance_km` | Model feature | 10 | 0.0142 | 0.8471 | 0.0031 | no drift |
| `prep_time_min` | Model feature | 10 | 0.0144 | 0.8324 | 0.003 | no drift |
| `rider_load` | Model feature | 5 | 0.0048 | 1.0 | 0.0009 | no drift |
| `promo_used` | Model feature | 1 | 0.008 | 0.9996 | 0.0 | no drift |
| `weather` (4-category) | Model feature | 4 | N/A (categorical) | N/A | 0.0007 | no drift |

### 4b. Reference (`train.csv`) vs. Shifted Test Set (`distance_km + 4`, 25% `heavy_rain`)

| Feature | Feature Role | Bins Used | KS Statistic | KS p-value | PSI | Drift Flag |
| --- | --- | --- | --- | --- | --- | --- |
| `items` | Model feature | 6 | 0.008 | 0.9996 | 0.0007 | no drift |
| `order_value_inr` | Model feature | 10 | 0.0133 | 0.8861 | 0.0017 | no drift |
| `distance_km` | Model feature | 10 | 0.6178 | 0.0 | 4.8945 | significant drift |
| `prep_time_min` | Model feature | 10 | 0.0144 | 0.8324 | 0.003 | no drift |
| `rider_load` | Model feature | 5 | 0.0048 | 1.0 | 0.0009 | no drift |
| `promo_used` | Model feature | 1 | 0.008 | 0.9996 | 0.0 | no drift |
| `weather` (4-category) | Model feature | 4 | N/A (categorical) | N/A | 0.2326 | significant drift |

- **Retraining rule:** If any core predictive feature (`distance_km`, `weather`, `prep_time_min`, `rider_load`, or `order_value_inr`) exceeds `PSI > 0.20` (significant drift) for two consecutive daily windows—or if two or more features remain in the `0.10 <= PSI <= 0.20` monitor band alongside a `> 5%` rise in rolling cancellation-flag or ETA residual error—the team triggers a scheduled pipeline retraining and release-gate validation on the latest 60 days of clean orders.

---

## 5. Responsible AI: Fairness, Privacy, Documentation & Human Oversight (Task 6)

### 5a. Per-City Fairness Audit (`data/test.csv` at Threshold `t = 0.61`)

| City | Test Orders (Positives) | Selection Rate | True Positive Rate (TPR) | False Positive Rate (FPR) | Precision |
| --- | --- | --- | --- | --- | --- |
| Bengaluru | 518 (33) | 0.1602 | 0.4848 | 0.1381 | 0.1928 |
| Delhi | 450 (25) | 0.1356 | 0.56 | 0.1106 | 0.2295 |
| Hyderabad | 426 (29) | 0.1596 | 0.6207 | 0.1259 | 0.2647 |
| Mumbai | 525 (29) | 0.181 | 0.6552 | 0.1532 | 0.2 |
| Pune | 473 (41) | 0.1564 | 0.4878 | 0.125 | 0.2703 |

- **Demographic Parity Difference ($\max \text{SR} - \min \text{SR}$):** `0.0454`
- **Equal-Opportunity Difference ($\max \text{TPR} - \min \text{TPR}$):** `0.1703`
- **Selection Ratio ($\min \text{SR} / \max \text{SR}$):** `0.7491` (**FLAGGED (< 0.80)**)
- **Interpretation & mitigation:** Because each city in `data/test.csv` has only ~27–37 actual cancellations, single-order fluctuations shift city TPR and selection rates noticeably, causing the selection ratio (`0.7491`) to dip below the `0.80` four-fifths heuristic. To mitigate cross-city disparity, we can calibrate **city-specific probability thresholds** (or apply post-processing equalised-odds adjustment) so selection and recall rates align across cities; the **trade-off** is a modest increase in total false-positive confirmation calls (higher INR 15 outreach spend) in lower-risk cities compared to the globally cost-optimal threshold.

### 5b. Privacy Classification Across All Generated Data Files

- **Pseudonymisation vs. Anonymisation:** **Pseudonymisation** replaces direct identifiers (such as `customer_id` or `order_id`) with a reversible keyed token or hash so records can still be re-linked with the secret key, whereas **anonymisation** irreversibly strips or aggregates identifying attributes so an individual can never be re-identified by any party.
- **Prediction logging privacy decision:** `logs/predictions.jsonl` stores **no customer, order, or restaurant identifiers at all** (not even pseudonymised IDs), recording only UTC timestamp, model version, endpoint, prediction output, confidence, and latency—this eliminates re-identification risk in operational logs while still supporting full latency, error, and drift monitoring.

| File | Column / Key | Classification | Rationale |
| --- | --- | --- | --- |
| `orders.csv` | `order_id` | Direct identifier | Unique transaction key identifying a specific order. |
| `orders.csv` | `customer_id` | Direct identifier | Unique customer account key linking orders to an individual. |
| `orders.csv` | `restaurant_id` | Quasi-identifier | Identifies the merchant location; narrows geographic area. |
| `orders.csv` | `order_ts` | Quasi-identifier | Exact order timestamp; combinable with city/value to re-identify. |
| `orders.csv` | `city` | Quasi-identifier | Coarse geographic attribute. |
| `orders.csv` | `items` | Non-identifying | Aggregate item count in basket. |
| `orders.csv` | `order_value_inr` | Quasi-identifier | Exact rupee spend; extreme baskets can single out an order. |
| `orders.csv` | `distance_km` | Quasi-identifier | Trip distance narrowing customer proximity around a restaurant. |
| `orders.csv` | `prep_time_min` | Non-identifying | Kitchen preparation duration. |
| `orders.csv` | `rider_load` | Non-identifying | Operational fleet concurrency metric. |
| `orders.csv` | `weather` | Non-identifying | Macro weather condition (`clear`, `rain`, `heavy_rain`). |
| `orders.csv` | `payment_mode` | Non-identifying | Payment channel category (`upi`, `card`, `cod`, `wallet`). |
| `orders.csv` | `promo_used` | Non-identifying | Binary promo flag. |
| `orders.csv` | `delivery_time_min` | Non-identifying | Realised delivery duration target. |
| `orders.csv` | `cancelled` | Non-identifying | Binary order cancellation outcome. |
| `orders.csv` | `refund_issued` | Non-identifying | Binary post-order refund outcome. |
| `restaurants.csv` | `restaurant_id` | Direct identifier | Primary key identifying a specific restaurant partner. |
| `restaurants.csv` | `cuisine` | Non-identifying | Broad cuisine category. |
| `restaurants.csv` | `rating` | Non-identifying | Aggregate restaurant rating. |
| `restaurants.csv` | `avg_prep_min` | Non-identifying | Historical average prep time. |
| `restaurants.csv` | `price_tier` | Non-identifying | Coarse price bracket (1 to 3). |
| `customers.csv` | `customer_id` | Direct identifier | Primary key identifying an individual customer. |
| `customers.csv` | `city` | Quasi-identifier | Customer home city. |
| `customers.csv` | `monthly_orders` | Quasi-identifier | Behavioural frequency rate. |
| `customers.csv` | `avg_order_value_inr` | Quasi-identifier | Customer average spend profile. |
| `customers.csv` | `promo_share` | Non-identifying | Proportion of orders with promo. |
| `customers.csv` | `late_night_share` | Non-identifying | Proportion of late-night orders. |
| `interactions.csv` | `user_id` | Direct identifier | Panel user identifier. |
| `interactions.csv` | `restaurant_id` | Quasi-identifier | Rated restaurant identifier. |
| `interactions.csv` | `rating` | Non-identifying | Integer star rating (1 to 5). |
| `tickets.csv` | `ticket_id` | Direct identifier | Primary key identifying a support ticket. |
| `tickets.csv` | `text` | Quasi-identifier | Free-text complaint that can contain user-specific details. |
| `tickets.csv` | `category` | Non-identifying | Support issue label. |
| `anomaly_truth.csv` | `order_id` | Direct identifier | Foreign key identifying injected anomalous orders. |
| `help_center.json` | `doc_id` | Non-identifying | Public policy document code. |
| `help_center.json` | `text` | Non-identifying | Public customer support policy text. |
| `golden_set.json` | `question` | Non-identifying | Synthetic benchmark policy question. |
| `golden_set.json` | `expected_doc_id` | Non-identifying | Reference policy document code. |

### 5c. Governance Documentation
- **ETA Model Card:** `docs/model_card_eta.md`
- **Cancellation-Risk Model Card:** `docs/model_card_cancel_risk.md`
- **Architecture Decision Records & Risk Register:** `docs/decisions.md`
- **End-to-End Verification Log:** `docs/verification_log.md`

### 5d. Three-Band Human Oversight Policy (Derived from Cost Sweep Threshold `t = 0.61`)

| Risk Band | Action | Expected Orders / 1,000 | Cost Implication / 1,000 Orders |
| --- | --- | --- | --- |
| Low Risk (`p < 0.30`) | No intervention (standard automated dispatch) | 507.1 | INR 0 intervention cost; residual unflagged FN dispatch loss ~INR 1354.52 |
| Moderate Risk (`0.30 <= p < 0.61`) | Automated in-app / SMS confirmation prompt (self-serve verify) | 333.6 | Low automated messaging cost (~INR 1/order = INR 333.60); avoids INR 15 agent calls |
| High Risk (`p >= 0.61`) | Proactive human support confirmation call before rider dispatch | 159.3 | INR 15/call × 159.3 orders = INR 2389.50 call spend to prevent INR 120 wasted dispatches |
