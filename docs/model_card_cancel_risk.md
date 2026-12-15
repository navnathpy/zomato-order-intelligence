# Model Card — Cancellation-Risk Classifier (`cancel_pipeline.joblib`)

## 1. Model Details & Intended Use
- **Model:** `XGBClassifier` (`scale_pos_weight=14.2875`, `max_depth=3`, `n_estimators=180`, `learning_rate=0.05`) inside a scikit-learn `Pipeline` with `FunctionTransformer(build_features)` and `ColumnTransformer`.
- **Operating Threshold:** `0.61` (`models/cancel_threshold.json`), tuned on training out-of-fold probabilities to minimise asymmetric business cost (`INR 120` FN vs `INR 15` FP).
- **Version:** `cancel-xgb-v1.0.0`
- **Intended Use:** Identify high-cancellation-risk orders at placement so support operations can place a proactive confirmation call before dispatching a rider.
- **Out-of-Scope Use:** Must **never** be used to automatically cancel customer orders or block payment methods without human/customer confirmation.

## 2. Training Data
- **Source:** `data/train.csv` (9,568 orders; 8,942 non-cancelled, 626 cancelled = `6.54%` positive base rate).
- **Excluded Leaky Columns:** `refund_issued` and `delivery_time_min` (both occur post-order and are unavailable at placement).

## 3. Evaluation Metrics (Held-Out Test Set, n = 2,392)
- **Test Precision-Recall AUC:** `0.3443` (vs `0.0656` no-skill baseline)
- **Operating Cost at `t = 0.61`:** `INR 5,355.35` per 1,000 orders (vs `INR 6,751.67` at default `t = 0.50`)

| City | Test Orders (Positives) | Selection Rate | True Positive Rate (TPR) | False Positive Rate (FPR) | Precision |
| --- | --- | --- | --- | --- | --- |
| Bengaluru | 518 (33) | 0.1602 | 0.4848 | 0.1381 | 0.1928 |
| Delhi | 450 (25) | 0.1356 | 0.56 | 0.1106 | 0.2295 |
| Hyderabad | 426 (29) | 0.1596 | 0.6207 | 0.1259 | 0.2647 |
| Mumbai | 525 (29) | 0.181 | 0.6552 | 0.1532 | 0.2 |
| Pune | 473 (41) | 0.1564 | 0.4878 | 0.125 | 0.2703 |

## 4. Limitations & Ethical Considerations
- **Low precision on rare events:** At a 6.5% base rate, flagging high-recall cohorts incurs false positives (~77% of flagged calls would have completed anyway), which is acceptable only because a INR 15 confirmation call is benign and polite.
- **Fairness sensitivity:** Per-city sample sizes contain only ~27–37 positive cancellations in the test split, creating natural sampling variance in TPR and selection rates across cities; thresholds and call capacity should be audited quarterly so no city or payment segment (such as COD users) experiences undue friction.
