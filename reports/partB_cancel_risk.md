# Part B, Stage 2 — Cancellation-Risk Classifier

## 1. Problem Framing & Class Imbalance Diagnostics (Task 9)

- **Positive class:** `cancelled = 1` (an order falls apart before delivery).
- **Training set (`data/train.csv`, n = 9568):** `8942` non-cancelled (`0`), `626` cancelled (`1`), positive rate = **`6.5426%`**.
- **Test set (`data/test.csv`, n = 2392):** `2235` non-cancelled (`0`), `157` cancelled (`1`), positive rate = **`6.5635%`**.
- **Never-cancelled dummy classifier accuracy:** `93.4574%` (train) / **`93.4365%`** (test).
- **No-skill Precision-Recall AUC:** `0.0654` (train) / **`0.0656`** (test, equal to the positive base rate).
- **Why Accuracy and ROC-AUC are poor headline metrics here:** Because ~93.5% of orders are not cancelled, a useless classifier that predicts zero cancellations achieves ~93.5% accuracy, and ROC-AUC remains overly optimistic because its false-positive rate is diluted by the huge pool of true negatives. Precision-Recall AUC focuses directly on the rare positive class, penalising false alarms while rewarding true cancellation detection.

---

## 2. Leakage Audit with Evidence (Task 10)

- **Leaky Logistic Regression (including `refund_issued` and `delivery_time_min`):** Test ROC-AUC = **`0.9978`** (Test PR-AUC = `0.9599` — reporting figure only).
- **Why these columns leak:** `refund_issued` is recorded only *after* a cancellation or post-delivery dispute occurs (almost every cancelled order gets `refund_issued = 1`), and `delivery_time_min` is the realised completion time that does not exist at order placement. Both are permanently excluded from all models below.

### Stage 2 Leakage & Availability Register

| Column (`orders.csv`) | Status | Reason |
| --- | --- | --- |
| `cancelled` | Excluded (Target) | Binary classification target for Part B Stages 2 & 3. |
| `refund_issued` | Excluded (Leakage) | Post-outcome refund flag; leaks cancellation outcome directly (inflates ROC-AUC to near-1.0). |
| `delivery_time_min` | Excluded (Leakage) | Actual realised delivery duration is only observed after delivery completes, never at order placement. |
| `order_id` | Excluded | Surrogate sequential identifier with no generalisable risk signal. |
| `customer_id` | Excluded | High-cardinality user ID excluded from order-level classifier. |
| `is_value_outlier` | Excluded | Offline Part A/C audit indicator; raw `order_value_inr` is passed directly. |
| `prep_time_min` | Kept (Available) | Consistent with Stage 1: estimated kitchen prep time is available from restaurant telemetry at order placement. |
| `rider_load` | Kept (Available) | Consistent with Stage 1: nearby rider load is available from live dispatch telemetry at order placement. |

---

## 3. Baseline Logistic Regression & Hand-Verified Metrics (Task 11)

Both models use the leak-free `build_features` pipeline with `OneHotEncoder(drop="first", handle_unknown="ignore")`.

### Default Logistic Regression (Threshold = 0.50, Test Set)

| Actual / Predicted | Predicted: 0 | Predicted: 1 |
| --- | --- | --- |
| Actual: Not Cancelled (0) | 2227 | 8 |
| Actual: Cancelled (1) | 144 | 13 |

- **Precision:** `0.6190` | **Recall:** `0.0828` | **F1:** `0.1461`
- **Hand-verification assertion:** Computed directly from `TP=13`, `FP=8`, `FN=144` and asserted equal to scikit-learn within `1e-12` (**passed**).

### Class Predictions vs. Predicted Probabilities (5 Test Orders)

| order_id | Actual cancelled | Predicted Probability P(y=1) | Class Prediction (threshold=0.50) |
| --- | --- | --- | --- |
| 108498.0 | 1.0 | 0.8194 | 1.0 |
| 101997.0 | 0.0 | 0.5085 | 1.0 |
| 103140.0 | 1.0 | 0.2718 | 0.0 |
| 109392.0 | 0.0 | 0.0364 | 0.0 |
| 107441.0 | 0.0 | 0.0 | 0.0 |

Probabilities expose continuous risk rankings (e.g., orders at `0.15–0.45` carry 2x–7x baseline cancellation risk even though a hard `0.50` cutoff converts them all to `0`), which is why thresholding by business cost is essential.

### Class-Weighted Logistic Regression (`class_weight="balanced"`, Threshold = 0.50, Test Set)

| Actual / Predicted | Predicted: 0 | Predicted: 1 |
| --- | --- | --- |
| Actual: Not Cancelled (0) | 1646 | 589 |
| Actual: Cancelled (1) | 42 | 115 |

- **Precision:** `0.1634` | **Recall:** `0.7325` | **F1:** `0.2671` (hand-verified within `1e-12`, **passed**).

---

## 4. Five-Approach Comparison in Stratified 5-Fold CV (Task 12)

Evaluated on identical `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` folds. Approach `(c)` wraps `SMOTE(random_state=42)` inside `imblearn.pipeline.Pipeline` so synthetic minority samples are generated **strictly inside each training fold** (never on validation folds or test data). Approach `(e)` uses `scale_pos_weight = 14.2843`.

| Approach | CV Precision | CV Recall | CV F1 | CV PR-AUC Mean | CV PR-AUC Std | CV ROC-AUC |
| --- | --- | --- | --- | --- | --- | --- |
| (a) Logistic Regression (default) | 0.4894 | 0.0495 | 0.0894 | 0.2631 | 0.0353 | 0.779 |
| (b) Logistic Regression (class_weight='balanced') | 0.1531 | 0.6854 | 0.2502 | 0.2514 | 0.0299 | 0.7767 |
| (c) Logistic Regression + SMOTE (inside fold) | 0.1539 | 0.687 | 0.2514 | 0.2545 | 0.0304 | 0.7755 |
| (d) Random Forest (class_weight='balanced') | 0.2303 | 0.4154 | 0.2959 | 0.2449 | 0.0314 | 0.7666 |
| (e) XGBoost (scale_pos_weight) | 0.1694 | 0.6486 | 0.2686 | 0.2707 | 0.0306 | 0.7817 |

- **Selection decision:** Note: The top two approaches (`(e) XGBoost (scale_pos_weight)` at `0.2707` ± `0.0306` and `(a) Logistic Regression (default)` at `0.2631`) differ by `0.0077`, which is less than one fold standard deviation (`0.0306`), constituting a statistical near-tie. Following the pre-stated selection criterion, `(e) XGBoost (scale_pos_weight)` is selected as the champion model.

---

## 5. Interpretable Decision Tree, Pruning & Root Gini Check (Task 13)

| Tree Model | Train PR-AUC | Test PR-AUC | Train–Test Gap |
| --- | --- | --- | --- |
| Unpruned `DecisionTreeClassifier(criterion="gini")` | `1.0000` | `0.0796` | `0.9204` |
| Pruned (`max_depth=4, min_samples_leaf=30`) | `0.2136` | `0.2102` | `0.0034` |

- **Effect of pruning:** Constraining tree depth to 4 and leaf size to 30 collapses the train–test PR-AUC gap from `0.9204` to `0.0034` while raising out-of-sample PR-AUC from `0.0796` to `0.2102`.
- **Root Gini impurity verification:** Hand-computed $1 - (p_0^2 + p_1^2) = 1 - (0.934574^2 + 0.065426^2) = 0.1222916096$ matches scikit-learn's `tree_.impurity[0] = 0.1222916096` (difference `< 1e-9`, **passed**).

### Pruned Tree Rules (`max_depth=4`)

```text
|--- distance_km <= 1.52
|   |--- payment_mode_cod <= 0.50
|   |   |--- order_value_inr <= 0.02
|   |   |   |--- rider_load <= 0.36
|   |   |   |   |--- class: 0
|   |   |   |--- rider_load >  0.36
|   |   |   |   |--- class: 0
|   |   |--- order_value_inr >  0.02
|   |   |   |--- rider_load <= 1.07
|   |   |   |   |--- class: 0
|   |   |   |--- rider_load >  1.07
|   |   |   |   |--- class: 0
|   |--- payment_mode_cod >  0.50
|   |   |--- rider_load <= 1.78
|   |   |   |--- order_value_inr <= 0.05
|   |   |   |   |--- class: 0
|   |   |   |--- order_value_inr >  0.05
|   |   |   |   |--- class: 0
|   |   |--- rider_load >  1.78
|   |   |   |--- order_value_inr <= -0.07
|   |   |   |   |--- class: 0
|   |   |   |--- order_value_inr >  -0.07
|   |   |   |   |--- class: 1
|--- distance_km >  1.52
|   |--- rider_load <= 0.36
|   |   |--- payment_mode_cod <= 0.50
|   |   |   |--- order_value_inr <= -0.00
|   |   |   |   |--- class: 0
|   |   |   |--- order_value_inr >  -0.00
|   |   |   |   |--- class: 0
|   |   |--- payment_mode_cod >  0.50
|   |   |   |--- order_value_inr <= -0.16
|   |   |   |   |--- class: 0
|   |   |   |--- order_value_inr >  -0.16
|   |   |   |   |--- class: 0
|   |--- rider_load >  0.36
|   |   |--- order_value_inr <= -0.27
|   |   |   |--- class: 0
|   |   |--- order_value_inr >  -0.27
|   |   |   |--- cuisine_Pizza <= 0.50
|   |   |   |   |--- class: 0
|   |   |   |--- cuisine_Pizza >  0.50
|   |   |   |   |--- class: 0
```

---

## 6. Business-Cost Threshold Tuning (Task 14)

- **Cost function:** $\text{Cost per 1,000 orders} = \frac{120 \cdot \text{FN} + 15 \cdot \text{FP}}{N} \times 1000$ (INR 120 missed cancellation / wasted dispatch vs INR 15 proactive confirmation call).
- **Protocol:** Swept thresholds `0.05` to `0.95` (step `0.01`) strictly on training out-of-fold probabilities of `(e) XGBoost (scale_pos_weight)`.
- **Selected cost-optimal threshold:** **`0.61`** (saved to `models/cancel_threshold.json`, OOF cost = `INR 5628.14` / 1,000 orders).

### Out-of-Fold Cost Sweep Snapshot (Training Set)

| Threshold | OOF Cost (INR / 1,000) | OOF Recall | OOF Precision |
| --- | --- | --- | --- |
| 0.05 | 13703.49 | 0.9984 | 0.0668 |
| 0.1 | 12559.05 | 0.9824 | 0.072 |
| 0.15 | 11231.19 | 0.9537 | 0.0793 |
| 0.2 | 9972.3 | 0.9169 | 0.0881 |
| 0.3 | 7829.22 | 0.8466 | 0.1114 |
| 0.5 | 5878.97 | 0.6486 | 0.1694 |
| 0.61 | 5628.14 | 0.5096 | 0.2195 |
| 0.7 | 5900.92 | 0.3722 | 0.2732 |
| 0.9 | 7589.36 | 0.0367 | 0.575 |

### Fixed Threshold Applied to Test Set (`0.61` vs `0.50`)

- **Test PR-AUC:** `0.3443` | **Test ROC-AUC:** `0.7971`

| Threshold | Test Cost (INR / 1,000 orders) | Test Recall | Test Precision | Flagged Rate |
| --- | --- | --- | --- | --- |
| 0.61 (Cost-Optimal OOF) | 5355.35 | 0.5541 | 0.2283 | 15.93% |
| 0.50 (Default) | 5568.56 | 0.6815 | 0.1798 | 24.87% |

**Test Confusion Matrix at Cost-Optimal Threshold (`0.61`):**

| Actual / Predicted | Predicted: 0 | Predicted: 1 |
| --- | --- | --- |
| Actual: Not Cancelled (0) | 1941 | 294 |
| Actual: Cancelled (1) | 70 | 87 |

**Test Confusion Matrix at Default Threshold (`0.50`):**

| Actual / Predicted | Predicted: 0 | Predicted: 1 |
| --- | --- | --- |
| Actual: Not Cancelled (0) | 1747 | 488 |
| Actual: Cancelled (1) | 50 | 107 |

---

## 7. SHAP Explanations & Additivity Verification (Task 15)

Computed with `shap.TreeExplainer` on the XGBoost classifier (output space: raw log-odds margin, `predict(X, output_margin=True)`).

### Global Top-5 Features by Mean |SHAP|

| Rank | Feature | Mean |SHAP| (log-odds) |
| --- | --- | --- |
| 1 | `rider_load` | 0.469 |
| 2 | `order_value_inr` | 0.427 |
| 3 | `payment_mode_cod` | 0.4126 |
| 4 | `distance_km` | 0.4023 |
| 5 | `promo_used` | 0.2273 |

### Local Explanations & Additivity Check (3 Test Orders)

| Case | order_id | Pred Prob | Base Value | Top 3 Feature Contributions (log-odds) | Base + Sum(SHAP) | Raw Margin | Abs Diff |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Highest Predicted Risk | 107570 | 0.9449 | +0.0642 | `distance_km` (+0.7644), `weather_heavy_rain` (+0.7589), `payment_mode_cod` (+0.5106) | +2.8410 | +2.8410 | 1.67e-06 |
| Near-Median Risk | 104347 | 0.2937 | +0.0642 | `rider_load` (+0.8689), `promo_used` (-0.5848), `payment_mode_cod` (-0.4051) | -0.8776 | -0.8776 | 2.41e-07 |
| Lowest Predicted Risk | 100533 | 0.0185 | +0.0642 | `order_value_inr` (-1.2945), `rider_load` (-0.9719), `distance_km` (-0.5886) | -3.9738 | -3.9737 | 1.27e-06 |

- **Additivity assertion:** `abs(base_value + sum(shap_values) - raw_margin) < 1e-4` **passed** for all three orders.
- **Plain-language operations explanations:**
  1. **Highest risk:** Order #107570 (Pune, COD, weather=heavy_rain, distance=10.66 km, INR 1353) receives a predicted cancellation probability of 94.5% primarily because `distance_km` (pushes risk up by +0.76 log-odds), `weather_heavy_rain` (pushes risk up by +0.76 log-odds), and `payment_mode_cod` (pushes risk up by +0.51 log-odds).
  2. **Near-median risk:** Order #104347 (Bengaluru, UPI, weather=clear, distance=nan km, INR 788) receives a predicted cancellation probability of 29.4% primarily because `rider_load` (pushes risk up by +0.87 log-odds), `promo_used` (pulls risk down by -0.58 log-odds), and `payment_mode_cod` (pulls risk down by -0.41 log-odds).
  3. **Lowest risk:** Order #100533 (Bengaluru, CARD, weather=clear, distance=1.93 km, INR 124) receives a predicted cancellation probability of 1.8% primarily because `order_value_inr` (pulls risk down by -1.29 log-odds), `rider_load` (pulls risk down by -0.97 log-odds), and `distance_km` (pulls risk down by -0.59 log-odds).

---

## 8. Saved Artefacts (Task 16)

- **Pipeline:** `models/cancel_pipeline.joblib` (`0.0470 MB`, limit `< 25 MB`, SHA-256: `8b17e29672121009b4420c1b20b72b42a11d5867b88b1aafce846bea6f9b4eeb`)
- **Threshold file:** `models/cancel_threshold.json` (`threshold = 0.61`)
- **Reload check:** Reloaded `models/cancel_pipeline.joblib` and verified exact `predict_proba` parity (`atol=1e-9`) on the first 5 rows of `data/test.csv`: `[0.176, 0.6416, 0.1341, 0.0318, 0.8921]`.
