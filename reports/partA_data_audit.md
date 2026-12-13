# Part A — Data Foundation & Statistical Audit

> **Protocol note:** The stratified 80/20 train/test split (`seed=42`, stratified on `cancelled`) was executed immediately after cleaning (`11,960` cleaned rows -> `9568` training rows, `2392` test rows). Every exploratory statistic, IQR outlier fence, imputation median/mode, correlation, and hypothesis test below was computed **strictly on the training set** (`data/train.csv` / `data/train_imputed.csv`). The test set was never used to compute any parameter.

---

## 1. Cleaning, Outlier Flagging & Imputation Log

| Step | Row Count | Tracked Missing Cells | Details |
| --- | --- | --- | --- |
| Raw (`orders.csv`) | 12400 | 1245 | Loaded with `keep_default_na=False, na_values=['']` |
| Cleaning Step 1: Drop exact duplicates | 12000 | 1200 | Removed exact duplicate rows (kept first occurrence) |
| Cleaning Step 2: Standardise strings & weather `NA` -> NaN | 12000 | 1440 | Stripped spaces, standardised `city`, converted `'NA'` in `weather` to missing |
| Cleaning Step 3: Correct types (`order_value_inr`, `order_ts`) | 12000 | 1440 | Parsed currency strings to float and dual date formats explicitly |
| Cleaning Step 4: Remove impossible values (`items == 0`, `distance_km < 0`) | 11960 | 1437 | Dropped zero-item and negative-distance rows; extreme baskets preserved for Part C |
| Task 4a: Train/test split (80/20 stratified) & IQR outlier flag | 9568 train / 2392 test | 1148 train / 289 test | Train IQR fences [-589.00, 2059.00]; flagged 124 train, 30 test (rows kept) |
| Task 4b: Train-only median/mode imputation | 9568 train / 2392 test | 0 train / 0 test | Train medians: distance_km=3.56, prep_time_min=18.20, rider_load=2.00; weather mode='clear' |

**Post-cleaning assertions (`src/cleaning.py::assert_cleaned_orders`):**
- Zero duplicate rows remaining.
- `city` contains exactly the 5 standardised cities: `Bengaluru`, `Delhi`, `Hyderabad`, `Mumbai`, `Pune`.
- `items >= 1` for all rows and `distance_km > 0` for all non-missing rows.
- Every `order_ts` parsed cleanly (zero `NaT`) and falls within `2026-01-01 00:00` to `2026-04-30 23:59` inclusive.
- `order_value_inr` is strictly numeric with zero missing values.
- **Final cleaned row count:** `11960` rows (before split).
- **Outlier flags (`is_value_outlier`, kept intact for Part C):** `124` rows flagged in training set, `30` rows flagged in test set (train Q1 = 404.00, Q3 = 1066.00, IQR = 662.00, upper fence = 2059.00).
- **Imputation:** Zero missing values remain in `data/train_imputed.csv` and `data/test_imputed.csv`; `data/train.csv` and `data/test.csv` intentionally retain missing values for inside-CV imputation in Part B.

---

## 2. Data Quality Assessment (4 Dimensions)

| Dimension | Concrete Defect Found | Affected Rows | Fixing Step (Task 2) |
| --- | --- | --- | --- |
| Accuracy | Impossible values: `items == 0` (25 rows) and `distance_km < 0` (15 rows), plus 400 exact duplicate rows | 40 impossible + 400 duplicate | Cleaning Step 1 (duplicates) & Cleaning Step 4 (impossible values) |
| Completeness | Missing numeric cells across `distance_km`, `prep_time_min`, `rider_load` (1200 cells) and `'NA'` string placeholders in `weather` (240 rows) | 240 weather `'NA'` rows; 1200 numeric missing cells (after dedup) | Cleaning Step 2 (`'NA'` -> NaN), then Task 4b (train-only median/mode imputation) |
| Consistency | Mixed date formats (2400 DD/MM/YYYY rows), non-standard city casing/spaces/Bangalore (1438 rows), and currency-formatted `order_value_inr` (1200 rows) | 2400 dates; 1438 cities; 1200 currency strings | Cleaning Step 2 (city standardisation) & Cleaning Step 3 (type & dual-date parsing) |
| Timeliness | None found outside stated window (2026-01-01 00:00 to 2026-04-30 23:59) or in the future | 0 rows | Verified in Cleaning Step 3 & Task 3 assertions |

---

## 3. Merged Training Tables (Pandas) & Vectorised NumPy Verification

Left-joining `data/train_imputed.csv` with `data/restaurants.csv` (`indicator="_merge_restaurant"`) and `data/customers.csv` (dropping duplicate `city`, `indicator="_merge_customer"`) produced **0 `left_only` unmatched rows** on both merges.

### 3a. Mean Delivery Time, Order Count & Cancellation Rate by City and Weather (Training Set)

| City | Weather | Mean Delivery Time (min) | Order Count | Cancellation Rate |
| --- | --- | --- | --- | --- |
| Bengaluru | clear | 51.68 | 1332 | 5.93% |
| Bengaluru | heavy_rain | 65.62 | 140 | 16.43% |
| Bengaluru | rain | 57.99 | 420 | 5.24% |
| Delhi | clear | 51.39 | 1304 | 5.21% |
| Delhi | heavy_rain | 64.71 | 149 | 13.42% |
| Delhi | rain | 57.21 | 409 | 4.65% |
| Hyderabad | clear | 51.42 | 1249 | 5.68% |
| Hyderabad | heavy_rain | 65.84 | 119 | 11.76% |
| Hyderabad | rain | 56.65 | 365 | 6.3% |
| Mumbai | clear | 51.5 | 1502 | 7.32% |
| Mumbai | heavy_rain | 64.61 | 186 | 13.44% |
| Mumbai | rain | 58.15 | 431 | 7.42% |
| Pune | clear | 51.62 | 1372 | 5.1% |
| Pune | heavy_rain | 67.69 | 162 | 16.05% |
| Pune | rain | 57.22 | 428 | 5.61% |

### 3b. Percentage of Orders Exceeding 60 Minutes by City (Training Set)

| City | % Orders with delivery_time_min > 60 |
| --- | --- |
| Bengaluru | 30.29% |
| Delhi | 30.72% |
| Hyderabad | 29.2% |
| Mumbai | 30.11% |
| Pune | 30.02% |

### 3c. NumPy 5 × 3 Mean Delivery Time Matrix (City × Weather) & Verification

| City | clear (min) | heavy_rain (min) | rain (min) |
| --- | --- | --- | --- |
| Bengaluru | 51.68 | 65.62 | 57.99 |
| Delhi | 51.39 | 64.71 | 57.21 |
| Hyderabad | 51.42 | 65.84 | 56.65 |
| Mumbai | 51.5 | 64.61 | 58.15 |
| Pune | 51.62 | 67.69 | 57.22 |

- **Maximum absolute difference (NumPy vs Pandas, % > 60 min):** `0.00e+00`
- **Maximum absolute difference (NumPy vs Pandas, 5 × 3 mean matrix):** `1.07e-13`
- **Assertion status:** Passed (`max_abs_diff = 1.07e-13 < 1e-6`, computed with Boolean masks and axis reductions, zero Python loops over rows).

---

## 4. Exploratory Analysis (Training Set Only)

### 4a. Skewness Before and After Log Transform

| Column | Skewness (Raw Train) | Skewness (Log Transform) |
| --- | --- | --- |
| delivery_time_min | 0.7173 | -0.0892 |
| order_value_inr | 10.5778 | 0.6672 |

### 4b. Top 3 Features Most Correlated with `delivery_time_min`

Candidate numeric features evaluated (excluding IDs, target, and post-outcome columns `cancelled` and `refund_issued`): `items, order_value_inr, distance_km, prep_time_min, rider_load, promo_used, rating, avg_prep_min, price_tier`.

| Rank | Feature | Pearson Correlation with delivery_time_min |
| --- | --- | --- |
| 1 | distance_km | 0.782 |
| 2 | prep_time_min | 0.3703 |
| 3 | avg_prep_min | 0.331 |

---

## 5. Hypothesis Tests (Imputed Training Set, α = 0.05)

### Test 1 — Clear vs Rain Delivery Time (Normality Check + Group Comparison)
- **Normality check (Shapiro-Wilk on n = 500 random sample each, seed = 42):**
  - `clear`: $W = 0.9619$, $p = 4.314e-10$
  - `rain`: $W = 0.9763$, $p = 3.071e-07$
- **Test choice justification:** Because at least one Shapiro-Wilk p-value is below 0.05 (the delivery-time distribution is right-skewed), the normality assumption is rejected and the non-parametric Mann-Whitney U test is used.
- **Test used:** Mann-Whitney U test
- **$H_0$:** Delivery times under `clear` and `rain` weather have the same distribution / location.
- **$H_1$:** Delivery times under `clear` and `rain` weather differ.
- **Test statistic:** `5216525.0000` | **p-value:** `3.270e-65` | **Significance level:** `0.05`
- **Business decision:** Reject H0 (p = 3.270e-65 < 0.05): rainy weather significantly increases delivery times (mean 57.47 min vs 51.52 min in clear weather; median 55.50 vs 49.70 min), so ETA promises must incorporate live weather adjustments.

### Test 2 — Delivery Time Across the Five Cities
- **Test used:** Kruskal-Wallis H test (selected consistently with the Test 1 normality result).
- **$H_0$:** Delivery time distributions are identical across all five cities (Bengaluru, Delhi, Hyderabad, Mumbai, Pune).
- **$H_1$:** At least one city has a different delivery time distribution.
- **Test statistic:** `2.9936` | **p-value:** `0.5589` | **Significance level:** `0.05`
- **Business decision:** Fail to reject H0 (p = 0.5589 >= 0.05): delivery times are statistically consistent across the five cities, meaning ETA differences are driven by order-level factors (distance, prep time, load, weather) rather than city alone.

### Test 3 — Independence of `payment_mode` and `cancelled`
- **Test used:** Pearson Chi-Square test of independence ($\text{dof} = 3$).
- **$H_0$:** `payment_mode` and `cancelled` are statistically independent.
- **$H_1$:** `payment_mode` and `cancelled` are associated (not independent).
- **Test statistic ($\chi^2$):** `182.2249` | **p-value:** `2.917e-39` | **Significance level:** `0.05`

**Observed Frequencies (Training Set):**

| payment_mode | Not Cancelled (0) | Cancelled (1) |
| --- | --- | --- |
| card | 1841 | 96 |
| cod | 1574 | 247 |
| upi | 4653 | 245 |
| wallet | 874 | 38 |

**Expected Frequencies under $H_0$:**

| payment_mode | Not Cancelled (0) | Cancelled (1) |
| --- | --- | --- |
| card | 1810.27 | 126.73 |
| cod | 1701.86 | 119.14 |
| upi | 4577.54 | 320.46 |
| wallet | 852.33 | 59.67 |

- **Business decision:** Reject H0 (p = 2.917e-39 < 0.05): cancellation rates are strongly associated with payment mode (notably elevated on COD orders), making `payment_mode` an important risk feature.
- **Causation caveat:** A statistically significant chi-square association does not prove that a payment method causes cancellations, because unobserved confounders (such as lower purchase commitment among customers who select cash-on-delivery when hesitant) can drive both payment choice and cancellation behaviour.

### Test 4 — 95% Confidence Interval for Mean Delivery Time & Error Types
- **Training sample stats:** $n = 9568$, $\bar{x} = 53.9166$ min, $s = 14.5575$ min.
- **95% Confidence Interval ($\bar{x} \pm 1.96 \cdot s / \sqrt{n}$):** `[53.6249, 54.2083]` minutes (margin of error $\pm 0.2917$ min).
- **Interpretation:** Under repeated random sampling of orders from this population, 95% of intervals constructed with this procedure will contain the true population mean delivery time.
- **Type I and Type II errors (for Test 1):** A Type I error (false positive) would conclude that rain changes delivery time when it actually has no effect (unnecessarily inflating customer-facing ETAs and hurting conversion), whereas a Type II error (false negative) would fail to detect a real rain delay (promising unrealistically fast ETAs and triggering late-delivery complaints and wallet credits).
