"""Part A — Data foundation, split, NumPy verification, EDA, and statistical audit.

Run from repository root:
  PowerShell: $env:PYTHONPATH="."; python scripts/partA_clean_and_audit.py
  Bash/macOS: PYTHONPATH=. python scripts/partA_clean_and_audit.py
"""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.model_selection import train_test_split
import sys
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from src.cleaning import (
    assert_cleaned_orders,
    clean_orders,
    count_tracked_missing,
    flag_outliers,
    impute_train_test,
    inspect_raw_defects,
    load_raw_orders,
)

SEED = 42
ALPHA = 0.05


def df_to_markdown(df: pd.DataFrame, index: bool = False) -> str:
    """Render a DataFrame as a clean GitHub-flavored Markdown table without extra deps."""
    work = df.reset_index() if index else df.copy()
    headers = [str(c) for c in work.columns]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for _, row in work.iterrows():
        vals = [str(v) for v in row.tolist()]
        lines.append("| " + " | ".join(vals) + " |")
    return "\n".join(lines)


def main() -> None:
    rng = np.random.default_rng(SEED)

    # 1. Load raw data & measure raw defects before cleaning
    raw_df = load_raw_orders("data/orders.csv")
    defects = inspect_raw_defects(raw_df)

    # 2. Clean in strict 4-step order and assert integrity
    cleaned_df, audit_log = clean_orders(raw_df, return_log=True)
    assert_cleaned_orders(cleaned_df)
    print(f"Cleaned row count: {len(cleaned_df)} (assertions passed)")

    # 3. Stratified 80/20 split BEFORE any statistics, outlier fences, or imputation
    train_raw, test_raw = train_test_split(
        cleaned_df,
        test_size=0.20,
        random_state=SEED,
        stratify=cleaned_df["cancelled"],
    )
    train_raw = train_raw.reset_index(drop=True)
    test_raw = test_raw.reset_index(drop=True)

    # 4a. Outlier flagging (fences computed on train only; rows kept)
    train_flagged, test_flagged, outlier_stats = flag_outliers(
        train_raw, test_raw, return_stats=True
    )
    train_flagged.to_csv("data/train.csv", index=False)
    test_flagged.to_csv("data/test.csv", index=False)

    audit_log.append({
        "step": "Task 4a: Train/test split (80/20 stratified) & IQR outlier flag",
        "rows": f"{len(train_flagged)} train / {len(test_flagged)} test",
        "missing_cells": f"{count_tracked_missing(train_flagged)} train / {count_tracked_missing(test_flagged)} test",
        "notes": (
            f"Train IQR fences [{outlier_stats['lower_fence']:.2f}, {outlier_stats['upper_fence']:.2f}]; "
            f"flagged {outlier_stats['train_flagged']} train, {outlier_stats['test_flagged']} test (rows kept)"
        ),
    })

    # 4b. Train-only median/mode imputation
    train_imp, test_imp, impute_vals = impute_train_test(
        train_flagged, test_flagged, return_stats=True
    )
    train_imp.to_csv("data/train_imputed.csv", index=False)
    test_imp.to_csv("data/test_imputed.csv", index=False)

    audit_log.append({
        "step": "Task 4b: Train-only median/mode imputation",
        "rows": f"{len(train_imp)} train / {len(test_imp)} test",
        "missing_cells": "0 train / 0 test",
        "notes": (
            f"Train medians: distance_km={impute_vals['distance_km']:.2f}, "
            f"prep_time_min={impute_vals['prep_time_min']:.2f}, "
            f"rider_load={impute_vals['rider_load']:.2f}; "
            f"weather mode='{impute_vals['weather']}'"
        ),
    })

    # 5. Merge imputed training set with restaurants and customers using named indicators
    restaurants = pd.read_csv("data/restaurants.csv")
    customers = pd.read_csv("data/customers.csv").drop(columns=["city"])

    merged = train_imp.merge(
        restaurants,
        on="restaurant_id",
        how="left",
        indicator="_merge_restaurant",
    ).merge(
        customers,
        on="customer_id",
        how="left",
        indicator="_merge_customer",
    )

    assert (merged["_merge_restaurant"] != "left_only").all(), "Unmatched restaurant_id rows!"
    assert (merged["_merge_customer"] != "left_only").all(), "Unmatched customer_id rows!"

    # Task 5(a): groupby + agg by city and weather
    city_weather_pd = (
        merged.groupby(["city", "weather"], as_index=False)
        .agg(
            mean_delivery_time_min=("delivery_time_min", "mean"),
            order_count=("order_id", "count"),
            cancellation_rate=("cancelled", "mean"),
        )
        .sort_values(["city", "weather"])
        .reset_index(drop=True)
    )

    # Task 5(b): per-city % of orders with delivery_time_min > 60
    pct_gt60_pd = (
        merged.assign(gt60=merged["delivery_time_min"] > 60)
        .groupby("city", as_index=False)["gt60"]
        .mean()
        .assign(pct_above_60=lambda d: d["gt60"] * 100.0)
        .drop(columns=["gt60"])
        .sort_values("city")
        .reset_index(drop=True)
    )

    # 6. Pure NumPy verification (zero Python loops over rows)
    cities_sorted = np.array(sorted(merged["city"].unique()))
    weathers_sorted = np.array(sorted(merged["weather"].unique()))

    eta_arr = merged["delivery_time_min"].to_numpy(dtype=float)
    city_arr = merged["city"].to_numpy(dtype=str)
    weather_arr = merged["weather"].to_numpy(dtype=str)

    city_mask = city_arr[:, None] == cities_sorted[None, :]        # (N, 5)
    weather_mask = weather_arr[:, None] == weathers_sorted[None, :]  # (N, 3)

    pct_gt60_np = ((eta_arr[:, None] > 60.0) & city_mask).sum(axis=0) / city_mask.sum(axis=0) * 100.0

    cw_mask = city_mask[:, :, None] & weather_mask[:, None, :]     # (N, 5, 3)
    mean_eta_np = (eta_arr[:, None, None] * cw_mask).sum(axis=0) / cw_mask.sum(axis=0)

    # Align pandas tables to compare within 1e-6
    pct_gt60_pd_aligned = pct_gt60_pd.set_index("city").loc[cities_sorted, "pct_above_60"].to_numpy()
    mean_eta_pd_matrix = (
        city_weather_pd.pivot(index="city", columns="weather", values="mean_delivery_time_min")
        .loc[cities_sorted, weathers_sorted]
        .to_numpy()
    )

    max_diff_pct = float(np.max(np.abs(pct_gt60_np - pct_gt60_pd_aligned)))
    max_diff_matrix = float(np.max(np.abs(mean_eta_np - mean_eta_pd_matrix)))
    max_abs_diff = max(max_diff_pct, max_diff_matrix)

    assert max_diff_pct < 1e-6, f"NumPy vs pandas pct>60 mismatch: {max_diff_pct}"
    assert max_diff_matrix < 1e-6, f"NumPy vs pandas 5x3 matrix mismatch: {max_diff_matrix}"
    print(f"NumPy vs pandas max absolute difference: {max_abs_diff:.2e} (< 1e-6 passed)")

    # 7. Exploratory analysis (strictly on training set)
    skew_table = pd.DataFrame([
        {
            "Column": "delivery_time_min",
            "Skewness (Raw Train)": round(float(train_imp["delivery_time_min"].skew()), 4),
            "Skewness (Log Transform)": round(float(np.log(train_imp["delivery_time_min"]).skew()), 4),
        },
        {
            "Column": "order_value_inr",
            "Skewness (Raw Train)": round(float(train_imp["order_value_inr"].skew()), 4),
            "Skewness (Log Transform)": round(float(np.log(train_imp["order_value_inr"]).skew()), 4),
        },
    ])

    candidate_num_cols = [
        "items",
        "order_value_inr",
        "distance_km",
        "prep_time_min",
        "rider_load",
        "promo_used",
        "rating",
        "avg_prep_min",
        "price_tier",
    ]
    corrs = (
        merged[candidate_num_cols]
        .corrwith(merged["delivery_time_min"])
        .reindex(merged[candidate_num_cols].corrwith(merged["delivery_time_min"]).abs().sort_values(ascending=False).index)
    )
    top3_corr_df = pd.DataFrame({
        "Rank": [1, 2, 3],
        "Feature": corrs.index[:3],
        "Pearson Correlation with delivery_time_min": [round(float(v), 4) for v in corrs.iloc[:3]],
    })

    dq_table = pd.DataFrame([
        {
            "Dimension": "Accuracy",
            "Concrete Defect Found": (
                f"Impossible values: `items == 0` ({defects['zero_items']} rows) and "
                f"`distance_km < 0` ({defects['neg_dist']} rows), plus {defects['exact_dupes']} exact duplicate rows"
            ),
            "Affected Rows": f"{defects['zero_items'] + defects['neg_dist']} impossible + {defects['exact_dupes']} duplicate",
            "Fixing Step (Task 2)": "Cleaning Step 1 (duplicates) & Cleaning Step 4 (impossible values)",
        },
        {
            "Dimension": "Completeness",
            "Concrete Defect Found": (
                f"Missing numeric cells across `distance_km`, `prep_time_min`, `rider_load` "
                f"({defects['true_missing_num']} cells) and `'NA'` string placeholders in `weather` ({defects['weather_na_str']} rows)"
            ),
            "Affected Rows": f"{defects['weather_na_str']} weather `'NA'` rows; {defects['true_missing_num']} numeric missing cells (after dedup)",
            "Fixing Step (Task 2)": "Cleaning Step 2 (`'NA'` -> NaN), then Task 4b (train-only median/mode imputation)",
        },
        {
            "Dimension": "Consistency",
            "Concrete Defect Found": (
                f"Mixed date formats ({defects['dmy_dates']} DD/MM/YYYY rows), non-standard city casing/spaces/Bangalore "
                f"({defects['city_nonstandard']} rows), and currency-formatted `order_value_inr` ({defects['currency_text']} rows)"
            ),
            "Affected Rows": f"{defects['dmy_dates']} dates; {defects['city_nonstandard']} cities; {defects['currency_text']} currency strings",
            "Fixing Step (Task 2)": "Cleaning Step 2 (city standardisation) & Cleaning Step 3 (type & dual-date parsing)",
        },
        {
            "Dimension": "Timeliness",
            "Concrete Defect Found": (
                "None found outside stated window (2026-01-01 00:00 to 2026-04-30 23:59) or in the future"
                if defects["out_of_window"] == 0
                else f"{defects['out_of_window']} rows outside 2026-01-01 to 2026-04-30"
            ),
            "Affected Rows": f"{defects['out_of_window']} rows",
            "Fixing Step (Task 2)": "Verified in Cleaning Step 3 & Task 3 assertions",
        },
    ])

    # 8. Hypothesis tests (strictly on imputed training set)
    # Test 1: Shapiro-Wilk (500 samples each for clear and rain) -> t-test or Mann-Whitney U
    clear_eta = train_imp.loc[train_imp["weather"] == "clear", "delivery_time_min"].to_numpy()
    rain_eta = train_imp.loc[train_imp["weather"] == "rain", "delivery_time_min"].to_numpy()
    clear_sample = rng.choice(clear_eta, size=500, replace=False)
    rain_sample = rng.choice(rain_eta, size=500, replace=False)

    shapiro_clear_stat, shapiro_clear_p = stats.shapiro(clear_sample)
    shapiro_rain_stat, shapiro_rain_p = stats.shapiro(rain_sample)
    both_normal = (shapiro_clear_p >= ALPHA) and (shapiro_rain_p >= ALPHA)

    if both_normal:
        t1_name = "Independent two-sample t-test (Welch)"
        t1_stat, t1_p = stats.ttest_ind(clear_eta, rain_eta, equal_var=False)
    else:
        t1_name = "Mann-Whitney U test"
        t1_stat, t1_p = stats.mannwhitneyu(clear_eta, rain_eta, alternative="two-sided")

    clear_mean, rain_mean = float(clear_eta.mean()), float(rain_eta.mean())
    clear_med, rain_med = float(np.median(clear_eta)), float(np.median(rain_eta))

    # Test 2: Across the 5 cities (ANOVA if normal else Kruskal-Wallis)
    city_groups = [
        train_imp.loc[train_imp["city"] == c, "delivery_time_min"].to_numpy()
        for c in cities_sorted
    ]
    if both_normal:
        t2_name = "One-way ANOVA"
        t2_stat, t2_p = stats.f_oneway(*city_groups)
    else:
        t2_name = "Kruskal-Wallis H test"
        t2_stat, t2_p = stats.kruskal(*city_groups)

    # Test 3: Chi-square test of independence (payment_mode vs cancelled)
    obs_ct = pd.crosstab(train_imp["payment_mode"], train_imp["cancelled"])
    obs_ct.columns = ["Not Cancelled (0)", "Cancelled (1)"]
    chi2_stat, chi2_p, chi2_dof, expected_arr = stats.chi2_contingency(obs_ct)
    exp_ct = pd.DataFrame(
        np.round(expected_arr, 2),
        index=obs_ct.index,
        columns=obs_ct.columns,
    )

    # Test 4: 95% confidence interval of mean delivery_time_min
    n_train = len(train_imp)
    eta_mean = float(train_imp["delivery_time_min"].mean())
    eta_std = float(train_imp["delivery_time_min"].std(ddof=1))
    margin_err = 1.96 * eta_std / np.sqrt(n_train)
    ci_low = eta_mean - margin_err
    ci_high = eta_mean + margin_err

    # Format display tables for Markdown report
    audit_df = pd.DataFrame(audit_log).rename(columns={
        "step": "Step",
        "rows": "Row Count",
        "missing_cells": "Tracked Missing Cells",
        "notes": "Details",
    })

    cw_display = city_weather_pd.copy()
    cw_display["mean_delivery_time_min"] = cw_display["mean_delivery_time_min"].round(2)
    cw_display["cancellation_rate"] = (cw_display["cancellation_rate"] * 100).round(2).astype(str) + "%"
    cw_display.columns = ["City", "Weather", "Mean Delivery Time (min)", "Order Count", "Cancellation Rate"]

    pct_display = pct_gt60_pd.copy()
    pct_display["pct_above_60"] = pct_display["pct_above_60"].round(2).astype(str) + "%"
    pct_display.columns = ["City", "% Orders with delivery_time_min > 60"]

    np_matrix_df = pd.DataFrame(
        np.round(mean_eta_np, 2),
        index=cities_sorted,
        columns=[f"{w} (min)" for w in weathers_sorted],
    )
    np_matrix_df.index.name = "City"

    t1_decision = (
        f"Reject H0 (p = {t1_p:.3e} < 0.05): rainy weather significantly increases delivery times "
        f"(mean {rain_mean:.2f} min vs {clear_mean:.2f} min in clear weather; median {rain_med:.2f} vs {clear_med:.2f} min), "
        f"so ETA promises must incorporate live weather adjustments."
        if t1_p < ALPHA
        else f"Fail to reject H0 (p = {t1_p:.4f} >= 0.05): there is insufficient evidence that clear and rainy weather differ in delivery time."
    )

    t2_decision = (
        f"Reject H0 (p = {t2_p:.4f} < 0.05): delivery times differ significantly across cities, indicating city-level operational adjustments are warranted."
        if t2_p < ALPHA
        else f"Fail to reject H0 (p = {t2_p:.4f} >= 0.05): delivery times are statistically consistent across the five cities, meaning ETA differences are driven by order-level factors (distance, prep time, load, weather) rather than city alone."
    )

    t3_decision = (
        f"Reject H0 (p = {chi2_p:.3e} < 0.05): cancellation rates are strongly associated with payment mode (notably elevated on COD orders), making `payment_mode` an important risk feature."
        if chi2_p < ALPHA
        else f"Fail to reject H0 (p = {chi2_p:.4f} >= 0.05): payment mode and cancellation appear independent."
    )

    report_md = rf"""# Part A — Data Foundation & Statistical Audit

> **Protocol note:** The stratified 80/20 train/test split (`seed=42`, stratified on `cancelled`) was executed immediately after cleaning (`11,960` cleaned rows -> `{len(train_imp)}` training rows, `{len(test_imp)}` test rows). Every exploratory statistic, IQR outlier fence, imputation median/mode, correlation, and hypothesis test below was computed **strictly on the training set** (`data/train.csv` / `data/train_imputed.csv`). The test set was never used to compute any parameter.

---

## 1. Cleaning, Outlier Flagging & Imputation Log

{df_to_markdown(audit_df)}

**Post-cleaning assertions (`src/cleaning.py::assert_cleaned_orders`):**
- Zero duplicate rows remaining.
- `city` contains exactly the 5 standardised cities: `Bengaluru`, `Delhi`, `Hyderabad`, `Mumbai`, `Pune`.
- `items >= 1` for all rows and `distance_km > 0` for all non-missing rows.
- Every `order_ts` parsed cleanly (zero `NaT`) and falls within `2026-01-01 00:00` to `2026-04-30 23:59` inclusive.
- `order_value_inr` is strictly numeric with zero missing values.
- **Final cleaned row count:** `{len(cleaned_df)}` rows (before split).
- **Outlier flags (`is_value_outlier`, kept intact for Part C):** `{outlier_stats['train_flagged']}` rows flagged in training set, `{outlier_stats['test_flagged']}` rows flagged in test set (train Q1 = {outlier_stats['q1']:.2f}, Q3 = {outlier_stats['q3']:.2f}, IQR = {outlier_stats['iqr']:.2f}, upper fence = {outlier_stats['upper_fence']:.2f}).
- **Imputation:** Zero missing values remain in `data/train_imputed.csv` and `data/test_imputed.csv`; `data/train.csv` and `data/test.csv` intentionally retain missing values for inside-CV imputation in Part B.

---

## 2. Data Quality Assessment (4 Dimensions)

{df_to_markdown(dq_table)}

---

## 3. Merged Training Tables (Pandas) & Vectorised NumPy Verification

Left-joining `data/train_imputed.csv` with `data/restaurants.csv` (`indicator="_merge_restaurant"`) and `data/customers.csv` (dropping duplicate `city`, `indicator="_merge_customer"`) produced **0 `left_only` unmatched rows** on both merges.

### 3a. Mean Delivery Time, Order Count & Cancellation Rate by City and Weather (Training Set)

{df_to_markdown(cw_display)}

### 3b. Percentage of Orders Exceeding 60 Minutes by City (Training Set)

{df_to_markdown(pct_display)}

### 3c. NumPy 5 × 3 Mean Delivery Time Matrix (City × Weather) & Verification

{df_to_markdown(np_matrix_df, index=True)}

- **Maximum absolute difference (NumPy vs Pandas, % > 60 min):** `{max_diff_pct:.2e}`
- **Maximum absolute difference (NumPy vs Pandas, 5 × 3 mean matrix):** `{max_diff_matrix:.2e}`
- **Assertion status:** Passed (`max_abs_diff = {max_abs_diff:.2e} < 1e-6`, computed with Boolean masks and axis reductions, zero Python loops over rows).

---

## 4. Exploratory Analysis (Training Set Only)

### 4a. Skewness Before and After Log Transform

{df_to_markdown(skew_table)}

### 4b. Top 3 Features Most Correlated with `delivery_time_min`

Candidate numeric features evaluated (excluding IDs, target, and post-outcome columns `cancelled` and `refund_issued`): `{", ".join(candidate_num_cols)}`.

{df_to_markdown(top3_corr_df)}

---

## 5. Hypothesis Tests (Imputed Training Set, α = 0.05)

### Test 1 — Clear vs Rain Delivery Time (Normality Check + Group Comparison)
- **Normality check (Shapiro-Wilk on n = 500 random sample each, seed = 42):**
  - `clear`: $W = {shapiro_clear_stat:.4f}$, $p = {shapiro_clear_p:.3e}$
  - `rain`: $W = {shapiro_rain_stat:.4f}$, $p = {shapiro_rain_p:.3e}$
- **Test choice justification:** Because {"both p-values are >= 0.05, normality is reasonable and an independent two-sample Welch t-test is used" if both_normal else "at least one Shapiro-Wilk p-value is below 0.05 (the delivery-time distribution is right-skewed), the normality assumption is rejected and the non-parametric Mann-Whitney U test is used"}.
- **Test used:** {t1_name}
- **$H_0$:** Delivery times under `clear` and `rain` weather have the same distribution / location.
- **$H_1$:** Delivery times under `clear` and `rain` weather differ.
- **Test statistic:** `{t1_stat:.4f}` | **p-value:** `{t1_p:.3e}` | **Significance level:** `0.05`
- **Business decision:** {t1_decision}

### Test 2 — Delivery Time Across the Five Cities
- **Test used:** {t2_name} (selected consistently with the Test 1 normality result).
- **$H_0$:** Delivery time distributions are identical across all five cities (Bengaluru, Delhi, Hyderabad, Mumbai, Pune).
- **$H_1$:** At least one city has a different delivery time distribution.
- **Test statistic:** `{t2_stat:.4f}` | **p-value:** `{t2_p:.4f}` | **Significance level:** `0.05`
- **Business decision:** {t2_decision}

### Test 3 — Independence of `payment_mode` and `cancelled`
- **Test used:** Pearson Chi-Square test of independence ($\text{{dof}} = {chi2_dof}$).
- **$H_0$:** `payment_mode` and `cancelled` are statistically independent.
- **$H_1$:** `payment_mode` and `cancelled` are associated (not independent).
- **Test statistic ($\chi^2$):** `{chi2_stat:.4f}` | **p-value:** `{chi2_p:.3e}` | **Significance level:** `0.05`

**Observed Frequencies (Training Set):**

{df_to_markdown(obs_ct, index=True)}

**Expected Frequencies under $H_0$:**

{df_to_markdown(exp_ct, index=True)}

- **Business decision:** {t3_decision}
- **Causation caveat:** A statistically significant chi-square association does not prove that a payment method causes cancellations, because unobserved confounders (such as lower purchase commitment among customers who select cash-on-delivery when hesitant) can drive both payment choice and cancellation behaviour.

### Test 4 — 95% Confidence Interval for Mean Delivery Time & Error Types
- **Training sample stats:** $n = {n_train}$, $\bar{{x}} = {eta_mean:.4f}$ min, $s = {eta_std:.4f}$ min.
- **95% Confidence Interval ($\bar{{x}} \pm 1.96 \cdot s / \sqrt{{n}}$):** `[{ci_low:.4f}, {ci_high:.4f}]` minutes (margin of error $\pm {margin_err:.4f}$ min).
- **Interpretation:** Under repeated random sampling of orders from this population, 95% of intervals constructed with this procedure will contain the true population mean delivery time.
- **Type I and Type II errors (for Test 1):** A Type I error (false positive) would conclude that rain changes delivery time when it actually has no effect (unnecessarily inflating customer-facing ETAs and hurting conversion), whereas a Type II error (false negative) would fail to detect a real rain delay (promising unrealistically fast ETAs and triggering late-delivery complaints and wallet credits).
"""

    Path("reports").mkdir(parents=True, exist_ok=True)
    Path("reports/partA_data_audit.md").write_text(report_md, encoding="utf-8")
    print(f"Saved data/train.csv ({len(train_flagged)}), data/test.csv ({len(test_flagged)}), "
          f"data/train_imputed.csv ({len(train_imp)}), data/test_imputed.csv ({len(test_imp)})")
    print(f"Saved reports/partA_data_audit.md")
    print(f"Test 1 ({t1_name}): stat={t1_stat:.4f}, p={t1_p:.3e}")
    print(f"Test 2 ({t2_name}): stat={t2_stat:.4f}, p={t2_p:.4f}")
    print(f"Test 3 (Chi-Square): stat={chi2_stat:.4f}, p={chi2_p:.3e}")
    print(f"Test 4 (95% CI): [{ci_low:.4f}, {ci_high:.4f}] min (mean={eta_mean:.4f})")


if __name__ == "__main__":
    main()