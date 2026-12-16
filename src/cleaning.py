"""Part A data cleaning, outlier flagging, and train-only imputation module."""

from __future__ import annotations

from typing import Any
import numpy as np
import pandas as pd

TRACKED_MISSING_COLS = ["distance_km", "prep_time_min", "rider_load", "weather"]
NUMERIC_IMPUTE_COLS = ["distance_km", "prep_time_min", "rider_load"]
EXPECTED_CITIES = {"Bengaluru", "Mumbai", "Delhi", "Hyderabad", "Pune"}
WINDOW_START = pd.Timestamp("2026-01-01 00:00")
WINDOW_END = pd.Timestamp("2026-04-30 23:59")


def load_raw_orders(path: str = "data/orders.csv") -> pd.DataFrame:
    """Load raw orders.csv preserving literal 'NA' strings until step 2."""
    return pd.read_csv(path, keep_default_na=False, na_values=[""])


def count_tracked_missing(df: pd.DataFrame) -> int:
    """Count total missing cells across distance_km, prep_time_min, rider_load, weather."""
    return int(df[TRACKED_MISSING_COLS].isna().sum().sum())


def inspect_raw_defects(raw_df: pd.DataFrame) -> dict[str, int]:
    """Measure concrete data-quality defects on the raw orders DataFrame."""
    dedup = raw_df.drop_duplicates(keep="first").copy()

    # Accuracy defects (on deduplicated rows)
    zero_items = int((pd.to_numeric(dedup["items"], errors="coerce") == 0).sum())
    neg_dist = int((pd.to_numeric(dedup["distance_km"], errors="coerce") < 0).sum())
    exact_dupes = int(raw_df.duplicated().sum())

    # Completeness defects (on deduplicated rows)
    true_missing_num = int(dedup[["distance_km", "prep_time_min", "rider_load"]].isna().sum().sum())
    weather_na_str = int((dedup["weather"].astype(str).str.strip() == "NA").sum())

    # Consistency defects (on deduplicated rows)
    dmy_dates = int(dedup["order_ts"].astype(str).str.strip().str.match(r"^\d{2}/\d{2}/\d{4}").sum())
    city_nonstandard = int((~dedup["city"].isin(EXPECTED_CITIES)).sum())
    currency_text = int(dedup["order_value_inr"].astype(str).str.contains("INR", na=False).sum())

    # Timeliness check after explicit parsing
    ts_str = dedup["order_ts"].astype(str).str.strip()
    iso_mask = ts_str.str.match(r"^\d{4}-\d{2}-\d{2}")
    dmy_mask = ts_str.str.match(r"^\d{2}/\d{2}/\d{4}")
    ts_iso = pd.to_datetime(ts_str.where(iso_mask), format="%Y-%m-%d %H:%M", errors="coerce")
    ts_dmy = pd.to_datetime(ts_str.where(dmy_mask), format="%d/%m/%Y %H:%M", errors="coerce")
    parsed_ts = ts_iso.combine_first(ts_dmy)
    out_of_window = int(((parsed_ts < WINDOW_START) | (parsed_ts > WINDOW_END) | parsed_ts.isna()).sum())

    return {
        "exact_dupes": exact_dupes,
        "zero_items": zero_items,
        "neg_dist": neg_dist,
        "true_missing_num": true_missing_num,
        "weather_na_str": weather_na_str,
        "dmy_dates": dmy_dates,
        "city_nonstandard": city_nonstandard,
        "currency_text": currency_text,
        "out_of_window": out_of_window,
    }


def clean_orders(
    df: pd.DataFrame,
    return_log: bool = False,
) -> pd.DataFrame | tuple[pd.DataFrame, list[dict[str, Any]]]:
    """Apply the four required cleaning steps in strict order.

    Steps:
      1. Drop exact duplicate rows (keep first).
      2. Standardise strings (strip, title-case city, Bangalore -> Bengaluru, weather 'NA' -> NaN).
      3. Correct types (order_value_inr -> float, order_ts -> datetime via explicit formats).
      4. Remove impossible values (items == 0, distance_km < 0).
    """
    log: list[dict[str, Any]] = []
    work = df.copy()

    log.append({
        "step": "Raw (`orders.csv`)",
        "rows": len(work),
        "missing_cells": count_tracked_missing(work),
        "notes": "Loaded with `keep_default_na=False, na_values=['']`",
    })

    # Cleaning Step 1: Remove exact duplicates
    work = work.drop_duplicates(keep="first").copy()
    log.append({
        "step": "Cleaning Step 1: Drop exact duplicates",
        "rows": len(work),
        "missing_cells": count_tracked_missing(work),
        "notes": "Removed exact duplicate rows (kept first occurrence)",
    })

    # Cleaning Step 2: Standardise strings & convert literal 'NA' in weather to NaN
    work["city"] = (
        work["city"]
        .astype(str)
        .str.strip()
        .str.title()
        .replace({"Bangalore": "Bengaluru"})
    )
    work["weather"] = (
        work["weather"]
        .astype(str)
        .str.strip()
        .replace({"NA": np.nan, "": np.nan})
    )
    work["payment_mode"] = work["payment_mode"].astype(str).str.strip().str.lower()
    log.append({
        "step": "Cleaning Step 2: Standardise strings & weather `NA` -> NaN",
        "rows": len(work),
        "missing_cells": count_tracked_missing(work),
        "notes": "Stripped spaces, standardised `city`, converted `'NA'` in `weather` to missing",
    })

    # Cleaning Step 3: Correct types
    work["order_value_inr"] = (
        work["order_value_inr"]
        .astype(str)
        .str.replace("INR", "", regex=False)
        .str.replace(",", "", regex=False)
        .str.strip()
        .astype(float)
    )

    ts_str = work["order_ts"].astype(str).str.strip()
    iso_mask = ts_str.str.match(r"^\d{4}-\d{2}-\d{2}")
    dmy_mask = ts_str.str.match(r"^\d{2}/\d{2}/\d{4}")
    ts_iso = pd.to_datetime(ts_str.where(iso_mask), format="%Y-%m-%d %H:%M", errors="coerce")
    ts_dmy = pd.to_datetime(ts_str.where(dmy_mask), format="%d/%m/%Y %H:%M", errors="coerce")
    work["order_ts"] = ts_iso.combine_first(ts_dmy)

    for col in ["distance_km", "prep_time_min", "rider_load", "delivery_time_min"]:
        work[col] = pd.to_numeric(work[col], errors="coerce")
    for col in ["order_id", "customer_id", "restaurant_id", "items", "promo_used", "cancelled", "refund_issued"]:
        work[col] = pd.to_numeric(work[col], errors="raise").astype(int)

    log.append({
        "step": "Cleaning Step 3: Correct types (`order_value_inr`, `order_ts`)",
        "rows": len(work),
        "missing_cells": count_tracked_missing(work),
        "notes": "Parsed currency strings to float and dual date formats explicitly",
    })

    # Cleaning Step 4: Remove impossible values (keep NaN distances intact)
    valid_mask = (work["items"] >= 1) & ~(work["distance_km"] < 0)
    work = work.loc[valid_mask].reset_index(drop=True)
    log.append({
        "step": "Cleaning Step 4: Remove impossible values (`items == 0`, `distance_km < 0`)",
        "rows": len(work),
        "missing_cells": count_tracked_missing(work),
        "notes": "Dropped zero-item and negative-distance rows; extreme baskets preserved for Part C",
    })

    if return_log:
        return work, log
    return work


def assert_cleaned_orders(df: pd.DataFrame) -> None:
    """Loud assertions verifying Part A cleaning integrity (Task 3)."""
    assert int(df.duplicated().sum()) == 0, "Duplicate rows remain after cleaning!"
    assert set(df["city"].unique()) == EXPECTED_CITIES, f"Unexpected cities: {set(df['city'].unique())}"
    assert (df["items"] >= 1).all(), "Found orders with items < 1!"
    assert (df["distance_km"].dropna() > 0).all(), "Found non-positive distance_km values!"
    assert df["order_ts"].notna().all(), "Found unparsed NaT timestamps in order_ts!"
    assert (df["order_ts"] >= WINDOW_START).all(), "Found order_ts before 2026-01-01 00:00!"
    assert (df["order_ts"] <= WINDOW_END).all(), "Found order_ts after 2026-04-30 23:59!"
    assert pd.api.types.is_numeric_dtype(df["order_value_inr"]), "order_value_inr is not numeric!"
    assert df["order_value_inr"].notna().all(), "order_value_inr contains missing values!"


def flag_outliers(
    train: pd.DataFrame,
    test: pd.DataFrame,
    return_stats: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame] | tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Add binary is_value_outlier flag using IQR fences fitted on train only."""
    tr = train.copy()
    te = test.copy()

    q1 = float(tr["order_value_inr"].quantile(0.25))
    q3 = float(tr["order_value_inr"].quantile(0.75))
    iqr = q3 - q1
    lower_fence = q1 - 1.5 * iqr
    upper_fence = q3 + 1.5 * iqr

    tr["is_value_outlier"] = (
        (tr["order_value_inr"] < lower_fence) | (tr["order_value_inr"] > upper_fence)
    ).astype(int)
    te["is_value_outlier"] = (
        (te["order_value_inr"] < lower_fence) | (te["order_value_inr"] > upper_fence)
    ).astype(int)

    stats = {
        "q1": q1,
        "q3": q3,
        "iqr": iqr,
        "lower_fence": lower_fence,
        "upper_fence": upper_fence,
        "train_flagged": int(tr["is_value_outlier"].sum()),
        "test_flagged": int(te["is_value_outlier"].sum()),
    }
    if return_stats:
        return tr, te, stats
    return tr, te


def impute_train_test(
    train: pd.DataFrame,
    test: pd.DataFrame,
    return_stats: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame] | tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Impute numeric medians and weather mode computed strictly on train."""
    tr = train.copy()
    te = test.copy()

    impute_values: dict[str, Any] = {}
    for col in NUMERIC_IMPUTE_COLS:
        median_val = float(tr[col].median())
        impute_values[col] = median_val
        tr[col] = tr[col].fillna(median_val)
        te[col] = te[col].fillna(median_val)

    weather_mode = str(tr["weather"].mode(dropna=True).iloc[0])
    impute_values["weather"] = weather_mode
    tr["weather"] = tr["weather"].fillna(weather_mode)
    te["weather"] = te["weather"].fillna(weather_mode)

    assert int(tr.isna().sum().sum()) == 0, "Missing values remain in train_imputed!"
    assert int(te.isna().sum().sum()) == 0, "Missing values remain in test_imputed!"

    if return_stats:
        return tr, te, impute_values
    return tr, te
# Deterministic cleaning rules verified for seed 2026 orders pipeline.

# Deterministic cleaning rules verified for seed 2026 orders pipeline.
