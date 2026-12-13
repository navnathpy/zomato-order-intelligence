"""Shared feature engineering and preprocessing utilities for Parts B and E."""

from __future__ import annotations

from pathlib import Path
from typing import Any
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

SEED = 42
ROOT_DIR = Path(__file__).resolve().parent.parent
RESTAURANTS_PATH = ROOT_DIR / "data" / "restaurants.csv"

NUMERIC_FEATURES = [
    "items",
    "order_value_inr",
    "distance_km",
    "prep_time_min",
    "rider_load",
    "promo_used",
    "rating",
    "avg_prep_min",
    "price_tier",
    "hour",
    "is_peak_hour",
    "hour_sin",
    "hour_cos",
    "restaurant_freq",
    "dist_x_rain",
]

CATEGORICAL_FEATURES = [
    "city",
    "weather",
    "payment_mode",
    "cuisine",
    "distance_band",
]

FEATURE_COLS = NUMERIC_FEATURES + CATEGORICAL_FEATURES

_RESTAURANTS_CACHE: pd.DataFrame | None = None


def _load_restaurants() -> pd.DataFrame:
    """Load restaurants.csv once relative to the repository root."""
    global _RESTAURANTS_CACHE
    if _RESTAURANTS_CACHE is None:
        _RESTAURANTS_CACHE = pd.read_csv(RESTAURANTS_PATH)
    return _RESTAURANTS_CACHE


def compute_restaurant_freq_counts(train_df: pd.DataFrame) -> dict[int, int]:
    """Compute training-only restaurant order frequency lookup dictionary."""
    counts = train_df["restaurant_id"].value_counts()
    return {int(k): int(v) for k, v in counts.items()}


def get_eta_validation_split(
    train_df: pd.DataFrame,
    test_size: float = 0.20,
    random_state: int = SEED,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Single canonical 80/20 ETA validation split reused across all Stage 1 runs."""
    tr_sub, val_sub = train_test_split(
        train_df,
        test_size=test_size,
        random_state=random_state,
    )
    return tr_sub.reset_index(drop=True), val_sub.reset_index(drop=True)


def build_features(df: pd.DataFrame, freq_counts: dict[int, int]) -> pd.DataFrame:
    """Build leak-free features for ETA, cancellation-risk, and API serving.

    Steps:
      (a) Join restaurants.csv on restaurant_id.
      (b) Extract hour and peak-hour indicator (19-21 inclusive) from order_ts.
      (c) Cyclically encode hour with sine and cosine.
      (d) Frequency-encode restaurant_id from training-only freq_counts (unseen -> 0).
      (e) Add interaction feature (dist_x_rain) and binned distance_band.
    """
    out = df.copy()

    # (a) Join restaurant attributes cleanly (avoiding duplicate columns if re-called)
    rest = _load_restaurants()
    rest_cols = [c for c in rest.columns if c != "restaurant_id"]
    overlap = [c for c in rest_cols if c in out.columns]
    if overlap:
        out = out.drop(columns=overlap)
    out = out.merge(rest, on="restaurant_id", how="left")

    # (b) & (c) Timestamp extraction and cyclical encoding
    ts = pd.to_datetime(out["order_ts"])
    hour = ts.dt.hour.astype(float)
    out["hour"] = hour
    out["is_peak_hour"] = ((hour >= 19) & (hour <= 21)).astype(float)
    out["hour_sin"] = np.sin(2.0 * np.pi * hour / 24.0)
    out["hour_cos"] = np.cos(2.0 * np.pi * hour / 24.0)

    # (d) Training-set frequency encoding for restaurant_id
    out["restaurant_freq"] = (
        pd.to_numeric(out["restaurant_id"], errors="coerce")
        .map(freq_counts)
        .fillna(0.0)
        .astype(float)
    )

    # (e) Interaction feature (distance_km * rain/heavy_rain indicator)
    dist = pd.to_numeric(out["distance_km"], errors="coerce")
    out["distance_km"] = dist
    is_rain = out["weather"].isin(["rain", "heavy_rain"]).astype(float)
    out["dist_x_rain"] = dist * is_rain

    # (e) Binned distance feature (NaN preserved for pipeline imputation)
    band = np.full(len(out), np.nan, dtype=object)
    band[(dist.notna() & (dist <= 3.0)).to_numpy()] = "short"
    band[(dist.notna() & (dist > 3.0) & (dist <= 6.0)).to_numpy()] = "medium"
    band[(dist.notna() & (dist > 6.0)).to_numpy()] = "long"
    out["distance_band"] = band

    # Ensure clean dtypes for scikit-learn imputers/encoders
    for col in NUMERIC_FEATURES:
        out[col] = pd.to_numeric(out[col], errors="coerce").astype(float)
    for col in CATEGORICAL_FEATURES:
        out[col] = out[col].astype(object).where(out[col].notna(), np.nan)

    return out[FEATURE_COLS]


def build_preprocessor(linear_family: bool = True) -> ColumnTransformer:
    """Create ColumnTransformer with train-only imputation, scaling, and encoding."""
    num_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])

    ohe = (
        OneHotEncoder(drop="first", handle_unknown="ignore", sparse_output=False)
        if linear_family
        else OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    )
    cat_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", ohe),
    ])

    return ColumnTransformer(
        transformers=[
            ("num", num_pipe, NUMERIC_FEATURES),
            ("cat", cat_pipe, CATEGORICAL_FEATURES),
        ],
        remainder="drop",
    )


def make_model_pipeline(
    estimator: Any,
    freq_counts: dict[int, int],
    linear_family: bool = True,
) -> Pipeline:
    """Wrap build_features + preprocessor + estimator in one deployable Pipeline."""
    return Pipeline([
        ("features", FunctionTransformer(build_features, kw_args={"freq_counts": freq_counts})),
        ("preprocessor", build_preprocessor(linear_family=linear_family)),
        ("model", estimator),
    ])