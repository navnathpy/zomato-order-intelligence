"""Data drift detection using two-sample KS test and Population Stability Index (PSI)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

NUMERIC_DRIFT_COLS = [
    "items",
    "order_value_inr",
    "distance_km",
    "prep_time_min",
    "rider_load",
    "promo_used",
]

WEATHER_CATEGORIES = ["clear", "rain", "heavy_rain", "missing"]


def classify_psi(psi: float) -> str:
    if psi < 0.1:
        return "no drift"
    if psi <= 0.2:
        return "monitor"
    return "significant drift"


def compute_numeric_psi_and_ks(
    ref_series: pd.Series,
    cur_series: pd.Series,
    n_quantiles: int = 10,
    eps: float = 1e-4,
) -> dict[str, Any]:
    """Compute 2-sample KS test and quantile-binned PSI (dropping duplicate edges)."""
    ref = pd.to_numeric(ref_series, errors="coerce").dropna().to_numpy(dtype=float)
    cur = pd.to_numeric(cur_series, errors="coerce").dropna().to_numpy(dtype=float)

    ks_res = ks_2samp(ref, cur)
    ks_stat = float(ks_res.statistic)
    ks_pval = float(ks_res.pvalue)

    raw_edges = np.quantile(ref, np.linspace(0.0, 1.0, n_quantiles + 1))
    unique_edges = np.unique(raw_edges)

    if len(unique_edges) <= 2:
        # Single distinct value (e.g., binary feature where quantile edges collapse) -> 1 bin, PSI = 0
        n_bins = 1
        psi = 0.0
    else:
        # Use interior cut points with -inf / +inf outer bounds so all target samples are binned
        interior = unique_edges[1:-1]
        edges = np.concatenate(([-np.inf], interior, [np.inf]))
        n_bins = len(edges) - 1

        ref_counts, _ = np.histogram(ref, bins=edges)
        cur_counts, _ = np.histogram(cur, bins=edges)

        ref_shares = ref_counts / max(1, len(ref))
        cur_shares = cur_counts / max(1, len(cur))

        # Add eps to empty bins as specified
        ref_shares = np.where(ref_shares == 0, eps, ref_shares)
        cur_shares = np.where(cur_shares == 0, eps, cur_shares)

        psi = float(np.sum((cur_shares - ref_shares) * np.log(cur_shares / ref_shares)))

    return {
        "bins_used": int(n_bins),
        "ks_stat": round(ks_stat, 4),
        "ks_pvalue": round(ks_pval, 4),
        "psi": round(psi, 4),
        "status": classify_psi(psi),
    }


def compute_weather_psi(
    ref_weather: pd.Series,
    cur_weather: pd.Series,
    eps: float = 1e-4,
) -> dict[str, Any]:
    """Compute categorical PSI over ['clear', 'rain', 'heavy_rain', 'missing']."""
    ref_clean = ref_weather.fillna("missing").astype(str).str.strip()
    cur_clean = cur_weather.fillna("missing").astype(str).str.strip()

    n_ref = max(1, len(ref_clean))
    n_cur = max(1, len(cur_clean))

    psi = 0.0
    for cat in WEATHER_CATEGORIES:
        exp_share = float((ref_clean == cat).sum()) / n_ref
        act_share = float((cur_clean == cat).sum()) / n_cur
        if exp_share == 0.0:
            exp_share = eps
        if act_share == 0.0:
            act_share = eps
        psi += (act_share - exp_share) * np.log(act_share / exp_share)

    return {
        "bins_used": len(WEATHER_CATEGORIES),
        "ks_stat": "N/A (categorical)",
        "ks_pvalue": "N/A",
        "psi": round(float(psi), 4),
        "status": classify_psi(float(psi)),
    }


def make_shifted_test_copy(test_df: pd.DataFrame, seed: int = 42) -> pd.DataFrame:
    """Create the specified shifted test set:
      - distance_km += 4.0
      - relabel non-heavy_rain rows (including missing weather) to 'heavy_rain' (seed 42)
        until heavy_rain equals round(0.25 * len(test_df)) rows.
    """
    shifted = test_df.copy()
    shifted["distance_km"] = shifted["distance_km"] + 4.0

    target_heavy = int(round(0.25 * len(shifted)))
    is_heavy = shifted["weather"].fillna("missing").astype(str).str.strip() == "heavy_rain"
    current_heavy = int(is_heavy.sum())
    n_to_flip = max(0, target_heavy - current_heavy)

    rng = np.random.default_rng(seed)
    non_heavy_idx = shifted.index[~is_heavy].to_numpy()
    flip_idx = rng.choice(non_heavy_idx, size=n_to_flip, replace=False)
    shifted.loc[flip_idx, "weather"] = "heavy_rain"
    return shifted


def run_drift_report(
    ref_df: pd.DataFrame,
    cur_df: pd.DataFrame,
    model_features: set[str] | None = None,
) -> pd.DataFrame:
    """Compute drift summary table across all 6 numeric inputs + categorical weather."""
    if model_features is None:
        model_features = {"items", "order_value_inr", "distance_km", "prep_time_min", "rider_load", "promo_used", "weather"}

    rows = []
    for col in NUMERIC_DRIFT_COLS:
        stats_res = compute_numeric_psi_and_ks(ref_df[col], cur_df[col])
        role = "Model feature" if col in model_features else "Not a model feature (input telemetry)"
        rows.append({
            "Feature": f"`{col}`",
            "Feature Role": role,
            "Bins Used": stats_res["bins_used"],
            "KS Statistic": stats_res["ks_stat"],
            "KS p-value": stats_res["ks_pvalue"],
            "PSI": stats_res["psi"],
            "Drift Flag": stats_res["status"],
        })

    w_res = compute_weather_psi(ref_df["weather"], cur_df["weather"])
    rows.append({
        "Feature": "`weather` (4-category)",
        "Feature Role": "Model feature" if "weather" in model_features else "Not a model feature",
        "Bins Used": w_res["bins_used"],
        "KS Statistic": w_res["ks_stat"],
        "KS p-value": w_res["ks_pvalue"],
        "PSI": w_res["psi"],
        "Drift Flag": w_res["status"],
    })
    return pd.DataFrame(rows)