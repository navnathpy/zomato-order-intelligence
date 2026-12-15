"""Release gates: Data-quality gate, Model gate, and Output gate.

Run from repository root:
  PowerShell: $env:PYTHONPATH="."; python mlops/pipeline_gates.py
  Deliberate failure demo:
    $env:PYTHONPATH="."; python mlops/pipeline_gates.py --fail-constant
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, mean_squared_error

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.features import FEATURE_COLS, build_features, compute_restaurant_freq_counts


def run_data_quality_gate(
    df: pd.DataFrame,
    freq_counts: dict[int, int],
    expected_feature_count: int = len(FEATURE_COLS),
    min_minority_share: float = 0.05,
) -> tuple[bool, list[str]]:
    """Gate 1: Verify post-imputation nulls, feature count, binary target, non-constant features, minority share."""
    reasons: list[str] = []

    # Check binary target
    if "cancelled" not in df.columns:
        reasons.append("Missing target column 'cancelled'.")
    else:
        unique_targets = set(df["cancelled"].dropna().unique().tolist())
        if not unique_targets.issubset({0, 1}) or len(unique_targets) < 2:
            reasons.append(f"Target 'cancelled' is not valid binary {{0, 1}}: found {sorted(unique_targets)}.")
        else:
            minority_share = float((df["cancelled"] == 1).mean())
            if minority_share < min_minority_share:
                reasons.append(
                    f"Minority-class share {minority_share:.4%} is below configured threshold {min_minority_share:.2%}."
                )

    # Check engineered feature count and post-imputation completeness
    feats = build_features(df, freq_counts).copy()
    if feats.shape[1] != expected_feature_count:
        reasons.append(f"Expected {expected_feature_count} features, got {feats.shape[1]}.")

    # Impute missing values using medians/modes just as the pipeline does, then assert 0 missing
    for col in feats.columns:
        if pd.api.types.is_numeric_dtype(feats[col]):
            med = feats[col].median()
            feats[col] = feats[col].fillna(0.0 if pd.isna(med) else med)
        else:
            modes = feats[col].dropna().mode()
            feats[col] = feats[col].fillna(modes.iloc[0] if len(modes) > 0 else "missing")

    remaining_nulls = int(feats.isna().sum().sum())
    if remaining_nulls > 0:
        reasons.append(f"Found {remaining_nulls} missing values after pipeline imputation.")

    # Check for constant features
    constant_cols = [c for c in feats.columns if feats[c].nunique(dropna=False) <= 1]
    if constant_cols:
        reasons.append(f"Constant feature(s) detected with zero variance: {constant_cols}.")

    if not reasons:
        reasons.append(
            f"All data checks passed (0 post-imputation nulls, {feats.shape[1]} features, "
            f"0 constant columns, minority share={(df['cancelled'] == 1).mean():.2%} >= {min_minority_share:.2%})."
        )
    return len(reasons) == 1 and reasons[0].startswith("All data checks"), reasons


def run_model_gate(
    eta_test_rmse: float,
    baseline_test_rmse: float,
    cancel_pr_auc: float,
    positive_rate: float,
    cancel_probs: np.ndarray,
) -> tuple[bool, list[str]]:
    """Gate 2: Verify ETA >=30% RMSE reduction, cancel PR-AUC >= 2x base rate, and no NaN probs."""
    reasons: list[str] = []

    max_allowed_rmse = 0.70 * baseline_test_rmse
    if eta_test_rmse > max_allowed_rmse:
        reasons.append(
            f"ETA test RMSE ({eta_test_rmse:.4f}) exceeds 30%-reduction ceiling ({max_allowed_rmse:.4f})."
        )

    min_allowed_pr_auc = 2.0 * positive_rate
    if cancel_pr_auc < min_allowed_pr_auc:
        reasons.append(
            f"Cancel-risk PR-AUC ({cancel_pr_auc:.4f}) is below 2x positive rate ({min_allowed_pr_auc:.4f})."
        )

    nan_count = int(np.isnan(cancel_probs).sum())
    if nan_count > 0:
        reasons.append(f"Cancel-risk predicted probabilities contain {nan_count} NaN value(s).")

    if not reasons:
        reasons.append(
            f"All model checks passed (ETA RMSE={eta_test_rmse:.4f} <= {max_allowed_rmse:.4f}; "
            f"Cancel PR-AUC={cancel_pr_auc:.4f} >= {min_allowed_pr_auc:.4f}; 0 NaNs)."
        )
    return len(reasons) == 1 and reasons[0].startswith("All model checks"), reasons


def run_output_gate(
    eta_preds: np.ndarray,
    cancel_labels: np.ndarray,
) -> tuple[bool, list[str]]:
    """Gate 3: Verify cancel-risk labels are strictly in {0, 1} and ETA predictions are strictly positive."""
    reasons: list[str] = []

    unique_labels = set(np.asarray(cancel_labels).tolist())
    if not unique_labels.issubset({0, 1}):
        reasons.append(f"Cancel-risk output labels contain invalid values outside {{0, 1}}: {sorted(unique_labels)}.")

    eta_arr = np.asarray(eta_preds, dtype=float)
    if np.isnan(eta_arr).any() or (eta_arr <= 0.0).any():
        reasons.append(f"ETA predictions contain non-positive or NaN values (min={np.nanmin(eta_arr):.4f}).")

    if not reasons:
        reasons.append(
            f"All output checks passed (cancel labels in {{0, 1}}; min ETA={eta_arr.min():.2f} min > 0)."
        )
    return len(reasons) == 1 and reasons[0].startswith("All output checks"), reasons


def evaluate_all_gates(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    min_minority_share: float = 0.05,
) -> dict[str, Any]:
    """Run all three release gates and return structured pass/fail results."""
    freq_counts = compute_restaurant_freq_counts(train_df)

    eta_pipe = joblib.load(ROOT_DIR / "models" / "eta_pipeline.joblib")
    cancel_pipe = joblib.load(ROOT_DIR / "models" / "cancel_pipeline.joblib")
    thresh_meta = json.loads((ROOT_DIR / "models" / "cancel_threshold.json").read_text(encoding="utf-8"))
    threshold = float(thresh_meta["threshold"])

    y_eta_train_mean = float(train_df["delivery_time_min"].mean())
    y_eta_test = test_df["delivery_time_min"].to_numpy(dtype=float)
    baseline_rmse = float(np.sqrt(mean_squared_error(y_eta_test, np.full(len(y_eta_test), y_eta_train_mean))))

    eta_preds = eta_pipe.predict(test_df)
    eta_test_rmse = float(np.sqrt(mean_squared_error(y_eta_test, eta_preds)))

    y_cancel_test = test_df["cancelled"].to_numpy(dtype=int)
    pos_rate = float(y_cancel_test.mean())
    cancel_probs = cancel_pipe.predict_proba(test_df)[:, 1]
    cancel_labels = (cancel_probs >= threshold).astype(int)
    cancel_pr_auc = float(average_precision_score(y_cancel_test, cancel_probs))

    dq_pass, dq_reasons = run_data_quality_gate(
        train_df, freq_counts=freq_counts, min_minority_share=min_minority_share
    )
    mdl_pass, mdl_reasons = run_model_gate(
        eta_test_rmse=eta_test_rmse,
        baseline_test_rmse=baseline_rmse,
        cancel_pr_auc=cancel_pr_auc,
        positive_rate=pos_rate,
        cancel_probs=cancel_probs,
    )
    out_pass, out_reasons = run_output_gate(eta_preds=eta_preds, cancel_labels=cancel_labels)

    overall_pass = bool(dq_pass and mdl_pass and out_pass)
    return {
        "overall_pass": overall_pass,
        "data_quality_gate": {"passed": dq_pass, "reasons": dq_reasons},
        "model_gate": {"passed": mdl_pass, "reasons": mdl_reasons},
        "output_gate": {"passed": out_pass, "reasons": out_reasons},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Zomato Order Intelligence release gates.")
    parser.add_argument(
        "--fail-constant",
        action="store_true",
        help="Inject a constant feature column into a copy of train.csv to verify gate failure.",
    )
    args = parser.parse_args()

    train_df = pd.read_csv(ROOT_DIR / "data" / "train.csv")
    test_df = pd.read_csv(ROOT_DIR / "data" / "test.csv")

    if args.fail_constant:
        train_df = train_df.copy()
        train_df["items"] = 1  # Deliberate constant feature column

    results = evaluate_all_gates(train_df, test_df)
    for gate_name in ["data_quality_gate", "model_gate", "output_gate"]:
        g = results[gate_name]
        status = "PASS" if g["passed"] else "FAIL"
        print(f"[{status}] {gate_name}: {'; '.join(g['reasons'])}")

    if not results["overall_pass"]:
        print("OVERALL RELEASE GATE RESULT: FAIL (exiting with status 1)")
        sys.exit(1)

    print("OVERALL RELEASE GATE RESULT: PASS (exit status 0)")


if __name__ == "__main__":
    main()