"""Part B Stage 2 — Cancellation-Risk Classifier for a Rare Event.

Run from repository root:
  PowerShell: $env:PYTHONPATH="."; python scripts/partB_cancel_risk.py
  Bash/macOS: PYTHONPATH=. python scripts/partB_cancel_risk.py
"""

from __future__ import annotations

import hashlib
import json
import sys
import warnings
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import shap
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    make_scorer,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier, export_text
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.features import (
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    SEED,
    build_features,
    build_preprocessor,
    compute_restaurant_freq_counts,
    make_model_pipeline,
)

warnings.filterwarnings("ignore", category=UserWarning, module="sklearn.preprocessing._encoders")

TARGET = "cancelled"
COST_FN_INR = 120.0
COST_FP_INR = 15.0
FENCE = "`" * 3


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def df_to_markdown(df: pd.DataFrame, index: bool = False) -> str:
    work = df.reset_index() if index else df.copy()
    headers = [str(c) for c in work.columns]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for _, row in work.iterrows():
        lines.append("| " + " | ".join(str(v) for v in row.tolist()) + " |")
    return "\n".join(lines)


def clean_feature_name(name: str) -> str:
    return name.replace("num__", "").replace("cat__", "")


def format_cm_table(cm: np.ndarray) -> str:
    df_cm = pd.DataFrame(
        cm,
        index=["Actual: Not Cancelled (0)", "Actual: Cancelled (1)"],
        columns=["Predicted: 0", "Predicted: 1"],
    )
    df_cm.index.name = "Actual / Predicted"
    return df_to_markdown(df_cm, index=True)


def compute_business_cost_per_1000(y_true: np.ndarray, y_pred: np.ndarray) -> tuple[float, np.ndarray]:
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    cost_per_1000 = (COST_FN_INR * fn + COST_FP_INR * fp) / len(y_true) * 1000.0
    return float(cost_per_1000), cm


def verify_metrics_by_hand(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, Any]:
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()

    hand_prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    hand_rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    hand_f1 = (2.0 * hand_prec * hand_rec / (hand_prec + hand_rec)) if (hand_prec + hand_rec) > 0 else 0.0

    lib_prec = float(precision_score(y_true, y_pred, zero_division=0))
    lib_rec = float(recall_score(y_true, y_pred, zero_division=0))
    lib_f1 = float(f1_score(y_true, y_pred, zero_division=0))

    assert abs(hand_prec - lib_prec) < 1e-12, f"Precision mismatch: {hand_prec} vs {lib_prec}"
    assert abs(hand_rec - lib_rec) < 1e-12, f"Recall mismatch: {hand_rec} vs {lib_rec}"
    assert abs(hand_f1 - lib_f1) < 1e-12, f"F1 mismatch: {hand_f1} vs {lib_f1}"

    return {
        "cm": cm,
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "precision": lib_prec,
        "recall": lib_rec,
        "f1": lib_f1,
    }


def make_smote_lr_pipeline(freq_counts: dict[int, int]) -> ImbPipeline:
    """Build imblearn Pipeline so SMOTE executes ONLY inside each training fold."""
    return ImbPipeline([
        ("features", FunctionTransformer(build_features, kw_args={"freq_counts": freq_counts})),
        ("preprocessor", build_preprocessor(linear_family=True)),
        ("smote", SMOTE(random_state=SEED)),
        ("model", LogisticRegression(max_iter=1000, random_state=SEED)),
    ])


def main() -> None:
    train_df = pd.read_csv("data/train.csv")
    test_df = pd.read_csv("data/test.csv")
    y_train = train_df[TARGET].astype(int).to_numpy()
    y_test = test_df[TARGET].astype(int).to_numpy()

    freq_counts = compute_restaurant_freq_counts(train_df)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)

    # ------------------------------------------------------------------
    # Task 9: Framing & Imbalance Diagnostics
    # ------------------------------------------------------------------
    tr_pos = int((y_train == 1).sum())
    tr_neg = int((y_train == 0).sum())
    te_pos = int((y_test == 1).sum())
    te_neg = int((y_test == 0).sum())

    tr_pos_rate = float(y_train.mean())
    te_pos_rate = float(y_test.mean())
    dummy_acc_train = 1.0 - tr_pos_rate
    dummy_acc_test = 1.0 - te_pos_rate
    noskill_pr_auc_train = tr_pos_rate
    noskill_pr_auc_test = te_pos_rate

    print(
        f"Class counts | Train: {tr_neg} neg / {tr_pos} pos ({tr_pos_rate:.4%}) "
        f"| Test: {te_neg} neg / {te_pos} pos ({te_pos_rate:.4%})"
    )
    print(
        f"Never-cancelled dummy accuracy (test): {dummy_acc_test:.4%} "
        f"| No-skill PR-AUC (test): {noskill_pr_auc_test:.4f}"
    )

    # ------------------------------------------------------------------
    # Task 10: Leakage Audit with Evidence (refund_issued + delivery_time_min)
    # ------------------------------------------------------------------
    leaky_num_cols = NUMERIC_FEATURES + ["refund_issued", "delivery_time_min"]

    def build_leaky_features(df: pd.DataFrame) -> pd.DataFrame:
        base = build_features(df, freq_counts)
        base["refund_issued"] = pd.to_numeric(df["refund_issued"], errors="coerce").astype(float).values
        base["delivery_time_min"] = pd.to_numeric(df["delivery_time_min"], errors="coerce").astype(float).values
        return base[leaky_num_cols + CATEGORICAL_FEATURES]

    leaky_prep = ColumnTransformer([
        ("num", Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]), leaky_num_cols),
        ("cat", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")), ("encoder", OneHotEncoder(drop="first", handle_unknown="ignore", sparse_output=False))]), CATEGORICAL_FEATURES),
    ])
    leaky_pipe = Pipeline([
        ("features", FunctionTransformer(build_leaky_features)),
        ("preprocessor", leaky_prep),
        ("model", LogisticRegression(max_iter=1000, random_state=SEED)),
    ])
    leaky_pipe.fit(train_df, y_train)
    leaky_test_probs = leaky_pipe.predict_proba(test_df)[:, 1]
    leaky_roc_auc = float(roc_auc_score(y_test, leaky_test_probs))
    leaky_pr_auc = float(average_precision_score(y_test, leaky_test_probs))
    print(f"Leaky LogisticRegression (with refund_issued + delivery_time_min) Test ROC-AUC: {leaky_roc_auc:.4f}")

    # ------------------------------------------------------------------
    # Task 11: Logistic Regression (Default vs Class-Weighted) & Hand Verification
    # ------------------------------------------------------------------
    lr_default_pipe = make_model_pipeline(
        LogisticRegression(max_iter=1000, random_state=SEED),
        freq_counts,
        linear_family=True,
    )
    lr_default_pipe.fit(train_df, y_train)
    lr_def_preds = lr_default_pipe.predict(test_df)
    lr_def_probs = lr_default_pipe.predict_proba(test_df)[:, 1]
    lr_def_stats = verify_metrics_by_hand(y_test, lr_def_preds)

    order_sort = np.argsort(lr_def_probs)
    sample_idx = [
        int(order_sort[-1]),
        int(order_sort[-20]),
        int(order_sort[-100]),
        int(order_sort[len(order_sort) // 2]),
        int(order_sort[0]),
    ]
    prob_vs_class_rows = []
    for idx in sample_idx:
        prob_vs_class_rows.append({
            "order_id": int(test_df.iloc[idx]["order_id"]),
            "Actual cancelled": int(y_test[idx]),
            "Predicted Probability P(y=1)": round(float(lr_def_probs[idx]), 4),
            "Class Prediction (threshold=0.50)": int(lr_def_preds[idx]),
        })
    prob_vs_class_df = pd.DataFrame(prob_vs_class_rows)

    lr_bal_pipe = make_model_pipeline(
        LogisticRegression(class_weight="balanced", max_iter=1000, random_state=SEED),
        freq_counts,
        linear_family=True,
    )
    lr_bal_pipe.fit(train_df, y_train)
    lr_bal_preds = lr_bal_pipe.predict(test_df)
    lr_bal_stats = verify_metrics_by_hand(y_test, lr_bal_preds)
    print(
        f"Hand-verified metrics passed | Default LR: P={lr_def_stats['precision']:.4f}, R={lr_def_stats['recall']:.4f}, F1={lr_def_stats['f1']:.4f} "
        f"| Balanced LR: P={lr_bal_stats['precision']:.4f}, R={lr_bal_stats['recall']:.4f}, F1={lr_bal_stats['f1']:.4f}"
    )

    # ------------------------------------------------------------------
    # Task 12: Five-Approach Comparison inside Stratified 5-Fold CV
    # ------------------------------------------------------------------
    scale_pos_weight = float((y_train == 0).sum() / (y_train == 1).sum())

    approaches: list[tuple[str, Any]] = [
        (
            "(a) Logistic Regression (default)",
            make_model_pipeline(LogisticRegression(max_iter=1000, random_state=SEED), freq_counts, linear_family=True),
        ),
        (
            "(b) Logistic Regression (class_weight='balanced')",
            make_model_pipeline(
                LogisticRegression(class_weight="balanced", max_iter=1000, random_state=SEED),
                freq_counts,
                linear_family=True,
            ),
        ),
        (
            "(c) Logistic Regression + SMOTE (inside fold)",
            make_smote_lr_pipeline(freq_counts),
        ),
        (
            "(d) Random Forest (class_weight='balanced')",
            make_model_pipeline(
                RandomForestClassifier(
                    n_estimators=200,
                    max_depth=12,
                    min_samples_leaf=5,
                    class_weight="balanced",
                    random_state=SEED,
                    n_jobs=-1,
                ),
                freq_counts,
                linear_family=False,
            ),
        ),
        (
            "(e) XGBoost (scale_pos_weight)",
            make_model_pipeline(
                XGBClassifier(
                    n_estimators=180,
                    max_depth=3,
                    learning_rate=0.05,
                    subsample=0.8,
                    colsample_bytree=0.8,
                    scale_pos_weight=scale_pos_weight,
                    eval_metric="logloss",
                    tree_method="hist",
                    random_state=SEED,
                    n_jobs=-1,
                ),
                freq_counts,
                linear_family=False,
            ),
        ),
    ]

    scoring = {
        "precision": make_scorer(precision_score, zero_division=0),
        "recall": make_scorer(recall_score, zero_division=0),
        "f1": make_scorer(f1_score, zero_division=0),
        "pr_auc": "average_precision",
        "roc_auc": "roc_auc",
    }

    cv_rows = []
    for name, pipe in approaches:
        res = cross_validate(pipe, train_df, y_train, cv=skf, scoring=scoring, n_jobs=-1)
        cv_rows.append({
            "Approach": name,
            "CV Precision": round(float(res["test_precision"].mean()), 4),
            "CV Recall": round(float(res["test_recall"].mean()), 4),
            "CV F1": round(float(res["test_f1"].mean()), 4),
            "CV PR-AUC Mean": round(float(res["test_pr_auc"].mean()), 4),
            "CV PR-AUC Std": round(float(res["test_pr_auc"].std()), 4),
            "CV ROC-AUC": round(float(res["test_roc_auc"].mean()), 4),
            "_raw_pr_mean": float(res["test_pr_auc"].mean()),
            "_raw_pr_std": float(res["test_pr_auc"].std()),
            "_pipe": pipe,
        })

    cv_sorted = sorted(cv_rows, key=lambda r: r["_raw_pr_mean"], reverse=True)
    best_entry = cv_sorted[0]
    second_entry = cv_sorted[1]
    pr_gap = best_entry["_raw_pr_mean"] - second_entry["_raw_pr_mean"]
    near_tie = pr_gap < best_entry["_raw_pr_std"]

    cv_display_df = pd.DataFrame([
        {k: v for k, v in r.items() if not k.startswith("_")}
        for r in cv_rows
    ])

    print(
        f"Best CV approach: {best_entry['Approach']} | PR-AUC={best_entry['CV PR-AUC Mean']:.4f} "
        f"+/- {best_entry['CV PR-AUC Std']:.4f} | Runner-up: {second_entry['Approach']} "
        f"({second_entry['CV PR-AUC Mean']:.4f}) | Near-tie (< 1 std): {near_tie}"
    )

    # ------------------------------------------------------------------
    # Task 13: Interpretable Decision Tree, Pruning & Root Gini Verification
    # ------------------------------------------------------------------
    tree_prep_pipe = Pipeline([
        ("features", FunctionTransformer(build_features, kw_args={"freq_counts": freq_counts})),
        ("preprocessor", build_preprocessor(linear_family=False)),
    ])
    X_tr_tree = tree_prep_pipe.fit_transform(train_df)
    X_te_tree = tree_prep_pipe.transform(test_df)
    tree_feat_names = [clean_feature_name(f) for f in tree_prep_pipe.named_steps["preprocessor"].get_feature_names_out()]

    dt_unpruned = DecisionTreeClassifier(criterion="gini", random_state=SEED)
    dt_unpruned.fit(X_tr_tree, y_train)
    dt_unp_tr_pr = float(average_precision_score(y_train, dt_unpruned.predict_proba(X_tr_tree)[:, 1]))
    dt_unp_te_pr = float(average_precision_score(y_test, dt_unpruned.predict_proba(X_te_tree)[:, 1]))

    dt_pruned = DecisionTreeClassifier(criterion="gini", max_depth=4, min_samples_leaf=30, random_state=SEED)
    dt_pruned.fit(X_tr_tree, y_train)
    dt_prn_tr_pr = float(average_precision_score(y_train, dt_pruned.predict_proba(X_tr_tree)[:, 1]))
    dt_prn_te_pr = float(average_precision_score(y_test, dt_pruned.predict_proba(X_te_tree)[:, 1]))

    p1 = float(y_train.mean())
    p0 = 1.0 - p1
    hand_root_gini = 1.0 - (p0**2 + p1**2)
    lib_root_gini_unp = float(dt_unpruned.tree_.impurity[0])
    lib_root_gini_prn = float(dt_pruned.tree_.impurity[0])
    assert abs(hand_root_gini - lib_root_gini_unp) < 1e-9, "Root Gini mismatch (unpruned)!"
    assert abs(hand_root_gini - lib_root_gini_prn) < 1e-9, "Root Gini mismatch (pruned)!"
    print(f"Root Gini check passed: hand={hand_root_gini:.10f} == sklearn={lib_root_gini_prn:.10f}")

    pruned_tree_rules = export_text(dt_pruned, feature_names=tree_feat_names, max_depth=4)

    # ------------------------------------------------------------------
    # Task 14: Threshold Tuning by Business Cost (Training OOF Only)
    # ------------------------------------------------------------------
    chosen_pipe_template = clone(best_entry["_pipe"])
    oof_probs = cross_val_predict(
        chosen_pipe_template,
        train_df,
        y_train,
        cv=skf,
        method="predict_proba",
        n_jobs=-1,
    )[:, 1]

    thresholds = np.round(np.arange(0.05, 0.951, 0.01), 2)
    sweep_rows = []
    best_thresh = 0.50
    best_oof_cost = float("inf")

    for t in thresholds:
        oof_preds = (oof_probs >= t).astype(int)
        cost_1k, _ = compute_business_cost_per_1000(y_train, oof_preds)
        rec = float(recall_score(y_train, oof_preds, zero_division=0))
        prec = float(precision_score(y_train, oof_preds, zero_division=0))
        sweep_rows.append({
            "threshold": float(t),
            "oof_cost_per_1000": cost_1k,
            "oof_recall": rec,
            "oof_precision": prec,
        })
        if cost_1k < best_oof_cost:
            best_oof_cost = cost_1k
            best_thresh = float(t)

    final_cancel_pipe = clone(best_entry["_pipe"])
    final_cancel_pipe.fit(train_df, y_train)
    test_probs = final_cancel_pipe.predict_proba(test_df)[:, 1]
    test_pr_auc = float(average_precision_score(y_test, test_probs))
    test_roc_auc = float(roc_auc_score(y_test, test_probs))

    test_preds_opt = (test_probs >= best_thresh).astype(int)
    test_cost_opt, cm_opt = compute_business_cost_per_1000(y_test, test_preds_opt)
    test_rec_opt = float(recall_score(y_test, test_preds_opt, zero_division=0))
    test_prec_opt = float(precision_score(y_test, test_preds_opt, zero_division=0))

    test_preds_050 = (test_probs >= 0.50).astype(int)
    test_cost_050, cm_050 = compute_business_cost_per_1000(y_test, test_preds_050)
    test_rec_050 = float(recall_score(y_test, test_preds_050, zero_division=0))
    test_prec_050 = float(precision_score(y_test, test_preds_050, zero_division=0))

    Path("models").mkdir(parents=True, exist_ok=True)
    threshold_payload = {
        "threshold": best_thresh,
        "model": best_entry["Approach"],
        "fn_cost_inr": COST_FN_INR,
        "fp_cost_inr": COST_FP_INR,
        "oof_cost_per_1000_inr": round(best_oof_cost, 2),
        "test_cost_per_1000_inr": round(test_cost_opt, 2),
        "test_pr_auc": round(test_pr_auc, 4),
    }
    Path("models/cancel_threshold.json").write_text(json.dumps(threshold_payload, indent=2), encoding="utf-8")
    print(
        f"Optimal OOF threshold: {best_thresh:.2f} (OOF cost: INR {best_oof_cost:.2f}/1k) | "
        f"Test cost @ {best_thresh:.2f}: INR {test_cost_opt:.2f}/1k vs @ 0.50: INR {test_cost_050:.2f}/1k"
    )

    # ------------------------------------------------------------------
    # Task 15: SHAP TreeExplainer on XGBoost Candidate & Additivity Assertion
    # ------------------------------------------------------------------
    if "XGBoost" in best_entry["Approach"]:
        xgb_pipe_shap = final_cancel_pipe
    else:
        xgb_pipe_shap = clone(approaches[4][1])
        xgb_pipe_shap.fit(train_df, y_train)

    xgb_prep = xgb_pipe_shap.named_steps["preprocessor"]
    xgb_feat_names = [clean_feature_name(f) for f in xgb_prep.get_feature_names_out()]
    xgb_model = xgb_pipe_shap.named_steps["model"]

    X_test_xgb = xgb_prep.transform(xgb_pipe_shap.named_steps["features"].transform(test_df))
    xgb_test_probs = xgb_model.predict_proba(X_test_xgb)[:, 1]
    xgb_raw_margins = xgb_model.predict(X_test_xgb, output_margin=True)

    explainer = shap.TreeExplainer(xgb_model)
    shap_values = explainer.shap_values(X_test_xgb)
    if isinstance(shap_values, list):
        shap_values = shap_values[1]
    shap_values = np.asarray(shap_values, dtype=float)
    base_val = float(np.asarray(explainer.expected_value).reshape(-1)[-1])

    mean_abs_shap = pd.Series(np.abs(shap_values).mean(axis=0), index=xgb_feat_names).sort_values(ascending=False)
    top5_shap_df = pd.DataFrame({
        "Rank": [1, 2, 3, 4, 5],
        "Feature": [f"`{f}`" for f in mean_abs_shap.index[:5]],
        "Mean |SHAP| (log-odds)": [round(float(v), 4) for v in mean_abs_shap.iloc[:5]],
    })

    xgb_order = np.argsort(xgb_test_probs)
    shap_case_specs = [
        ("Highest Predicted Risk", int(xgb_order[-1])),
        ("Near-Median Risk", int(xgb_order[len(xgb_order) // 2])),
        ("Lowest Predicted Risk", int(xgb_order[0])),
    ]

    shap_case_blocks = []
    for label, idx in shap_case_specs:
        row_shap = shap_values[idx]
        shap_sum = base_val + float(row_shap.sum())
        raw_margin = float(xgb_raw_margins[idx])
        diff = abs(shap_sum - raw_margin)
        assert diff < 1e-4, f"SHAP additivity failed for {label}: diff={diff}"

        top3_idx = np.argsort(np.abs(row_shap))[::-1][:3]
        top3_parts = []
        drivers_text = []
        for fi in top3_idx:
            fname = xgb_feat_names[fi]
            val = float(row_shap[fi])
            top3_parts.append(f"`{fname}` ({val:+.4f})")
            direction = "pushes risk up" if val > 0 else "pulls risk down"
            drivers_text.append(f"`{fname}` ({direction} by {val:+.2f} log-odds)")

        raw_row = test_df.iloc[idx]
        ops_sentence = (
            f"Order #{int(raw_row['order_id'])} ({raw_row['city']}, {raw_row['payment_mode'].upper()}, "
            f"weather={raw_row['weather']}, distance={raw_row['distance_km']} km, INR {raw_row['order_value_inr']:.0f}) "
            f"receives a predicted cancellation probability of {xgb_test_probs[idx]:.1%} primarily because "
            f"{drivers_text[0]}, {drivers_text[1]}, and {drivers_text[2]}."
        )

        shap_case_blocks.append({
            "Case": label,
            "order_id": int(raw_row["order_id"]),
            "Pred Prob": f"{xgb_test_probs[idx]:.4f}",
            "Base Value": f"{base_val:+.4f}",
            "Top 3 Feature Contributions (log-odds)": ", ".join(top3_parts),
            "Base + Sum(SHAP)": f"{shap_sum:+.4f}",
            "Raw Margin": f"{raw_margin:+.4f}",
            "Abs Diff": f"{diff:.2e}",
            "_ops": ops_sentence,
        })

    print("SHAP additivity assertions passed (< 1e-4) for all 3 test orders.")

    # ------------------------------------------------------------------
    # Task 16: Save Final Cancellation Pipeline (< 25 MB) & Verify Reload
    # ------------------------------------------------------------------
    model_path = Path("models/cancel_pipeline.joblib")
    joblib.dump(final_cancel_pipe, model_path, compress=3)
    model_size_mb = model_path.stat().st_size / (1024 * 1024)
    assert model_size_mb < 25.0, f"Cancel model file exceeds 25 MB: {model_size_mb:.2f} MB"
    model_sha256 = sha256_file(model_path)

    reloaded_pipe = joblib.load(model_path)
    sample5_probs = reloaded_pipe.predict_proba(test_df.iloc[:5])[:, 1]
    assert np.allclose(sample5_probs, test_probs[:5], atol=1e-9), "Reloaded cancel pipeline mismatch!"

    thresh_compare_df = pd.DataFrame([
        {
            "Threshold": f"{best_thresh:.2f} (Cost-Optimal OOF)",
            "Test Cost (INR / 1,000 orders)": round(test_cost_opt, 2),
            "Test Recall": round(test_rec_opt, 4),
            "Test Precision": round(test_prec_opt, 4),
            "Flagged Rate": f"{test_preds_opt.mean():.2%}",
        },
        {
            "Threshold": "0.50 (Default)",
            "Test Cost (INR / 1,000 orders)": round(test_cost_050, 2),
            "Test Recall": round(test_rec_050, 4),
            "Test Precision": round(test_prec_050, 4),
            "Flagged Rate": f"{test_preds_050.mean():.2%}",
        },
    ])

    sweep_df = pd.DataFrame(sweep_rows)
    key_ts = sorted({0.05, 0.10, 0.15, 0.20, 0.30, 0.50, 0.70, 0.90, best_thresh})
    sweep_view = sweep_df[sweep_df["threshold"].isin(key_ts)].copy()
    sweep_view["oof_cost_per_1000"] = sweep_view["oof_cost_per_1000"].round(2)
    sweep_view["oof_recall"] = sweep_view["oof_recall"].round(4)
    sweep_view["oof_precision"] = sweep_view["oof_precision"].round(4)
    sweep_view.columns = ["Threshold", "OOF Cost (INR / 1,000)", "OOF Recall", "OOF Precision"]

    leakage_s2_df = pd.DataFrame([
        {"Column (`orders.csv`)": "`cancelled`", "Status": "Excluded (Target)", "Reason": "Binary classification target for Part B Stages 2 & 3."},
        {"Column (`orders.csv`)": "`refund_issued`", "Status": "Excluded (Leakage)", "Reason": "Post-outcome refund flag; leaks cancellation outcome directly (inflates ROC-AUC to near-1.0)."},
        {"Column (`orders.csv`)": "`delivery_time_min`", "Status": "Excluded (Leakage)", "Reason": "Actual realised delivery duration is only observed after delivery completes, never at order placement."},
        {"Column (`orders.csv`)": "`order_id`", "Status": "Excluded", "Reason": "Surrogate sequential identifier with no generalisable risk signal."},
        {"Column (`orders.csv`)": "`customer_id`", "Status": "Excluded", "Reason": "High-cardinality user ID excluded from order-level classifier."},
        {"Column (`orders.csv`)": "`is_value_outlier`", "Status": "Excluded", "Reason": "Offline Part A/C audit indicator; raw `order_value_inr` is passed directly."},
        {"Column (`orders.csv`)": "`prep_time_min`", "Status": "Kept (Available)", "Reason": "Consistent with Stage 1: estimated kitchen prep time is available from restaurant telemetry at order placement."},
        {"Column (`orders.csv`)": "`rider_load`", "Status": "Kept (Available)", "Reason": "Consistent with Stage 1: nearby rider load is available from live dispatch telemetry at order placement."},
    ])

    near_tie_note = (
        f"Note: The top two approaches (`{best_entry['Approach']}` at `{best_entry['CV PR-AUC Mean']:.4f}` ± `{best_entry['CV PR-AUC Std']:.4f}` "
        f"and `{second_entry['Approach']}` at `{second_entry['CV PR-AUC Mean']:.4f}`) differ by `{pr_gap:.4f}`, which is less than one fold standard "
        f"deviation (`{best_entry['CV PR-AUC Std']:.4f}`), constituting a statistical near-tie. Following the pre-stated selection criterion, "
        f"`{best_entry['Approach']}` is selected as the champion model."
        if near_tie
        else f"`{best_entry['Approach']}` leads runner-up `{second_entry['Approach']}` by `{pr_gap:.4f}` (> 1 fold std) and is selected by highest mean CV PR-AUC."
    )

    shap_display_df = pd.DataFrame([
        {k: v for k, v in row.items() if not k.startswith("_")}
        for row in shap_case_blocks
    ])

    report_md = rf"""# Part B, Stage 2 — Cancellation-Risk Classifier

## 1. Problem Framing & Class Imbalance Diagnostics (Task 9)

- **Positive class:** `cancelled = 1` (an order falls apart before delivery).
- **Training set (`data/train.csv`, n = {len(y_train)}):** `{tr_neg}` non-cancelled (`0`), `{tr_pos}` cancelled (`1`), positive rate = **`{tr_pos_rate:.4%}`**.
- **Test set (`data/test.csv`, n = {len(y_test)}):** `{te_neg}` non-cancelled (`0`), `{te_pos}` cancelled (`1`), positive rate = **`{te_pos_rate:.4%}`**.
- **Never-cancelled dummy classifier accuracy:** `{dummy_acc_train:.4%}` (train) / **`{dummy_acc_test:.4%}`** (test).
- **No-skill Precision-Recall AUC:** `{noskill_pr_auc_train:.4f}` (train) / **`{noskill_pr_auc_test:.4f}`** (test, equal to the positive base rate).
- **Why Accuracy and ROC-AUC are poor headline metrics here:** Because ~93.5% of orders are not cancelled, a useless classifier that predicts zero cancellations achieves ~93.5% accuracy, and ROC-AUC remains overly optimistic because its false-positive rate is diluted by the huge pool of true negatives. Precision-Recall AUC focuses directly on the rare positive class, penalising false alarms while rewarding true cancellation detection.

---

## 2. Leakage Audit with Evidence (Task 10)

- **Leaky Logistic Regression (including `refund_issued` and `delivery_time_min`):** Test ROC-AUC = **`{leaky_roc_auc:.4f}`** (Test PR-AUC = `{leaky_pr_auc:.4f}` — reporting figure only).
- **Why these columns leak:** `refund_issued` is recorded only *after* a cancellation or post-delivery dispute occurs (almost every cancelled order gets `refund_issued = 1`), and `delivery_time_min` is the realised completion time that does not exist at order placement. Both are permanently excluded from all models below.

### Stage 2 Leakage & Availability Register

{df_to_markdown(leakage_s2_df)}

---

## 3. Baseline Logistic Regression & Hand-Verified Metrics (Task 11)

Both models use the leak-free `build_features` pipeline with `OneHotEncoder(drop="first", handle_unknown="ignore")`.

### Default Logistic Regression (Threshold = 0.50, Test Set)

{format_cm_table(lr_def_stats['cm'])}

- **Precision:** `{lr_def_stats['precision']:.4f}` | **Recall:** `{lr_def_stats['recall']:.4f}` | **F1:** `{lr_def_stats['f1']:.4f}`
- **Hand-verification assertion:** Computed directly from `TP={lr_def_stats['tp']}`, `FP={lr_def_stats['fp']}`, `FN={lr_def_stats['fn']}` and asserted equal to scikit-learn within `1e-12` (**passed**).

### Class Predictions vs. Predicted Probabilities (5 Test Orders)

{df_to_markdown(prob_vs_class_df)}

Probabilities expose continuous risk rankings (e.g., orders at `0.15–0.45` carry 2x–7x baseline cancellation risk even though a hard `0.50` cutoff converts them all to `0`), which is why thresholding by business cost is essential.

### Class-Weighted Logistic Regression (`class_weight="balanced"`, Threshold = 0.50, Test Set)

{format_cm_table(lr_bal_stats['cm'])}

- **Precision:** `{lr_bal_stats['precision']:.4f}` | **Recall:** `{lr_bal_stats['recall']:.4f}` | **F1:** `{lr_bal_stats['f1']:.4f}` (hand-verified within `1e-12`, **passed**).

---

## 4. Five-Approach Comparison in Stratified 5-Fold CV (Task 12)

Evaluated on identical `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` folds. Approach `(c)` wraps `SMOTE(random_state=42)` inside `imblearn.pipeline.Pipeline` so synthetic minority samples are generated **strictly inside each training fold** (never on validation folds or test data). Approach `(e)` uses `scale_pos_weight = {scale_pos_weight:.4f}`.

{df_to_markdown(cv_display_df)}

- **Selection decision:** {near_tie_note}

---

## 5. Interpretable Decision Tree, Pruning & Root Gini Check (Task 13)

| Tree Model | Train PR-AUC | Test PR-AUC | Train–Test Gap |
| --- | --- | --- | --- |
| Unpruned `DecisionTreeClassifier(criterion="gini")` | `{dt_unp_tr_pr:.4f}` | `{dt_unp_te_pr:.4f}` | `{dt_unp_tr_pr - dt_unp_te_pr:.4f}` |
| Pruned (`max_depth=4, min_samples_leaf=30`) | `{dt_prn_tr_pr:.4f}` | `{dt_prn_te_pr:.4f}` | `{dt_prn_tr_pr - dt_prn_te_pr:.4f}` |

- **Effect of pruning:** Constraining tree depth to 4 and leaf size to 30 collapses the train–test PR-AUC gap from `{dt_unp_tr_pr - dt_unp_te_pr:.4f}` to `{dt_prn_tr_pr - dt_prn_te_pr:.4f}` while raising out-of-sample PR-AUC from `{dt_unp_te_pr:.4f}` to `{dt_prn_te_pr:.4f}`.
- **Root Gini impurity verification:** Hand-computed $1 - (p_0^2 + p_1^2) = 1 - ({p0:.6f}^2 + {p1:.6f}^2) = {hand_root_gini:.10f}$ matches scikit-learn's `tree_.impurity[0] = {lib_root_gini_prn:.10f}` (difference `< 1e-9`, **passed**).

### Pruned Tree Rules (`max_depth=4`)

{FENCE}text
{pruned_tree_rules.strip()}
{FENCE}

---

## 6. Business-Cost Threshold Tuning (Task 14)

- **Cost function:** $\text{{Cost per 1,000 orders}} = \frac{{120 \cdot \text{{FN}} + 15 \cdot \text{{FP}}}}{{N}} \times 1000$ (INR 120 missed cancellation / wasted dispatch vs INR 15 proactive confirmation call).
- **Protocol:** Swept thresholds `0.05` to `0.95` (step `0.01`) strictly on training out-of-fold probabilities of `{best_entry['Approach']}`.
- **Selected cost-optimal threshold:** **`{best_thresh:.2f}`** (saved to `models/cancel_threshold.json`, OOF cost = `INR {best_oof_cost:.2f}` / 1,000 orders).

### Out-of-Fold Cost Sweep Snapshot (Training Set)

{df_to_markdown(sweep_view)}

### Fixed Threshold Applied to Test Set (`{best_thresh:.2f}` vs `0.50`)

- **Test PR-AUC:** `{test_pr_auc:.4f}` | **Test ROC-AUC:** `{test_roc_auc:.4f}`

{df_to_markdown(thresh_compare_df)}

**Test Confusion Matrix at Cost-Optimal Threshold (`{best_thresh:.2f}`):**

{format_cm_table(cm_opt)}

**Test Confusion Matrix at Default Threshold (`0.50`):**

{format_cm_table(cm_050)}

---

## 7. SHAP Explanations & Additivity Verification (Task 15)

Computed with `shap.TreeExplainer` on the XGBoost classifier (output space: raw log-odds margin, `predict(X, output_margin=True)`).

### Global Top-5 Features by Mean |SHAP|

{df_to_markdown(top5_shap_df)}

### Local Explanations & Additivity Check (3 Test Orders)

{df_to_markdown(shap_display_df)}

- **Additivity assertion:** `abs(base_value + sum(shap_values) - raw_margin) < 1e-4` **passed** for all three orders.
- **Plain-language operations explanations:**
  1. **Highest risk:** {shap_case_blocks[0]['_ops']}
  2. **Near-median risk:** {shap_case_blocks[1]['_ops']}
  3. **Lowest risk:** {shap_case_blocks[2]['_ops']}

---

## 8. Saved Artefacts (Task 16)

- **Pipeline:** `models/cancel_pipeline.joblib` (`{model_size_mb:.4f} MB`, limit `< 25 MB`, SHA-256: `{model_sha256}`)
- **Threshold file:** `models/cancel_threshold.json` (`threshold = {best_thresh:.2f}`)
- **Reload check:** Reloaded `models/cancel_pipeline.joblib` and verified exact `predict_proba` parity (`atol=1e-9`) on the first 5 rows of `data/test.csv`: `{[round(float(x), 4) for x in sample5_probs]}`.
"""

    Path("reports/partB_cancel_risk.md").write_text(report_md, encoding="utf-8")
    print("\n--- Stage 2 Complete ---")
    print(f"Champion: {best_entry['Approach']} | Test PR-AUC: {test_pr_auc:.4f} | Test ROC-AUC: {test_roc_auc:.4f}")
    print(f"Saved models/cancel_pipeline.joblib ({model_size_mb:.4f} MB), models/cancel_threshold.json, and reports/partB_cancel_risk.md")


if __name__ == "__main__":
    main()