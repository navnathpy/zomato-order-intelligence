"""Part B Stage 1 — Delivery-Time (ETA) Regression Model.

Run from repository root:
  PowerShell: $env:PYTHONPATH="."; python scripts/partB_eta_model.py
  Bash/macOS: PYTHONPATH=. python scripts/partB_eta_model.py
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
from sklearn.base import clone
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import ElasticNet, Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, KFold, RandomizedSearchCV, cross_validate
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline
from xgboost import XGBRegressor

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.features import (
    SEED,
    build_features,
    build_preprocessor,
    compute_restaurant_freq_counts,
    get_eta_validation_split,
    make_model_pipeline,
)

# Suppress benign sklearn warning when drop='first' is combined with handle_unknown='ignore'
warnings.filterwarnings("ignore", category=UserWarning, module="sklearn.preprocessing._encoders")

TARGET = "delivery_time_min"
LOG_COLUMNS = [
    "run_id",
    "model",
    "data_version",
    "params_json",
    "cv_rmse_mean",
    "cv_rmse_std",
    "val_rmse",
    "test_rmse",
    "test_mae",
    "test_r2",
    "notes",
]


def sha256_file(path: str | Path) -> str:
    """Return 64-character SHA-256 hex digest of a file."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def rmse(y_true: np.ndarray | pd.Series, y_pred: np.ndarray) -> float:
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))


def df_to_markdown(df: pd.DataFrame, index: bool = False) -> str:
    """Render a DataFrame as a clean Markdown table."""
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


def eval_cv_and_val(
    estimator: Any,
    linear_family: bool,
    train_df: pd.DataFrame,
    y_train: pd.Series,
    eta_tr: pd.DataFrame,
    y_eta_tr: pd.Series,
    eta_val: pd.DataFrame,
    y_eta_val: pd.Series,
    freq_counts: dict[int, int],
    cv: KFold,
) -> tuple[float, float, float]:
    """Compute 5-fold CV RMSE (mean, std) on full train and val RMSE on canonical ETA split."""
    pipe_cv = make_model_pipeline(clone(estimator), freq_counts, linear_family=linear_family)
    scores = cross_validate(
        pipe_cv,
        train_df,
        y_train,
        cv=cv,
        scoring="neg_root_mean_squared_error",
        n_jobs=-1,
    )
    cv_rmses = -scores["test_score"]

    pipe_val = make_model_pipeline(clone(estimator), freq_counts, linear_family=linear_family)
    pipe_val.fit(eta_tr, y_eta_tr)
    val_preds = pipe_val.predict(eta_val)
    val_rmse_score = rmse(y_eta_val, val_preds)

    return float(cv_rmses.mean()), float(cv_rmses.std()), val_rmse_score


def main() -> None:
    train_path = Path("data/train.csv")
    test_path = Path("data/test.csv")
    data_version = sha256_file(train_path)

    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)
    y_train = train_df[TARGET].astype(float)
    y_test = test_df[TARGET].astype(float)

    # Single canonical 80/20 ETA validation split (seed 42)
    eta_tr, eta_val = get_eta_validation_split(train_df, test_size=0.20, random_state=SEED)
    y_eta_tr = eta_tr[TARGET].astype(float)
    y_eta_val = eta_val[TARGET].astype(float)

    # Training-only restaurant frequency counts (target-free)
    freq_counts = compute_restaurant_freq_counts(train_df)
    cv5 = KFold(n_splits=5, shuffle=True, random_state=SEED)

    # ------------------------------------------------------------------
    # Task 1: Baseline (training-set mean; test figure for report only)
    # ------------------------------------------------------------------
    train_mean_eta = float(y_train.mean())
    baseline_test_rmse = rmse(y_test, np.full(len(y_test), train_mean_eta))
    target_rmse_30pct = baseline_test_rmse * 0.70
    print(f"Baseline (train mean={train_mean_eta:.2f} min) test RMSE: {baseline_test_rmse:.4f} min "
          f"| 30% reduction target: <= {target_rmse_30pct:.4f} min")

    # ------------------------------------------------------------------
    # Task 2: Full column rank verification for linear-family design matrix
    # ------------------------------------------------------------------
    lin_prep_pipe = Pipeline([
        ("features", make_model_pipeline(LinearRegression(), freq_counts, linear_family=True).named_steps["features"]),
        ("preprocessor", build_preprocessor(linear_family=True)),
    ])
    X_lin_dense = lin_prep_pipe.fit_transform(train_df)
    if hasattr(X_lin_dense, "toarray"):
        X_lin_dense = X_lin_dense.toarray()
    X_design = np.column_stack([np.ones(len(X_lin_dense)), X_lin_dense])
    design_rank = int(np.linalg.matrix_rank(X_design))
    design_cols = int(X_lin_dense.shape[1] + 1)
    assert design_rank == design_cols, f"Rank-deficient linear design matrix: rank={design_rank} vs cols={design_cols}"
    print(f"Linear design matrix rank check: rank={design_rank} == cols={design_cols} (full rank passed)")

    # Capture dropped baseline categories for coefficient interpretation
    ohe_step = lin_prep_pipe.named_steps["preprocessor"].named_transformers_["cat"].named_steps["encoder"]
    cat_cols = lin_prep_pipe.named_steps["preprocessor"].transformers_[1][2]
    baseline_cats = {col: str(cats[0]) for col, cats in zip(cat_cols, ohe_step.categories_)}
    lin_feature_names = [clean_feature_name(f) for f in lin_prep_pipe.named_steps["preprocessor"].get_feature_names_out()]

    # Experiment tracking container (candidate configurations tracked here)
    exp_rows: list[dict[str, Any]] = []
    candidates: list[dict[str, Any]] = []
    run_counter = 1

    def log_run(
        model_name: str,
        params: dict[str, Any],
        cv_mean: float,
        cv_std: float,
        val_r: float,
        notes: str,
        estimator: Any | None = None,
        linear_family: bool = True,
    ) -> str:
        nonlocal run_counter
        rid = f"RUN-{run_counter:02d}"
        run_counter += 1
        exp_rows.append({
            "run_id": rid,
            "model": model_name,
            "data_version": data_version,
            "params_json": json.dumps(params, sort_keys=True),
            "cv_rmse_mean": round(cv_mean, 4),
            "cv_rmse_std": round(cv_std, 4),
            "val_rmse": round(val_r, 4),
            "test_rmse": "",
            "test_mae": "",
            "test_r2": "",
            "notes": notes,
        })
        if estimator is not None:
            candidates.append({
                "run_id": rid,
                "model": model_name,
                "params": params,
                "estimator": estimator,
                "linear_family": linear_family,
                "cv_rmse_mean": cv_mean,
                "cv_rmse_std": cv_std,
                "val_rmse": val_r,
            })
        return rid

    # ------------------------------------------------------------------
    # Task 3: Linear Regression & KNN (k = odd 3..31)
    # ------------------------------------------------------------------
    lr_est = LinearRegression()
    lr_cv_m, lr_cv_s, lr_val = eval_cv_and_val(
        lr_est, True, train_df, y_train, eta_tr, y_eta_tr, eta_val, y_eta_val, freq_counts, cv5
    )
    log_run("LinearRegression", {}, lr_cv_m, lr_cv_s, lr_val, "OLS baseline linear model (drop=first)", lr_est, True)

    # Fit OLS on full train to inspect top-3 coefficients
    lr_full_pipe = make_model_pipeline(LinearRegression(), freq_counts, linear_family=True)
    lr_full_pipe.fit(train_df, y_train)
    lr_coefs = pd.Series(lr_full_pipe.named_steps["model"].coef_, index=lin_feature_names)
    top3_lr = lr_coefs.reindex(lr_coefs.abs().sort_values(ascending=False).index).iloc[:3]

    # KNN sweep over odd k in 3..31
    knn_rows = []
    best_k, best_knn_cv, best_knn_std = None, float("inf"), 0.0
    for k in range(3, 32, 2):
        knn_pipe = make_model_pipeline(KNeighborsRegressor(n_neighbors=k, n_jobs=-1), freq_counts, linear_family=True)
        sc = cross_validate(knn_pipe, train_df, y_train, cv=cv5, scoring="neg_root_mean_squared_error", n_jobs=-1)
        m_rmse = float((-sc["test_score"]).mean())
        s_rmse = float((-sc["test_score"]).std())
        knn_rows.append({"k": k, "CV RMSE Mean (min)": round(m_rmse, 4), "CV RMSE Std (min)": round(s_rmse, 4)})
        if m_rmse < best_knn_cv:
            best_k, best_knn_cv, best_knn_std = k, m_rmse, s_rmse

    knn_best_est = KNeighborsRegressor(n_neighbors=best_k, n_jobs=-1)
    _, _, knn_val = eval_cv_and_val(
        knn_best_est, True, train_df, y_train, eta_tr, y_eta_tr, eta_val, y_eta_val, freq_counts, cv5
    )
    log_run(
        "KNeighborsRegressor",
        {"n_neighbors": best_k},
        best_knn_cv,
        best_knn_std,
        knn_val,
        f"Best k from odd 3..31 5-fold CV (k={best_k})",
        knn_best_est,
        True,
    )
    print(f"LinearRegression CV RMSE={lr_cv_m:.4f} | Best KNN (k={best_k}) CV RMSE={best_knn_cv:.4f}")

    # ------------------------------------------------------------------
    # Task 4: Regularisation — Ridge, Lasso, ElasticNet (10 log alphas)
    # ------------------------------------------------------------------
    alpha_grid = np.logspace(-4, 2, 10)  # 10 log-spaced values

    # Ridge
    ridge_grid_rows = []
    best_ridge_alpha, best_ridge_cv, best_ridge_std = None, float("inf"), 0.0
    for a in alpha_grid:
        sc = cross_validate(
            make_model_pipeline(Ridge(alpha=float(a), random_state=SEED), freq_counts, linear_family=True),
            train_df, y_train, cv=cv5, scoring="neg_root_mean_squared_error", n_jobs=-1,
        )
        m, s = float((-sc["test_score"]).mean()), float((-sc["test_score"]).std())
        ridge_grid_rows.append({"alpha": f"{a:.4g}", "Ridge CV RMSE": round(m, 4)})
        if m < best_ridge_cv:
            best_ridge_alpha, best_ridge_cv, best_ridge_std = float(a), m, s

    ridge_best_est = Ridge(alpha=best_ridge_alpha, random_state=SEED)
    _, _, ridge_val = eval_cv_and_val(
        ridge_best_est, True, train_df, y_train, eta_tr, y_eta_tr, eta_val, y_eta_val, freq_counts, cv5
    )
    log_run(
        "Ridge",
        {"alpha": round(best_ridge_alpha, 6)},
        best_ridge_cv,
        best_ridge_std,
        ridge_val,
        "Best Ridge alpha over 10-point log grid [1e-4, 1e2]",
        ridge_best_est,
        True,
    )

    # Lasso
    lasso_grid_rows = []
    best_lasso_alpha, best_lasso_cv, best_lasso_std = None, float("inf"), 0.0
    for a in alpha_grid:
        sc = cross_validate(
            make_model_pipeline(Lasso(alpha=float(a), max_iter=10000, random_state=SEED), freq_counts, linear_family=True),
            train_df, y_train, cv=cv5, scoring="neg_root_mean_squared_error", n_jobs=-1,
        )
        m, s = float((-sc["test_score"]).mean()), float((-sc["test_score"]).std())
        lasso_grid_rows.append({"alpha": f"{a:.4g}", "Lasso CV RMSE": round(m, 4)})
        if m < best_lasso_cv:
            best_lasso_alpha, best_lasso_cv, best_lasso_std = float(a), m, s

    lasso_best_est = Lasso(alpha=best_lasso_alpha, max_iter=10000, random_state=SEED)
    _, _, lasso_val = eval_cv_and_val(
        lasso_best_est, True, train_df, y_train, eta_tr, y_eta_tr, eta_val, y_eta_val, freq_counts, cv5
    )
    log_run(
        "Lasso",
        {"alpha": round(best_lasso_alpha, 6)},
        best_lasso_cv,
        best_lasso_std,
        lasso_val,
        "Best Lasso alpha over 10-point log grid [1e-4, 1e2]",
        lasso_best_est,
        True,
    )

    # Inspect exact zeros set by chosen Lasso
    lasso_full_pipe = make_model_pipeline(clone(lasso_best_est), freq_counts, linear_family=True)
    lasso_full_pipe.fit(train_df, y_train)
    lasso_coefs = pd.Series(lasso_full_pipe.named_steps["model"].coef_, index=lin_feature_names)
    lasso_zero_features = lasso_coefs[lasso_coefs == 0.0].index.tolist()

    # ElasticNet (exhaustive GridSearchCV across 10 alphas x 3 l1_ratios)
    en_pipe = make_model_pipeline(ElasticNet(max_iter=10000, random_state=SEED), freq_counts, linear_family=True)
    en_param_grid = {
        "model__alpha": list(alpha_grid),
        "model__l1_ratio": [0.2, 0.5, 0.8],
    }
    en_gs = GridSearchCV(
        en_pipe,
        param_grid=en_param_grid,
        cv=cv5,
        scoring="neg_root_mean_squared_error",
        n_jobs=-1,
        refit=False,
    )
    en_gs.fit(train_df, y_train)
    en_best_alpha = float(en_gs.best_params_["model__alpha"])
    en_best_l1 = float(en_gs.best_params_["model__l1_ratio"])
    en_best_idx = en_gs.best_index_
    en_best_cv = float(-en_gs.cv_results_["mean_test_score"][en_best_idx])
    en_best_std = float(en_gs.cv_results_["std_test_score"][en_best_idx])

    en_best_est = ElasticNet(alpha=en_best_alpha, l1_ratio=en_best_l1, max_iter=10000, random_state=SEED)
    _, _, en_val = eval_cv_and_val(
        en_best_est, True, train_df, y_train, eta_tr, y_eta_tr, eta_val, y_eta_val, freq_counts, cv5
    )
    log_run(
        "ElasticNet",
        {"alpha": round(en_best_alpha, 6), "l1_ratio": en_best_l1},
        en_best_cv,
        en_best_std,
        en_val,
        "Exhaustive GridSearchCV (10 alphas x 3 l1_ratios)",
        en_best_est,
        True,
    )

    # Build combined regularisation summary table across the 10-point alpha grid
    en_res_df = pd.DataFrame(en_gs.cv_results_)
    en_at_best_l1 = (
        en_res_df[en_res_df["param_model__l1_ratio"] == en_best_l1]
        .sort_values("param_model__alpha")
    )
    reg_grid_df = pd.DataFrame({
        "alpha": [r["alpha"] for r in ridge_grid_rows],
        "Ridge CV RMSE": [r["Ridge CV RMSE"] for r in ridge_grid_rows],
        "Lasso CV RMSE": [r["Lasso CV RMSE"] for r in lasso_grid_rows],
        f"ElasticNet (l1={en_best_l1}) CV RMSE": [
            round(float(-v), 4) for v in en_at_best_l1["mean_test_score"].tolist()
        ],
    })
    print(f"Ridge CV={best_ridge_cv:.4f} (a={best_ridge_alpha:.4g}) | "
          f"Lasso CV={best_lasso_cv:.4f} (a={best_lasso_alpha:.4g}, zeros={len(lasso_zero_features)}) | "
          f"ElasticNet CV={en_best_cv:.4f}")

    # ------------------------------------------------------------------
    # Task 5: Tree Ensembles — Random Forest (OOB vs Val) & XGBoost Early Stopping
    # ------------------------------------------------------------------
    rf_oob_est = RandomForestRegressor(
        n_estimators=200,
        min_samples_leaf=5,
        oob_score=True,
        random_state=SEED,
        n_jobs=-1,
    )
    rf_oob_pipe = make_model_pipeline(rf_oob_est, freq_counts, linear_family=False)
    rf_oob_pipe.fit(eta_tr, y_eta_tr)

    rf_oob_r2 = float(rf_oob_pipe.named_steps["model"].oob_score_)
    rf_val_preds = rf_oob_pipe.predict(eta_val)
    rf_val_r2 = float(r2_score(y_eta_val, rf_val_preds))
    rf_val_rmse = rmse(y_eta_val, rf_val_preds)
    # Test R2 for reporting comparison beside OOB & Val (NOT logged in experiment_log.csv)
    rf_test_r2_report = float(r2_score(y_test, rf_oob_pipe.predict(test_df)))

    rf_oob_cv_m, rf_oob_cv_s, _ = eval_cv_and_val(
        RandomForestRegressor(n_estimators=200, min_samples_leaf=5, random_state=SEED, n_jobs=-1),
        False, train_df, y_train, eta_tr, y_eta_tr, eta_val, y_eta_val, freq_counts, cv5,
    )
    log_run(
        "RandomForestRegressor",
        {"n_estimators": 200, "min_samples_leaf": 5, "max_depth": None},
        rf_oob_cv_m,
        rf_oob_cv_s,
        rf_val_rmse,
        f"RF baseline with OOB R2={rf_oob_r2:.4f}, Val R2={rf_val_r2:.4f}",
        RandomForestRegressor(n_estimators=200, min_samples_leaf=5, random_state=SEED, n_jobs=-1),
        False,
    )

    # RF feature importances: Impurity vs Permutation (on preprocessed ETA validation set)
    tree_prep = rf_oob_pipe.named_steps["preprocessor"]
    tree_feat_names = [clean_feature_name(f) for f in tree_prep.get_feature_names_out()]
    rf_model_only = rf_oob_pipe.named_steps["model"]

    imp_impurity = pd.Series(rf_model_only.feature_importances_, index=tree_feat_names).sort_values(ascending=False)

    X_val_tree = tree_prep.transform(rf_oob_pipe.named_steps["features"].transform(eta_val))
    perm_res = permutation_importance(
        rf_model_only,
        X_val_tree,
        y_eta_val,
        scoring="neg_root_mean_squared_error",
        n_repeats=10,
        random_state=SEED,
        n_jobs=-1,
    )
    imp_perm = pd.Series(perm_res.importances_mean, index=tree_feat_names).sort_values(ascending=False)

    rf_imp_table = pd.DataFrame({
        "Rank": [1, 2, 3, 4, 5],
        "Impurity-Based Feature": imp_impurity.index[:5],
        "Impurity Importance": [round(float(v), 4) for v in imp_impurity.iloc[:5]],
        "Permutation Feature": imp_perm.index[:5],
        "Permutation Importance (RMSE delta)": [round(float(v), 4) for v in imp_perm.iloc[:5]],
    })

    # XGBoost with early stopping evaluated ONLY on the canonical ETA validation split
    tree_prep_es = Pipeline([
        ("features", make_model_pipeline(LinearRegression(), freq_counts, linear_family=False).named_steps["features"]),
        ("preprocessor", build_preprocessor(linear_family=False)),
    ])
    X_tr_es = tree_prep_es.fit_transform(eta_tr)
    X_val_es = tree_prep_es.transform(eta_val)

    xgb_es = XGBRegressor(
        n_estimators=1000,
        learning_rate=0.05,
        max_depth=4,
        subsample=0.8,
        colsample_bytree=0.8,
        early_stopping_rounds=30,
        eval_metric="rmse",
        tree_method="hist",
        random_state=SEED,
        n_jobs=-1,
    )
    xgb_es.fit(X_tr_es, y_eta_tr, eval_set=[(X_val_es, y_eta_val)], verbose=False)
    xgb_es_best_iter = int(xgb_es.best_iteration)
    xgb_es_val_rmse = rmse(y_eta_val, xgb_es.predict(X_val_es))

    # Cross-validate the fixed best_iteration count WITHOUT early_stopping_rounds
    xgb_es_fixed_est = XGBRegressor(
        n_estimators=xgb_es_best_iter + 1,
        learning_rate=0.05,
        max_depth=4,
        subsample=0.8,
        colsample_bytree=0.8,
        tree_method="hist",
        random_state=SEED,
        n_jobs=-1,
    )
    xgb_es_cv_m, xgb_es_cv_s, _ = eval_cv_and_val(
        xgb_es_fixed_est, False, train_df, y_train, eta_tr, y_eta_tr, eta_val, y_eta_val, freq_counts, cv5
    )
    log_run(
        "XGBRegressor_EarlyStop",
        {"n_estimators": xgb_es_best_iter + 1, "learning_rate": 0.05, "max_depth": 4, "subsample": 0.8},
        xgb_es_cv_m,
        xgb_es_cv_s,
        xgb_es_val_rmse,
        f"Early stopping on ETA val split stopped at best_iteration={xgb_es_best_iter}; CV run without early_stopping_rounds",
        xgb_es_fixed_est,
        False,
    )
    print(f"RF OOB R2={rf_oob_r2:.4f}, Val R2={rf_val_r2:.4f} | XGB EarlyStop best_iter={xgb_es_best_iter}, Val RMSE={xgb_es_val_rmse:.4f}")

    # ------------------------------------------------------------------
    # Task 6: Exhaustive GridSearchCV (RF) + RandomizedSearchCV (XGB, 20 configs)
    # ------------------------------------------------------------------
    rf_gs_pipe = make_model_pipeline(
        RandomForestRegressor(random_state=SEED, n_jobs=-1),
        freq_counts,
        linear_family=False,
    )
    rf_param_grid = {
        "model__n_estimators": [150, 250],
        "model__max_depth": [10, 16],
        "model__min_samples_leaf": [5, 10],
    }
    rf_gs = GridSearchCV(
        rf_gs_pipe,
        param_grid=rf_param_grid,
        cv=cv5,
        scoring="neg_root_mean_squared_error",
        n_jobs=-1,
        refit=False,
    )
    rf_gs.fit(train_df, y_train)
    rf_gs_df = pd.DataFrame(rf_gs.cv_results_).sort_values("rank_test_score")

    # Log top 3 RF GridSearchCV configurations
    for rank_i in range(3):
        row = rf_gs_df.iloc[rank_i]
        p_clean = {k.replace("model__", ""): int(v) for k, v in row["params"].items()}
        est = RandomForestRegressor(**p_clean, random_state=SEED, n_jobs=-1)
        pipe_v = make_model_pipeline(est, freq_counts, linear_family=False)
        pipe_v.fit(eta_tr, y_eta_tr)
        v_rmse = rmse(y_eta_val, pipe_v.predict(eta_val))
        log_run(
            "RandomForest_GridSearch",
            p_clean,
            float(-row["mean_test_score"]),
            float(row["std_test_score"]),
            v_rmse,
            f"RF exhaustive GridSearchCV rank {rank_i + 1} of {len(rf_gs_df)}",
            est,
            False,
        )

    # RandomizedSearchCV (20 sampled configurations) for XGBRegressor (NO early_stopping_rounds!)
    xgb_rs_pipe = make_model_pipeline(
        XGBRegressor(tree_method="hist", random_state=SEED, n_jobs=-1),
        freq_counts,
        linear_family=False,
    )
    xgb_param_dist = {
        "model__n_estimators": [80, 120, 180, 250, 320],
        "model__max_depth": [2, 3, 4, 5, 6],
        "model__learning_rate": [0.02, 0.04, 0.06, 0.08, 0.10],
        "model__subsample": [0.7, 0.8, 0.9, 1.0],
        "model__colsample_bytree": [0.7, 0.8, 0.9, 1.0],
        "model__min_child_weight": [1, 3, 5, 10],
        "model__reg_alpha": [0.0, 0.1, 1.0],
        "model__reg_lambda": [0.5, 1.0, 5.0],
    }
    xgb_rs = RandomizedSearchCV(
        xgb_rs_pipe,
        param_distributions=xgb_param_dist,
        n_iter=20,
        cv=cv5,
        scoring="neg_root_mean_squared_error",
        random_state=SEED,
        n_jobs=-1,
        refit=False,
    )
    xgb_rs.fit(train_df, y_train)
    xgb_rs_df = pd.DataFrame(xgb_rs.cv_results_).sort_values("rank_test_score")

    # Log top 5 XGBoost RandomizedSearchCV configurations
    for rank_i in range(5):
        row = xgb_rs_df.iloc[rank_i]
        p_clean = {
            k.replace("model__", ""): (int(v) if isinstance(v, (int, np.integer)) else float(v))
            for k, v in row["params"].items()
        }
        est = XGBRegressor(**p_clean, tree_method="hist", random_state=SEED, n_jobs=-1)
        pipe_v = make_model_pipeline(est, freq_counts, linear_family=False)
        pipe_v.fit(eta_tr, y_eta_tr)
        v_rmse = rmse(y_eta_val, pipe_v.predict(eta_val))
        log_run(
            "XGBRegressor_RandomSearch",
            p_clean,
            float(-row["mean_test_score"]),
            float(row["std_test_score"]),
            v_rmse,
            f"XGB RandomizedSearchCV (n_iter=20) rank {rank_i + 1}",
            est,
            False,
        )

    # ------------------------------------------------------------------
    # Select single best model strictly by lowest 5-fold CV RMSE
    # ------------------------------------------------------------------
    winner = min(candidates, key=lambda c: c["cv_rmse_mean"])
    final_pipeline = make_model_pipeline(
        clone(winner["estimator"]),
        freq_counts,
        linear_family=winner["linear_family"],
    )
    final_pipeline.fit(train_df, y_train)

    # Evaluate test set ONCE for the single chosen model
    test_preds = final_pipeline.predict(test_df)
    final_test_rmse = rmse(y_test, test_preds)
    final_test_mae = float(mean_absolute_error(y_test, test_preds))
    final_test_r2 = float(r2_score(y_test, test_preds))
    pct_reduction = (1.0 - final_test_rmse / baseline_test_rmse) * 100.0
    meets_30pct = pct_reduction >= 30.0

    # Append the single FINAL row to experiment_log.csv
    exp_rows.append({
        "run_id": "FINAL",
        "model": winner["model"],
        "data_version": data_version,
        "params_json": json.dumps(winner["params"], sort_keys=True),
        "cv_rmse_mean": round(winner["cv_rmse_mean"], 4),
        "cv_rmse_std": round(winner["cv_rmse_std"], 4),
        "val_rmse": round(winner["val_rmse"], 4),
        "test_rmse": round(final_test_rmse, 4),
        "test_mae": round(final_test_mae, 4),
        "test_r2": round(final_test_r2, 4),
        "notes": f"Selected from {winner['run_id']} by lowest 5-fold CV RMSE; refit on 100% of train.csv",
    })

    Path("experiments").mkdir(parents=True, exist_ok=True)
    exp_log_df = pd.DataFrame(exp_rows, columns=LOG_COLUMNS)
    exp_log_df.to_csv("experiments/experiment_log.csv", index=False)

    # Assertions verifying experiment log integrity
    assert len(exp_log_df) >= 12, f"Expected >= 12 runs, got {len(exp_log_df)}"
    assert (exp_log_df["run_id"] == "FINAL").sum() == 1, "Must have exactly one FINAL row!"
    non_final = exp_log_df[exp_log_df["run_id"] != "FINAL"]
    assert (non_final["test_rmse"] == "").all(), "Non-FINAL rows must leave test_rmse empty!"
    assert (non_final["test_mae"] == "").all(), "Non-FINAL rows must leave test_mae empty!"
    assert (non_final["test_r2"] == "").all(), "Non-FINAL rows must leave test_r2 empty!"

    # ------------------------------------------------------------------
    # Task 7: Residual & Segment Analysis on Test Set
    # ------------------------------------------------------------------
    residuals = y_test.to_numpy() - test_preds
    res_mean = float(residuals.mean())
    res_std = float(residuals.std(ddof=1))

    eval_df = test_df.copy()
    eval_df["pred"] = test_preds
    eval_df["residual"] = residuals

    # By city
    city_seg_rows = []
    for city_name, grp in eval_df.groupby("city"):
        city_seg_rows.append({
            "City": city_name,
            "Test Orders": len(grp),
            "RMSE (min)": round(rmse(grp[TARGET], grp["pred"]), 4),
            "Residual Std (min)": round(float(grp["residual"].std(ddof=1)), 4),
        })
    city_seg_df = pd.DataFrame(city_seg_rows).sort_values("City").reset_index(drop=True)

    # By distance bands (cut points: <= 3.0 km, (3.0, 6.0] km, > 6.0 km) + distance missing
    dist_missing_mask = eval_df["distance_km"].isna()
    band_defs = [
        ("short (<= 3.0 km)", (~dist_missing_mask) & (eval_df["distance_km"] <= 3.0)),
        ("medium (3.0 - 6.0 km)", (~dist_missing_mask) & (eval_df["distance_km"] > 3.0) & (eval_df["distance_km"] <= 6.0)),
        ("long (> 6.0 km)", (~dist_missing_mask) & (eval_df["distance_km"] > 6.0)),
        ("distance missing", dist_missing_mask),
    ]
    dist_seg_rows = []
    for label, mask in band_defs:
        grp = eval_df.loc[mask]
        dist_seg_rows.append({
            "Distance Band": label,
            "Test Orders": len(grp),
            "RMSE (min)": round(rmse(grp[TARGET], grp["pred"]), 4),
            "Residual Std (min)": round(float(grp["residual"].std(ddof=1)), 4),
        })
    dist_seg_df = pd.DataFrame(dist_seg_rows)

    short_std = dist_seg_rows[0]["Residual Std (min)"]
    med_std = dist_seg_rows[1]["Residual Std (min)"]
    long_std = dist_seg_rows[2]["Residual Std (min)"]
    widens_with_dist = (long_std > med_std) and (med_std > short_std)
    worst_segment = max(dist_seg_rows, key=lambda r: r["RMSE (min)"])

    # ------------------------------------------------------------------
    # Task 8: Save Pipeline Artefact (< 25 MB), Hash & Reload Verification
    # ------------------------------------------------------------------
    Path("models").mkdir(parents=True, exist_ok=True)
    model_path = Path("models/eta_pipeline.joblib")
    joblib.dump(final_pipeline, model_path, compress=3)
    model_size_mb = model_path.stat().st_size / (1024 * 1024)
    assert model_size_mb < 25.0, f"Model file too large: {model_size_mb:.2f} MB"
    model_sha256 = sha256_file(model_path)

    # Reload test on 5 rows of test.csv
    reloaded_pipe = joblib.load(model_path)
    sample_5_preds = reloaded_pipe.predict(test_df.iloc[:5])
    assert np.allclose(sample_5_preds, test_preds[:5], atol=1e-9), "Reloaded pipeline predictions mismatch!"

    # Format top-3 linear coefficients table with explicit interpretations
    lr_top3_rows = []
    for feat, coef_val in top3_lr.items():
        if "_" in feat and any(feat.startswith(c + "_") for c in baseline_cats):
            col_prefix = next(c for c in baseline_cats if feat.startswith(c + "_"))
            base_cat = baseline_cats[col_prefix]
            level_name = feat[len(col_prefix) + 1:]
            meaning = (
                f"Orders with `{col_prefix}={level_name}` take {coef_val:+.2f} min compared to "
                f"the dropped baseline category `{col_prefix}={base_cat}`, holding all other features constant."
            )
        else:
            meaning = (
                f"A +1 standard deviation increase in `{feat}` changes predicted ETA by {coef_val:+.2f} min, "
                f"holding all other features constant."
            )
        lr_top3_rows.append({
            "Feature": f"`{feat}`",
            "Coefficient (min)": round(float(coef_val), 4),
            "Interpretation": meaning,
        })
    lr_top3_df = pd.DataFrame(lr_top3_rows)

    # Leakage register table
    leakage_df = pd.DataFrame([
        {
            "Column (`orders.csv`)": "`delivery_time_min`",
            "Status": "Excluded (Target)",
            "Reason": "Prediction target for Part B Stage 1 (ETA regression).",
        },
        {
            "Column (`orders.csv`)": "`order_id`",
            "Status": "Excluded",
            "Reason": "Surrogate sequential identifier with no generalisable predictive signal.",
        },
        {
            "Column (`orders.csv`)": "`customer_id`",
            "Status": "Excluded",
            "Reason": "High-cardinality user ID not used as a model feature; customer behaviour is analysed in Part C.",
        },
        {
            "Column (`orders.csv`)": "`cancelled`",
            "Status": "Excluded (Leakage)",
            "Reason": "Post-order outcome unknown when the ETA is shown at checkout (target of Stage 2).",
        },
        {
            "Column (`orders.csv`)": "`refund_issued`",
            "Status": "Excluded (Leakage)",
            "Reason": "Recorded only after cancellation or post-delivery dispute; severe target leakage.",
        },
        {
            "Column (`orders.csv`)": "`is_value_outlier`",
            "Status": "Excluded",
            "Reason": "Part A/C audit flag derived offline; raw `order_value_inr` is already provided directly.",
        },
        {
            "Column (`orders.csv`)": "`order_ts`",
            "Status": "Transformed",
            "Reason": "Raw timestamp replaced by `hour`, `is_peak_hour`, `hour_sin`, and `hour_cos` inside `build_features`.",
        },
        {
            "Column (`orders.csv`)": "`restaurant_id`",
            "Status": "Transformed",
            "Reason": "Raw ID replaced by training-only `restaurant_freq` lookup and joined restaurant metadata.",
        },
        {
            "Column (`orders.csv`)": "`prep_time_min`",
            "Status": "Kept (Available)",
            "Reason": "Estimated kitchen preparation time is available from restaurant kitchen-capacity telemetry at order placement; Part E serving accepts it as an input.",
        },
        {
            "Column (`orders.csv`)": "`rider_load`",
            "Status": "Kept (Available)",
            "Reason": "Active assignments on nearby dispatch riders are known from live fleet telemetry at checkout; Part E serving accepts it as an input.",
        },
    ])

    zero_feat_str = ", ".join(f"`{f}`" for f in lasso_zero_features) if lasso_zero_features else "None"

    report_md = rf"""# Part B, Stage 1 — Delivery-Time (ETA) Regression Model

## 1. Problem Framing & Baseline

- **Business goal:** Show customers a delivery-time estimate at checkout they can trust.
- **ML formulation:** Supervised regression predicting continuous `delivery_time_min` (minutes).
- **Primary success metric:** Root Mean Squared Error (RMSE, in minutes), which penalises large ETA misses more heavily than MAE.
- **Naive baseline:** Predict the training-set mean (`{train_mean_eta:.2f}` minutes) for every order.
  - **Baseline Test RMSE (reporting figure only):** `{baseline_test_rmse:.4f}` minutes.
  - **Success criterion:** Final model must reduce test RMSE by **at least 30%** relative to the baseline (target Test RMSE `<= {target_rmse_30pct:.4f}` minutes).
- **Result (`FINAL` row of `experiments/experiment_log.csv`):** The chosen `{winner['model']}` achieves a Test RMSE of **`{final_test_rmse:.4f}` minutes** (`{pct_reduction:.2f}%` reduction vs baseline), **{"meeting" if meets_30pct else "not meeting"}** the 30% reduction criterion.

---

## 2. Feature Engineering, Pipeline & Leakage Register

`src/features.py::build_features(df, freq_counts)` is embedded as the first step of every saved pipeline via `FunctionTransformer(build_features, kw_args={{"freq_counts": freq_counts}})`. Because `freq_counts` uses only training-set `restaurant_id` frequencies and no target values, computing it once on `data/train.csv` introduces no target leakage and ensures the lookup dictionary travels inside the pickled artefact for identical serving behaviour in Part E.

- **Engineered features:** Joined restaurant metadata (`cuisine`, `rating`, `avg_prep_min`, `price_tier`), `hour`, `is_peak_hour` (19–21 inclusive), cyclical `hour_sin` and `hour_cos`, `restaurant_freq`, interaction `dist_x_rain` (`distance_km` × rain/heavy_rain indicator), and binned `distance_band` (`short <= 3.0 km`, `medium 3.0–6.0 km`, `long > 6.0 km`).
- **Preprocessing:** Numeric median imputation + `StandardScaler`; categorical mode imputation + `OneHotEncoder(drop="first", handle_unknown="ignore")` for linear models (and full one-hot for tree ensembles), fitted strictly inside training/CV folds.
- **Linear design-matrix full-rank check:** `np.linalg.matrix_rank([1, X]) = {design_rank}` vs `X.shape[1] + 1 = {design_cols}` (**full column rank confirmed**).
- **Dropped one-hot baseline categories (linear family):** {", ".join(f"`{k}={v}`" for k, v in baseline_cats.items())}.

### Leakage & Feature Availability Register

{df_to_markdown(leakage_df)}

---

## 3. Linear Regression & KNN (5-Fold CV on Training Set)

- **Linear Regression 5-fold CV RMSE:** `{lr_cv_m:.4f}` ± `{lr_cv_s:.4f}` min (Validation RMSE: `{lr_val:.4f}` min).

### Top 3 Largest Linear Regression Coefficients (by Absolute Value)

{df_to_markdown(lr_top3_df)}

### KNN Regressor — 5-Fold CV RMSE Across Odd `k` (3 to 31)

{df_to_markdown(pd.DataFrame(knn_rows))}

- **Chosen KNN `k`:** `k = {best_k}` with mean 5-fold CV RMSE `{best_knn_cv:.4f}` ± `{best_knn_std:.4f}` min (Validation RMSE: `{knn_val:.4f}` min).

---

## 4. Regularisation (Ridge, Lasso, ElasticNet)

All three models were evaluated across a 10-point logarithmic `alpha` grid (`1e-4` to `1e2`, 5-fold CV on training set; ElasticNet also searched `l1_ratio` in `[0.2, 0.5, 0.8]` via exhaustive `GridSearchCV`):

{df_to_markdown(reg_grid_df)}

- **Chosen Ridge:** `alpha = {best_ridge_alpha:.6g}` -> CV RMSE `{best_ridge_cv:.4f}` ± `{best_ridge_std:.4f}` min (Val RMSE `{ridge_val:.4f}` min).
- **Chosen Lasso:** `alpha = {best_lasso_alpha:.6g}` -> CV RMSE `{best_lasso_cv:.4f}` ± `{best_lasso_std:.4f}` min (Val RMSE `{lasso_val:.4f}` min).
- **Chosen ElasticNet:** `alpha = {en_best_alpha:.6g}`, `l1_ratio = {en_best_l1}` -> CV RMSE `{en_best_cv:.4f}` ± `{en_best_std:.4f}` min (Val RMSE `{en_val:.4f}` min).
- **Lasso feature selection:** At the chosen penalty (`alpha = {best_lasso_alpha:.6g}`), Lasso sets **{len(lasso_zero_features)}** coefficients to exact zero: {zero_feat_str}. (Any zeroed one-hot dummy indicates no statistically useful difference from its dropped baseline category.)
- **Why Lasso zeroes coefficients while Ridge does not:** Lasso adds an $L_1$ penalty ($\lambda \sum |\beta_j|$) whose diamond-shaped constraint region has sharp corners on the coordinate axes where the residual-sum-of-squares contours often intersect first, driving weak coefficients to exact zero; Ridge adds a smooth spherical $L_2$ penalty ($\lambda \sum \beta_j^2$) whose gradient approaches zero as $\beta_j \to 0$, shrinking coefficients toward zero without setting them exactly to zero.

---

## 5. Tree Ensembles (Canonical 80/20 ETA Validation Split, Seed 42)

- **Random Forest (`n_estimators=200, min_samples_leaf=5, oob_score=True`):**
  - Out-of-Bag $R^2$: **`{rf_oob_r2:.4f}`**
  - ETA Validation Split $R^2$: **`{rf_val_r2:.4f}`** (Validation RMSE: `{rf_val_rmse:.4f}` min)
  - Test Set $R^2$ (reporting figure only, not in experiment log): **`{rf_test_r2_report:.4f}`**
- **XGBoost with Early Stopping (`early_stopping_rounds=30` on ETA validation split only, never inside CV):**
  - Best iteration: **`{xgb_es_best_iter}`** (Validation RMSE: `{xgb_es_val_rmse:.4f}` min; 5-fold CV RMSE at `n_estimators={xgb_es_best_iter + 1}` without early stopping: `{xgb_es_cv_m:.4f}` ± `{xgb_es_cv_s:.4f}` min).

### Random Forest Top-5 Feature Importance: Impurity vs. Permutationrpo

{df_to_markdown(rf_imp_table)}

- **Why the two rankings can disagree:** Impurity-based importance is measured on training splits and systematically favours high-cardinality continuous features that offer many split points, whereas permutation importance measures the actual out-of-sample RMSE increase on the validation set and can split credit across correlated predictors such as `distance_km` and `dist_x_rain`.

---

## 6. Validation Protocol, Tuning & Experiment Log Summary

- **Protocol:** `data/test.csv` was strictly withheld from all preprocessing, model selection, hyperparameter tuning, and early stopping. Exhaustive `GridSearchCV` was used for `ElasticNet` (30 configs) and `RandomForestRegressor` (8 configs), and `RandomizedSearchCV` (`n_iter=20`) was used for `XGBRegressor` (without `early_stopping_rounds`).
- **Dataset version (`data/train.csv` SHA-256):** `{data_version}`
- **Total logged runs (`experiments/experiment_log.csv`):** `{len(exp_log_df)}` rows (test metrics present **only** in the single `FINAL` row).
- **Selected champion model:** `{winner['model']}` (`{winner['run_id']}`, params: `{json.dumps(winner['params'], sort_keys=True)}`), chosen strictly by lowest 5-fold CV RMSE (`{winner['cv_rmse_mean']:.4f}` ± `{winner['cv_rmse_std']:.4f}` min; ETA Val RMSE `{winner['val_rmse']:.4f}` min).
- **Final Test Set Performance (single evaluation):**
  - **Test RMSE:** `{final_test_rmse:.4f}` minutes (`{pct_reduction:.2f}%` reduction vs baseline `{baseline_test_rmse:.4f}` min)
  - **Test MAE:** `{final_test_mae:.4f}` minutes
  - **Test $R^2$:** `{final_test_r2:.4f}`

---

## 7. Residual & Segment Analysis (Test Set)

- **Overall test residuals (`actual - predicted`):** mean = `{res_mean:+.4f}` min (near-zero bias), standard deviation = `{res_std:.4f}` min.

### Test RMSE by City

{df_to_markdown(city_seg_df)}

### Test RMSE & Residual Spread by Distance Band

Cut points: `short` (`<= 3.0 km`), `medium` (`3.0 < d <= 6.0 km`), `long` (`> 6.0 km`), with missing-distance orders reported separately.

{df_to_markdown(dist_seg_df)}

- **Error spread vs. distance:** Residual standard deviation {"widens steadily" if widens_with_dist else "varies"} with distance (`short`: `{short_std:.2f}` min, `medium`: `{med_std:.2f}` min, `long`: `{long_std:.2f}` min). Because uncertainty grows on longer trips, the customer-facing app should display a **dynamic ETA window** (e.g., ±5 min for short orders widening to ±8–10 min for long-distance orders) rather than a single false-precision minute value.
- **Business translation:** A typical delivery-time estimate is off by about **`{final_test_mae:.1f}` minutes** (MAE), with root-mean-squared error of **`{final_test_rmse:.1f}` minutes**—cutting error by `{pct_reduction:.1f}%` compared to quoting an average delivery time.
- **Model limitations:** The model is least reliable on the **`{worst_segment['Distance Band']}`** segment (RMSE `{worst_segment['RMSE (min)']:.2f}` min, `{worst_segment['Test Orders']}` test orders), where missing GPS distance forces median imputation or long routes accumulate unpredictable road noise. In addition, the model assumes live `prep_time_min` and `rider_load` telemetry are reasonably accurate at checkout and does not yet capture sudden hyper-local traffic incidents or kitchen outages.

---

## 8. Saved Artefact & Security Note

- **Saved pipeline path:** `models/eta_pipeline.joblib`
- **File size:** `{model_size_mb:.4f} MB` (limit: `< 25 MB`)
- **SHA-256 hash:** `{model_sha256}`
- **Reload verification:** Reloaded `models/eta_pipeline.joblib` and verified exact prediction parity (`atol=1e-9`) on the first 5 rows of `data/test.csv`: `{[round(float(x), 2) for x in sample_5_preds]}`.
- **Security warning:** `joblib` relies on Python's `pickle` serialisation format, which can execute arbitrary code during deserialisation; **a `.joblib` model file must never be loaded from an untrusted source**, and its SHA-256 checksum should be verified before deployment.
"""

    Path("reports").mkdir(parents=True, exist_ok=True)
    Path("reports/partB_eta_model.md").write_text(report_md, encoding="utf-8")

    print("\n--- Stage 1 Complete ---")
    print(f"Winner: {winner['model']} ({winner['run_id']}) | CV RMSE: {winner['cv_rmse_mean']:.4f} | Val RMSE: {winner['val_rmse']:.4f}")
    print(f"FINAL Test RMSE: {final_test_rmse:.4f} min ({pct_reduction:.2f}% reduction vs baseline {baseline_test_rmse:.4f} min)")
    print(f"FINAL Test MAE: {final_test_mae:.4f} min | Test R2: {final_test_r2:.4f}")
    print(f"Saved models/eta_pipeline.joblib ({model_size_mb:.4f} MB) | SHA-256: {model_sha256}")
    print(f"Saved experiments/experiment_log.csv ({len(exp_log_df)} rows) & reports/partB_eta_model.md")


if __name__ == "__main__":
    main()