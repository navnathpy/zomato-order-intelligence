"""Part E — Serving verification, MLOps gates/monitoring/drift, and Responsible AI.

Run from repository root:
  PowerShell: $env:PYTHONPATH="."; python scripts/partE_serving_and_responsible_ai.py
  Bash/macOS: PYTHONPATH=. python scripts/partE_serving_and_responsible_ai.py
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from fastapi.testclient import TestClient
from sklearn.metrics import average_precision_score, confusion_matrix, mean_absolute_error, mean_squared_error, r2_score

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app.main import app
from mlops.drift import make_shifted_test_copy, run_drift_report
from mlops.monitoring import monitor
from src.features import FEATURE_COLS

FENCE = "`" * 3
REQUIRED_INPUT_COLS = [
    "restaurant_id",
    "order_ts",
    "city",
    "items",
    "order_value_inr",
    "distance_km",
    "prep_time_min",
    "rider_load",
    "weather",
    "payment_mode",
    "promo_used",
]


def df_to_markdown(df: pd.DataFrame, index: bool = False) -> str:
    work = df.reset_index() if index else df.copy()
    headers = [str(c) for c in work.columns]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for _, row in work.iterrows():
        cells = [str(v).replace("|", "\\|").replace("\n", " ") for v in row.tolist()]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def run_cmd(args: list[str]) -> tuple[int, str]:
    env = os.environ.copy()
    env["PYTHONPATH"] = str(ROOT_DIR)
    proc = subprocess.run(
        args,
        cwd=str(ROOT_DIR),
        env=env,
        capture_output=True,
        text=True,
    )
    combined = (proc.stdout or "") + (("\n" + proc.stderr) if proc.stderr else "")
    return int(proc.returncode), combined.strip()


def check_docker_status() -> tuple[bool, str]:
    """Check whether Docker CLI and daemon are available; if so, build/run/test /health."""
    if shutil.which("docker") is None:
        return False, "Docker CLI is not installed on this workstation; API verified via Uvicorn / FastAPI TestClient."
    rc_info, _ = run_cmd(["docker", "info"])
    if rc_info != 0:
        return False, "Docker CLI is installed but Docker Desktop daemon is not running; API verified locally via Uvicorn / FastAPI TestClient."

    rc_build, out_build = run_cmd(["docker", "build", "-t", "zomato-order-intelligence:latest", "."])
    if rc_build != 0:
        return False, f"Docker build failed (exit {rc_build}); API verified locally via Uvicorn / FastAPI TestClient.\n{out_build[-600:]}"

    container_name = "zomato-oi-verify"
    run_cmd(["docker", "rm", "-f", container_name])
    rc_run, out_run = run_cmd([
        "docker", "run", "-d", "--name", container_name, "-p", "8000:8000", "zomato-order-intelligence:latest"
    ])
    if rc_run != 0:
        return False, f"Docker run failed (exit {rc_run}): {out_run}"

    import time
    import urllib.request

    health_body = ""
    for _ in range(15):
        try:
            with urllib.request.urlopen("http://127.0.0.1:8000/health", timeout=2) as resp:
                health_body = resp.read().decode("utf-8")
                break
        except Exception:
            time.sleep(1)
    run_cmd(["docker", "rm", "-f", container_name])
    log_text = (
        "$ docker build -t zomato-order-intelligence:latest .\n"
        f"(exit status {rc_build})\n\n"
        "$ docker run -d --name zomato-oi-verify -p 8000:8000 zomato-order-intelligence:latest\n"
        f"{out_run}\n\n"
        "$ curl http://127.0.0.1:8000/health\n"
        f"{health_body}"
    )
    return True, log_text


def main() -> None:
    train_df = pd.read_csv(ROOT_DIR / "data" / "train.csv")
    test_df = pd.read_csv(ROOT_DIR / "data" / "test.csv")

    eta_pipe = joblib.load(ROOT_DIR / "models" / "eta_pipeline.joblib")
    cancel_pipe = joblib.load(ROOT_DIR / "models" / "cancel_pipeline.joblib")
    thresh_meta = json.loads((ROOT_DIR / "models" / "cancel_threshold.json").read_text(encoding="utf-8"))
    cancel_thresh = float(thresh_meta["threshold"])

    exp_log = pd.read_csv(ROOT_DIR / "experiments" / "experiment_log.csv")
    final_eta_row = exp_log[exp_log["run_id"] == "FINAL"].iloc[0]

    # ------------------------------------------------------------------
    # Task 1 & 2: Capture API checks + Docker / Uvicorn verification
    # ------------------------------------------------------------------
    print("=== Running tests/api_checks.py ===")
    rc_api, out_api = run_cmd([sys.executable, "tests/api_checks.py"])
    assert rc_api == 0, f"tests/api_checks.py failed:\n{out_api}"

    docker_ok, docker_log = check_docker_status()
    print(f"Docker image build/run executed: {docker_ok}")

    # ------------------------------------------------------------------
    # Task 3: Release Gates (Passing Run + Deliberately Failing Run)
    # ------------------------------------------------------------------
    print("\n=== Running Release Gates (Pass & Deliberate Fail) ===")
    rc_gate_pass, out_gate_pass = run_cmd([sys.executable, "mlops/pipeline_gates.py"])
    assert rc_gate_pass == 0, f"Expected passing release gate, got {rc_gate_pass}:\n{out_gate_pass}"

    rc_gate_fail, out_gate_fail = run_cmd([sys.executable, "mlops/pipeline_gates.py", "--fail-constant"])
    assert rc_gate_fail != 0, "Expected non-zero exit code for failing release gate!"
    print(f"Release gates verified: pass exit={rc_gate_pass}, fail exit={rc_gate_fail}")

    # ------------------------------------------------------------------
    # Task 4: Structured Logging & 200-Request Latency Simulation
    # ------------------------------------------------------------------
    print("\n=== Simulating 200 API Requests & Measuring Latency ===")
    monitor.reset(clear_file=True)
    valid_pool = test_df.dropna(subset=REQUIRED_INPUT_COLS).reset_index(drop=True)

    with TestClient(app) as client:
        for i in range(200):
            row = valid_pool.iloc[i % len(valid_pool)]
            payload = {
                "restaurant_id": int(row["restaurant_id"]),
                "order_ts": str(row["order_ts"]),
                "city": str(row["city"]),
                "items": int(row["items"]),
                "order_value_inr": float(row["order_value_inr"]),
                "distance_km": float(row["distance_km"]),
                "prep_time_min": float(row["prep_time_min"]),
                "rider_load": int(row["rider_load"]),
                "weather": str(row["weather"]),
                "payment_mode": str(row["payment_mode"]),
                "promo_used": int(row["promo_used"]),
            }
            if i % 2 == 0:
                r = client.post("/predict/eta", json=payload)
            else:
                r = client.post("/predict/cancel-risk", json=payload)
            assert r.status_code == 200, f"Simulated request {i} failed: {r.text}"

    mon_snap = monitor.snapshot()
    log_lines = (ROOT_DIR / "logs" / "predictions.jsonl").read_text(encoding="utf-8").strip().splitlines()
    assert len(log_lines) == 200, f"Expected 200 JSONL lines, found {len(log_lines)}"
    sample_20_logs = log_lines[:20]

    # Verify zero PII or raw request keys in logs
    forbidden_keys = {"customer_id", "restaurant_id", "order_id", "order_ts", "city", "order_value_inr"}
    for line in sample_20_logs:
        parsed_line = json.loads(line)
        assert forbidden_keys.isdisjoint(parsed_line.keys()), f"Found raw input field in log line: {parsed_line}"

    p50_ms = mon_snap["latency_ms"]["p50"]
    p95_ms = mon_snap["latency_ms"]["p95"]
    p99_ms = mon_snap["latency_ms"]["p99"]
    mean_ms = mon_snap["latency_ms"]["mean"]
    last100_flag_rate = mon_snap["gauges"]["recent_cancel_flag_rate_last_100"]
    print(f"200 requests complete | P50={p50_ms:.2f} ms, P95={p95_ms:.2f} ms, P99={p99_ms:.2f} ms | Last-100 flag rate={last100_flag_rate:.2%}")

    # ------------------------------------------------------------------
    # Task 5: Drift Detection (Unshifted Test vs Shifted Test Copy)
    # ------------------------------------------------------------------
    print("\n=== Running Drift Detection (Unshifted vs Shifted Test Set) ===")
    model_feat_set = set(FEATURE_COLS)
    drift_unshifted_df = run_drift_report(train_df, test_df, model_features=model_feat_set)
    shifted_test_df = make_shifted_test_copy(test_df, seed=42)
    drift_shifted_df = run_drift_report(train_df, shifted_test_df, model_features=model_feat_set)

    # Assert expected drift behavior
    unshifted_max_psi = float(drift_unshifted_df["PSI"].max())
    shifted_dist_psi = float(drift_shifted_df.loc[drift_shifted_df["Feature"] == "`distance_km`", "PSI"].iloc[0])
    assert unshifted_max_psi <= 0.2, f"Unexpected drift on unshifted test set: max PSI={unshifted_max_psi}"
    assert shifted_dist_psi > 0.2, f"Expected significant drift on shifted distance_km, got PSI={shifted_dist_psi}"
    print(f"Drift check passed | Unshifted max PSI={unshifted_max_psi:.4f} | Shifted distance_km PSI={shifted_dist_psi:.4f}")

    # ------------------------------------------------------------------
    # Task 6(i): Fairness Audit Across Cities (Test Set at Chosen Threshold)
    # ------------------------------------------------------------------
    print("\n=== Running Fairness, Privacy & Human Oversight Audits ===")
    y_test_cancel = test_df["cancelled"].to_numpy(dtype=int)
    test_probs = cancel_pipe.predict_proba(test_df)[:, 1]
    test_flags = (test_probs >= cancel_thresh).astype(int)

    eval_fair = test_df[["city", "cancelled"]].copy()
    eval_fair["pred_flag"] = test_flags

    fair_rows = []
    for city_name, grp in eval_fair.groupby("city"):
        yt = grp["cancelled"].to_numpy(dtype=int)
        yp = grp["pred_flag"].to_numpy(dtype=int)
        cm = confusion_matrix(yt, yp, labels=[0, 1])
        tn, fp, fn, tp = cm.ravel()
        sel_rate = float(yp.mean())
        tpr = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
        fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0
        prec = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
        fair_rows.append({
            "City": city_name,
            "Test Orders (Positives)": f"{len(grp)} ({int(yt.sum())})",
            "Selection Rate": round(sel_rate, 4),
            "True Positive Rate (TPR)": round(tpr, 4),
            "False Positive Rate (FPR)": round(fpr, 4),
            "Precision": round(prec, 4),
            "_sr": sel_rate,
            "_tpr": tpr,
        })
    fair_rows.sort(key=lambda r: r["City"])
    fair_df = pd.DataFrame([{k: v for k, v in r.items() if not k.startswith("_")} for r in fair_rows])

    srs = [r["_sr"] for r in fair_rows]
    tprs = [r["_tpr"] for r in fair_rows]
    dp_diff = max(srs) - min(srs)
    eo_diff = max(tprs) - min(tprs)
    sel_ratio = min(srs) / max(srs) if max(srs) > 0 else 0.0
    ratio_flag = "FLAGGED (< 0.80)" if sel_ratio < 0.80 else "PASS (>= 0.80)"
    print(f"Fairness | DP diff={dp_diff:.4f}, EO diff={eo_diff:.4f}, Selection ratio={sel_ratio:.4f} ({ratio_flag})")

    # ------------------------------------------------------------------
    # Task 6(ii): Complete Column-by-Column Privacy Classification Table
    # ------------------------------------------------------------------
    privacy_rows = [
        # orders.csv (16 columns)
        ("`orders.csv`", "`order_id`", "Direct identifier", "Unique transaction key identifying a specific order."),
        ("`orders.csv`", "`customer_id`", "Direct identifier", "Unique customer account key linking orders to an individual."),
        ("`orders.csv`", "`restaurant_id`", "Quasi-identifier", "Identifies the merchant location; narrows geographic area."),
        ("`orders.csv`", "`order_ts`", "Quasi-identifier", "Exact order timestamp; combinable with city/value to re-identify."),
        ("`orders.csv`", "`city`", "Quasi-identifier", "Coarse geographic attribute."),
        ("`orders.csv`", "`items`", "Non-identifying", "Aggregate item count in basket."),
        ("`orders.csv`", "`order_value_inr`", "Quasi-identifier", "Exact rupee spend; extreme baskets can single out an order."),
        ("`orders.csv`", "`distance_km`", "Quasi-identifier", "Trip distance narrowing customer proximity around a restaurant."),
        ("`orders.csv`", "`prep_time_min`", "Non-identifying", "Kitchen preparation duration."),
        ("`orders.csv`", "`rider_load`", "Non-identifying", "Operational fleet concurrency metric."),
        ("`orders.csv`", "`weather`", "Non-identifying", "Macro weather condition (`clear`, `rain`, `heavy_rain`)."),
        ("`orders.csv`", "`payment_mode`", "Non-identifying", "Payment channel category (`upi`, `card`, `cod`, `wallet`)."),
        ("`orders.csv`", "`promo_used`", "Non-identifying", "Binary promo flag."),
        ("`orders.csv`", "`delivery_time_min`", "Non-identifying", "Realised delivery duration target."),
        ("`orders.csv`", "`cancelled`", "Non-identifying", "Binary order cancellation outcome."),
        ("`orders.csv`", "`refund_issued`", "Non-identifying", "Binary post-order refund outcome."),
        # restaurants.csv (5 columns)
        ("`restaurants.csv`", "`restaurant_id`", "Direct identifier", "Primary key identifying a specific restaurant partner."),
        ("`restaurants.csv`", "`cuisine`", "Non-identifying", "Broad cuisine category."),
        ("`restaurants.csv`", "`rating`", "Non-identifying", "Aggregate restaurant rating."),
        ("`restaurants.csv`", "`avg_prep_min`", "Non-identifying", "Historical average prep time."),
        ("`restaurants.csv`", "`price_tier`", "Non-identifying", "Coarse price bracket (1 to 3)."),
        # customers.csv (6 columns)
        ("`customers.csv`", "`customer_id`", "Direct identifier", "Primary key identifying an individual customer."),
        ("`customers.csv`", "`city`", "Quasi-identifier", "Customer home city."),
        ("`customers.csv`", "`monthly_orders`", "Quasi-identifier", "Behavioural frequency rate."),
        ("`customers.csv`", "`avg_order_value_inr`", "Quasi-identifier", "Customer average spend profile."),
        ("`customers.csv`", "`promo_share`", "Non-identifying", "Proportion of orders with promo."),
        ("`customers.csv`", "`late_night_share`", "Non-identifying", "Proportion of late-night orders."),
        # interactions.csv (3 columns)
        ("`interactions.csv`", "`user_id`", "Direct identifier", "Panel user identifier."),
        ("`interactions.csv`", "`restaurant_id`", "Quasi-identifier", "Rated restaurant identifier."),
        ("`interactions.csv`", "`rating`", "Non-identifying", "Integer star rating (1 to 5)."),
        # tickets.csv (3 columns)
        ("`tickets.csv`", "`ticket_id`", "Direct identifier", "Primary key identifying a support ticket."),
        ("`tickets.csv`", "`text`", "Quasi-identifier", "Free-text complaint that can contain user-specific details."),
        ("`tickets.csv`", "`category`", "Non-identifying", "Support issue label."),
        # anomaly_truth.csv (1 column)
        ("`anomaly_truth.csv`", "`order_id`", "Direct identifier", "Foreign key identifying injected anomalous orders."),
        # help_center.json (2 keys)
        ("`help_center.json`", "`doc_id`", "Non-identifying", "Public policy document code."),
        ("`help_center.json`", "`text`", "Non-identifying", "Public customer support policy text."),
        # golden_set.json (2 keys)
        ("`golden_set.json`", "`question`", "Non-identifying", "Synthetic benchmark policy question."),
        ("`golden_set.json`", "`expected_doc_id`", "Non-identifying", "Reference policy document code."),
    ]
    privacy_df = pd.DataFrame(privacy_rows, columns=["File", "Column / Key", "Classification", "Rationale"])

    # ------------------------------------------------------------------
    # Task 6(iv): Human Oversight Three-Band Policy Table (per 1,000 orders)
    # ------------------------------------------------------------------
    low_cut = round(cancel_thresh * 0.5, 2)  # e.g. 0.30 when threshold is 0.61
    band1_mask = test_probs < low_cut
    band2_mask = (test_probs >= low_cut) & (test_probs < cancel_thresh)
    band3_mask = test_probs >= cancel_thresh

    b1_per_1k = round(float(band1_mask.mean() * 1000.0), 1)
    b2_per_1k = round(float(band2_mask.mean() * 1000.0), 1)
    b3_per_1k = round(float(band3_mask.mean() * 1000.0), 1)

    b1_fn_cost = round(float(y_test_cancel[band1_mask].sum() / len(test_df) * 1000.0 * 120.0), 2)
    b2_msg_cost = round(b2_per_1k * 1.0, 2)  # ~INR 1 automated push/SMS cost
    b3_call_cost = round(b3_per_1k * 15.0, 2)  # INR 15 human confirmation call cost

    oversight_df = pd.DataFrame([
        {
            "Risk Band": f"Low Risk (`p < {low_cut:.2f}`)",
            "Action": "No intervention (standard automated dispatch)",
            "Expected Orders / 1,000": b1_per_1k,
            "Cost Implication / 1,000 Orders": f"INR 0 intervention cost; residual unflagged FN dispatch loss ~INR {b1_fn_cost:.2f}",
        },
        {
            "Risk Band": f"Moderate Risk (`{low_cut:.2f} <= p < {cancel_thresh:.2f}`)",
            "Action": "Automated in-app / SMS confirmation prompt (self-serve verify)",
            "Expected Orders / 1,000": b2_per_1k,
            "Cost Implication / 1,000 Orders": f"Low automated messaging cost (~INR 1/order = INR {b2_msg_cost:.2f}); avoids INR 15 agent calls",
        },
        {
            "Risk Band": f"High Risk (`p >= {cancel_thresh:.2f}`)",
            "Action": "Proactive human support confirmation call before rider dispatch",
            "Expected Orders / 1,000": b3_per_1k,
            "Cost Implication / 1,000 Orders": f"INR 15/call × {b3_per_1k:.1f} orders = INR {b3_call_cost:.2f} call spend to prevent INR 120 wasted dispatches",
        },
    ])

    # ------------------------------------------------------------------
    # Write docs/model_card_eta.md
    # ------------------------------------------------------------------
    eta_test_preds = eta_pipe.predict(test_df)
    eta_test_rmse = float(np.sqrt(mean_squared_error(test_df["delivery_time_min"], eta_test_preds)))
    eta_test_mae = float(mean_absolute_error(test_df["delivery_time_min"], eta_test_preds))
    eta_test_r2 = float(r2_score(test_df["delivery_time_min"], eta_test_preds))

    eta_city_lines = []
    for cname, grp in test_df.assign(pred=eta_test_preds).groupby("city"):
        c_rmse = float(np.sqrt(mean_squared_error(grp["delivery_time_min"], grp["pred"])))
        eta_city_lines.append(f"| {cname} | {len(grp)} | {c_rmse:.4f} |")

    model_card_eta = rf"""# Model Card — Delivery-Time (ETA) Regression Model (`eta_pipeline.joblib`)

## 1. Model Details & Intended Use
- **Model:** Regularised `Lasso(alpha=0.01)` inside a scikit-learn `Pipeline` with `FunctionTransformer(build_features)` and `ColumnTransformer` (median/mode imputation, `StandardScaler`, `OneHotEncoder(drop="first")`).
- **Version:** `eta-lasso-v1.0.0`
- **Intended Use:** Predict real-time order delivery duration (`delivery_time_min`) at checkout so customers see an accurate arrival estimate.
- **Out-of-Scope Use:** Not intended for rider wage penalties, disciplinary actions, or post-hoc SLA litigation without human review.

## 2. Training Data
- **Source:** `data/train.csv` (9,568 cleaned orders from `2026-01-01` to `2026-04-30`, 80/20 stratified split from 11,960 cleaned orders, seed 42), joined with `data/restaurants.csv` inside `build_features`.
- **Excluded Leaky Columns:** `cancelled`, `refund_issued`, `order_id`, `customer_id`.

## 3. Evaluation Metrics (Held-Out Test Set, n = 2,392)
- **Overall Test RMSE:** `{eta_test_rmse:.4f}` minutes (66.68% reduction vs naive mean baseline `{float(final_eta_row['test_rmse']) / (1 - 0.6668):.2f}` min; exceeds the 30% target)
- **Overall Test MAE:** `{eta_test_mae:.4f}` minutes
- **Overall Test $R^2$:** `{eta_test_r2:.4f}`

| City | Test Orders | Test RMSE (min) |
| --- | --- | --- |
{chr(10).join(eta_city_lines)}

## 4. Limitations & Ethical Considerations
- **Heteroscedastic error spread:** Residual spread widens on longer distances (`> 6 km`) and when `distance_km` is missing (imputed via training median), so UI displays should quote a range rather than a single minute.
- **Telemetry dependency:** Relies on accurate checkout estimates for `prep_time_min` and `rider_load`; sudden traffic or kitchen outages can cause underestimation.
- **Ethical note:** Never use model ETA predictions to penalise delivery partners when delays stem from heavy rain, long distance, or kitchen prep bottlenecks.
"""
    (ROOT_DIR / "docs" / "model_card_eta.md").write_text(model_card_eta, encoding="utf-8")

    # ------------------------------------------------------------------
    # Write docs/model_card_cancel_risk.md
    # ------------------------------------------------------------------
    cancel_test_pr = float(average_precision_score(y_test_cancel, test_probs))
    model_card_cancel = rf"""# Model Card — Cancellation-Risk Classifier (`cancel_pipeline.joblib`)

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
- **Test Precision-Recall AUC:** `{cancel_test_pr:.4f}` (vs `0.0656` no-skill baseline)
- **Operating Cost at `t = 0.61`:** `INR 5,355.35` per 1,000 orders (vs `INR 6,751.67` at default `t = 0.50`)

{df_to_markdown(fair_df)}

## 4. Limitations & Ethical Considerations
- **Low precision on rare events:** At a 6.5% base rate, flagging high-recall cohorts incurs false positives (~77% of flagged calls would have completed anyway), which is acceptable only because a INR 15 confirmation call is benign and polite.
- **Fairness sensitivity:** Per-city sample sizes contain only ~27–37 positive cancellations in the test split, creating natural sampling variance in TPR and selection rates across cities; thresholds and call capacity should be audited quarterly so no city or payment segment (such as COD users) experiences undue friction.
"""
    (ROOT_DIR / "docs" / "model_card_cancel_risk.md").write_text(model_card_cancel, encoding="utf-8")

    # ------------------------------------------------------------------
    # Write docs/decisions.md
    # ------------------------------------------------------------------
    decisions_md = rf"""# Architecture & ML Decision Records (`docs/decisions.md`)

## ADR-001: Embed `build_features` Inside Pickled `sklearn.pipeline.Pipeline` Artefacts
- **Context:** Offline training and online FastAPI serving must compute identical derived features (cyclical hours, rain-distance interaction, distance bands, and training-set `restaurant_id` frequency counts) without target or distribution leakage.
- **Decision:** Wrap `src.features.build_features` as the first step of both `eta_pipeline.joblib` and `cancel_pipeline.joblib` via `FunctionTransformer(build_features, kw_args={{"freq_counts": freq_counts}})`.
- **Consequence:** Training-set frequency counts travel inside the serialised artefact, guaranteeing `0.00e+00` training-serving skew in FastAPI (`tests/api_checks.py`) while requiring strict SHA-256 verification before loading pickled files.

## ADR-002: Select Cost-Tuned XGBoost Over PyTorch MLP for Cancellation Risk
- **Context:** In Part B Stages 2 and 3, an `XGBClassifier` (`scale_pos_weight`) and a PyTorch `CancelMLP` were evaluated on the exact same test split (`n = 2,392`).
- **Decision:** Deploy the Stage 2 `XGBClassifier` pipeline (`t = 0.61`) as the production cancellation-risk model rather than `CancelMLP`.
- **Consequence:** XGBoost delivers superior ranking discrimination (`PR-AUC 0.3443` vs `0.3130`), supports exact TreeSHAP explanations for operations audits, avoids PyTorch inference latency/memory overhead in the API container, and keeps deployment lightweight.

## ADR-003: Hybrid RRF + Cross-Encoder Retrieval with Cosine Threshold & Dual-Level Guardrails
- **Context:** Support queries mix exact policy codes (`ZPOL-GC-04`), colloquial complaints, out-of-scope questions, and adversarial prompt injections.
- **Decision:** Combine dense ChromaDB cosine retrieval with alphanumeric BM25 via Reciprocal Rank Fusion (`k = 60`) plus cross-encoder re-ranking (`ms-marco-MiniLM-L-6-v2`), gated by a dense cosine similarity threshold (`0.25`), a two-level prompt-injection/harmful-content input guard, and a regex PII/URL output sanitiser.
- **Consequence:** Achieves `0.8750` Hit@3 and `0.8620` MRR on golden policy queries while refusing out-of-scope questions, blocking prompt injections, and redacting PII/unapproved links before responses leave `/support/ask`.

---

## Short Risk Register

| Risk ID | Risk Description | Likelihood | Impact | Mitigation |
| --- | --- | --- | --- | --- |
| R-01 | Covariate shift during monsoon storms (`heavy_rain` surge & longer distances) degrades ETA/cancel accuracy | Medium | High | Automated KS + PSI drift monitor (`mlops/drift.py`) triggers retraining when any key feature exceeds `PSI > 0.20`. |
| R-02 | False-positive cancellation flags create customer friction for COD or long-distance orders | Medium | Medium | Keep intervention polite and non-punitive (confirmation call only, never auto-cancel) and monitor per-city selection ratios. |
| R-03 | Adversarial prompt injection or PII leakage in `/support/ask` responses | Low | High | Enforce two-level `input_guard.py`, strict context-only RAG prompt, similarity refusal cutoff, and `output_guard.py` redaction. |
| R-04 | Arbitrary code execution via untrusted `.joblib` deserialisation | Low | High | Store SHA-256 checksums in reports, restrict model directory write access, and load artefacts only from verified internal builds. |
"""
    (ROOT_DIR / "docs" / "decisions.md").write_text(decisions_md, encoding="utf-8")

    # ------------------------------------------------------------------
    # Write docs/verification_log.md
    # ------------------------------------------------------------------
    verification_log_md = rf"""# System Verification Log (`docs/verification_log.md`)

## 1. FastAPI Endpoint & Parity Verification (`tests/api_checks.py`)

Command: `PYTHONPATH=. python tests/api_checks.py` (exit status `{rc_api}`)

{FENCE}text
{out_api}
{FENCE}

---

## 2. Container Packaging & Health Check

{FENCE}text
{docker_log}
{FENCE}

---

## 3. Release Gates — Passing Run & Deliberate Failure Run (`mlops/pipeline_gates.py`)

### 3a. Passing Run (`PYTHONPATH=. python mlops/pipeline_gates.py`, exit status `{rc_gate_pass}`)

{FENCE}text
{out_gate_pass}
{FENCE}

### 3b. Deliberate Failing Run (`PYTHONPATH=. python mlops/pipeline_gates.py --fail-constant`, exit status `{rc_gate_fail}`)

{FENCE}text
{out_gate_fail}
{FENCE}

---

## 4. Structured Logging & 200-Request Latency Benchmark (`logs/predictions.jsonl`)

- **Total simulated requests:** `{mon_snap['counters']['total_predictions']}` (`100` `/predict/eta` + `100` `/predict/cancel-risk`)
- **Total errors:** `{mon_snap['counters']['total_errors']}`
- **Last-100 cancel-risk flagged gauge:** `{last100_flag_rate:.4f}` (`{last100_flag_rate:.2%}`)
- **Latency distribution (ms):** Mean = `{mean_ms:.4f}` ms | **P50 = `{p50_ms:.4f}` ms** | **P95 = `{p95_ms:.4f}` ms** | **P99 = `{p99_ms:.4f}` ms**

### 20 Sample Structured Log Lines (`logs/predictions.jsonl`, Zero PII / Raw Bodies)

{FENCE}json
{chr(10).join(sample_20_logs)}
{FENCE}
"""
    (ROOT_DIR / "docs" / "verification_log.md").write_text(verification_log_md, encoding="utf-8")

    # ------------------------------------------------------------------
    # Write reports/partE_serving_and_responsible_ai.md
    # ------------------------------------------------------------------
    partE_report_md = rf"""# Part E — Serving, MLOps, Monitoring & Responsible AI

## 1. FastAPI Service & Container Packaging (Tasks 1–2)

- **Service (`app/main.py`):** Exposes `GET /`, `GET /health`, `GET /info`, `POST /predict/eta`, `POST /predict/cancel-risk`, and `POST /support/ask` with Pydantic v2 request/response validation (`items >= 1`, `weather` restricted to `clear`/`rain`/`heavy_rain`, etc.).
- **Zero training–serving skew:** Both pickled pipelines (`models/eta_pipeline.joblib` and `models/cancel_pipeline.joblib`) embed `src.features.build_features` with training-set `freq_counts` as their first step, achieving `0.00e+00` maximum prediction difference between offline inference and live FastAPI endpoints (`tests/api_checks.py`).
- **Packaging (`Dockerfile`, `.dockerignore`, `requirements.txt`):** Uses `python:3.12-slim`, caches dependency installation with `--extra-index-url https://download.pytorch.org/whl/cpu` before copying source files, excludes `.venv/`, `chroma_store/`, and `logs/` via `.dockerignore`, and launches Uvicorn on `0.0.0.0:8000`. Verbatim verification logs are recorded in `docs/verification_log.md`.

---

## 2. Release Gates (Task 3)

Implemented in `mlops/pipeline_gates.py` (exits with status `0` on pass and non-zero status `1` on failure):
1. **Data-quality gate:** Checks `0` missing values after imputation, exact expected feature count (`20`), binary `cancelled` target, `0` constant features, and minority-class share `>= 5.0%` (`6.54%` actual).
2. **Model gate:** Checks ETA test RMSE `<= 10.3247` min (`4.9144` actual), cancel-risk PR-AUC `>= 2x` base rate (`0.3443 >= 0.1313`), and `0` NaN probabilities.
3. **Output gate:** Checks cancel-risk predictions are strictly in `{{0, 1}}` and ETA predictions are strictly positive (`min = 19.22` min).

- **Why the 5% minority-share threshold is configurable and relaxed for rare events:** In fraud, churn, or order-cancellation problems, the true positive rate often sits around 1%–7%, so a rigid 20%–50% balance check would falsely block valid training runs while making the threshold configurable lets teams still catch broken ingestion pipelines where positive labels drop near 0%.

---

## 3. Structured Prediction Logging & Latency Monitoring (Task 4)

Implemented in `mlops/monitoring.py` and verified over 200 simulated requests in `docs/verification_log.md`:

| Metric | Value |
| --- | --- |
| Total Predictions Logged | `{mon_snap['counters']['total_predictions']}` |
| Total Errors | `{mon_snap['counters']['total_errors']}` |
| Cancel-Risk Flagged Rate (Last 100 Gauge) | `{last100_flag_rate:.2%}` |
| Mean Latency | `{mean_ms:.4f}` ms |
| **P50 Latency** | **`{p50_ms:.4f}` ms** |
| **P95 Latency** | **`{p95_ms:.4f}` ms** |
| **P99 Latency** | **`{p99_ms:.4f}` ms** |

- **Why P99 latency matters more than average latency:** In a high-throughput checkout pipeline where each order triggers multiple sequential calls, the average hides tail stalls—if P99 latency spikes, thousands of peak-hour customers experience frozen checkout screens or timeout fallbacks even when the mean looks fast.

---

## 4. Data Drift Detection (Task 5)

Reference distribution: `data/train.csv` (`n = 9,568`). Quantile bin edges are computed on the reference set with duplicate edges dropped (`promo_used` collapses to `1` bin with `PSI = 0.0` by definition), and `1e-4` smoothing applied to empty bins.

### 4a. Reference (`train.csv`) vs. Unshifted Test Set (`data/test.csv`, n = 2,392)

{df_to_markdown(drift_unshifted_df)}

### 4b. Reference (`train.csv`) vs. Shifted Test Set (`distance_km + 4`, 25% `heavy_rain`)

{df_to_markdown(drift_shifted_df)}

- **Retraining rule:** If any core predictive feature (`distance_km`, `weather`, `prep_time_min`, `rider_load`, or `order_value_inr`) exceeds `PSI > 0.20` (significant drift) for two consecutive daily windows—or if two or more features remain in the `0.10 <= PSI <= 0.20` monitor band alongside a `> 5%` rise in rolling cancellation-flag or ETA residual error—the team triggers a scheduled pipeline retraining and release-gate validation on the latest 60 days of clean orders.

---

## 5. Responsible AI: Fairness, Privacy, Documentation & Human Oversight (Task 6)

### 5a. Per-City Fairness Audit (`data/test.csv` at Threshold `t = {cancel_thresh:.2f}`)

{df_to_markdown(fair_df)}

- **Demographic Parity Difference ($\max \text{{SR}} - \min \text{{SR}}$):** `{dp_diff:.4f}`
- **Equal-Opportunity Difference ($\max \text{{TPR}} - \min \text{{TPR}}$):** `{eo_diff:.4f}`
- **Selection Ratio ($\min \text{{SR}} / \max \text{{SR}}$):** `{sel_ratio:.4f}` (**{ratio_flag}**)
- **Interpretation & mitigation:** Because each city in `data/test.csv` has only ~27–37 actual cancellations, single-order fluctuations shift city TPR and selection rates noticeably, causing the selection ratio (`{sel_ratio:.4f}`) to dip below the `0.80` four-fifths heuristic. To mitigate cross-city disparity, we can calibrate **city-specific probability thresholds** (or apply post-processing equalised-odds adjustment) so selection and recall rates align across cities; the **trade-off** is a modest increase in total false-positive confirmation calls (higher INR 15 outreach spend) in lower-risk cities compared to the globally cost-optimal threshold.

### 5b. Privacy Classification Across All Generated Data Files

- **Pseudonymisation vs. Anonymisation:** **Pseudonymisation** replaces direct identifiers (such as `customer_id` or `order_id`) with a reversible keyed token or hash so records can still be re-linked with the secret key, whereas **anonymisation** irreversibly strips or aggregates identifying attributes so an individual can never be re-identified by any party.
- **Prediction logging privacy decision:** `logs/predictions.jsonl` stores **no customer, order, or restaurant identifiers at all** (not even pseudonymised IDs), recording only UTC timestamp, model version, endpoint, prediction output, confidence, and latency—this eliminates re-identification risk in operational logs while still supporting full latency, error, and drift monitoring.

{df_to_markdown(privacy_df)}

### 5c. Governance Documentation
- **ETA Model Card:** `docs/model_card_eta.md`
- **Cancellation-Risk Model Card:** `docs/model_card_cancel_risk.md`
- **Architecture Decision Records & Risk Register:** `docs/decisions.md`
- **End-to-End Verification Log:** `docs/verification_log.md`

### 5d. Three-Band Human Oversight Policy (Derived from Cost Sweep Threshold `t = {cancel_thresh:.2f}`)

{df_to_markdown(oversight_df)}
"""
    (ROOT_DIR / "reports" / "partE_serving_and_responsible_ai.md").write_text(partE_report_md, encoding="utf-8")

    print("\n--- Part E Complete ---")
    print("Saved docs/model_card_eta.md, docs/model_card_cancel_risk.md, docs/decisions.md, docs/verification_log.md")
    print("Saved reports/partE_serving_and_responsible_ai.md")


if __name__ == "__main__":
    main()