# Zomato Order Intelligence Platform

End-to-end machine learning, customer intelligence, retrieval-augmented support assistant, and FastAPI/MLOps system built on synthetic food-delivery data (seed `2026`).

## Repository Layout

[[FENCE]]text
README.md  requirements.txt  Dockerfile  .dockerignore  .gitignore
data/        generate_data.py, 8 raw files, train.csv, test.csv, train_imputed.csv, test_imputed.csv, oos_questions.json
src/         cleaning.py, features.py
scripts/     partA_clean_and_audit.py, partB_eta_model.py, partB_cancel_risk.py, partB_neural_challenger.py,
             partC_customer_intelligence.py, partD_build_index.py, partD_support_assistant.py,
             partE_serving_and_responsible_ai.py
reports/     partA_data_audit.md, partB_eta_model.md, partB_cancel_risk.md, partB_neural_challenger.md,
             partC_customer_intelligence.md, partD_support_assistant.md, partE_serving_and_responsible_ai.md
experiments/ experiment_log.csv
models/      eta_pipeline.joblib, cancel_pipeline.joblib, cancel_threshold.json, cancel_mlp.pt, rag_config.json
prompts/     triage_zero_shot.txt, triage_few_shot.txt, rag_answer.txt, judge_rubric.txt
app/         main.py (FastAPI), support_assistant.py
guardrails/  input_guard.py, output_guard.py
mlops/       pipeline_gates.py, monitoring.py, drift.py
tests/       api_checks.py
docs/        verification_log.md, model_card_eta.md, model_card_cancel_risk.md, decisions.md
logs/        predictions.jsonl (gitignored; written at runtime)
chroma_store/ persisted ChromaDB collection (gitignored; rebuilt by scripts/partD_build_index.py)
[[FENCE]]

## Data Dictionary

### `data/orders.csv` (raw, deliberately dirty)

| Column | Meaning |
| --- | --- |
| `order_id` | Unique order identifier |
| `customer_id` | Foreign key joining to `data/customers.csv` |
| `restaurant_id` | Foreign key joining to `data/restaurants.csv` |
| `order_ts` | Order timestamp stored in two formats (`YYYY-MM-DD HH:MM` and `DD/MM/YYYY HH:MM`) |
| `city` | Order city with inconsistent case, stray whitespace, and `"Bangalore"` spelling variants |
| `items` | Number of items in the basket (contains 25 impossible `0` rows in raw data) |
| `order_value_inr` | Basket value in INR; some rows stored as text (e.g., `INR 1,240`) |
| `distance_km` | Restaurant-to-customer delivery distance in km (contains missing and negative values in raw data) |
| `prep_time_min` | Kitchen preparation time in minutes (contains missing values) |
| `rider_load` | Orders already assigned to the rider (contains missing values) |
| `weather` | Weather condition (`clear`, `rain`, `heavy_rain`, or literal text `NA`) |
| `payment_mode` | Payment method (`upi`, `card`, `cod`, `wallet`) |
| `promo_used` | Binary indicator (`0`/`1`) for whether a promo code was applied |
| `delivery_time_min` | **Target for Part B Stage 1 (ETA regression)** in minutes |
| `cancelled` | **Target for Part B Stage 2 & 3 (cancellation classification)** (`0`/`1`) |
| `refund_issued` | Post-outcome binary indicator (`0`/`1`); excluded from models due to target leakage |

### Other Generated Data Files

- `data/restaurants.csv`: 240 restaurants (`restaurant_id`, `cuisine`, `rating`, `avg_prep_min`, `price_tier` 1–3).
- `data/customers.csv`: 1,800 customers (`customer_id`, `city`, `monthly_orders`, `avg_order_value_inr`, `promo_share`, `late_night_share`) across three latent behavioural segments.
- `data/interactions.csv`: 19,694 user-restaurant ratings (`user_id`, `restaurant_id`, `rating` 1–5; ~91.8% sparse; `user_id` is independent of `customers.csv`).
- `data/tickets.csv`: 600 support tickets (`ticket_id`, `text`, `category` across 6 classes) used for Part D triage.
- `data/help_center.json`: 18 policy documents (`doc_id`, `text`) indexed for Part D RAG retrieval.
- `data/golden_set.json`: 16 evaluation questions paired with `expected_doc_id` for Part D retrieval and judge evaluation.
- `data/anomaly_truth.csv`: `order_id` list of 120 injected abnormal baskets (25–39 items, INR 14,000–40,000) used solely to score Part C anomaly detectors.

## Free-Path Stack Choices

- **Tabular ML & Deep Learning:** Python 3.12, NumPy, pandas, SciPy, scikit-learn, imbalanced-learn, XGBoost, SHAP, and PyTorch (CPU wheel).
- **Embeddings, Re-Ranker & Vector Store:** Local `sentence-transformers` (`all-MiniLM-L6-v2`, 384-dim unit-normalised), `cross-encoder/ms-marco-MiniLM-L-6-v2`, `rank-bm25`, and local persisted ChromaDB (`chroma_store/`, cosine distance).
- **LLM Backend (Part D & E):** Supports local CPU `Qwen/Qwen2.5-0.5B-Instruct` (`do_sample=False`) as well as the rubric-approved deterministic stub (`USE_LLM_STUB=1`) for fast, offline reproducible execution without paid APIs.
- **Serving & Packaging:** FastAPI + Uvicorn + Pydantic v2 + `Dockerfile` (`python:3.12-slim` with `--extra-index-url https://download.pytorch.org/whl/cpu`).

## Exact Reproduction Commands (In Order)

Run every command from the repository root:

[[FENCE]]bash
# 0. Generate deterministic raw dataset (seed 2026)
python data/generate_data.py
# -> orders.csv rows: 12400 | unique order_id: 12000 | duplicates: 400

# 1. Part A: Clean orders, stratified 80/20 split, NumPy verification, and statistical audit
PYTHONPATH=. python scripts/partA_clean_and_audit.py
# -> Cleaned row count: 11960 (assertions passed) | NumPy vs pandas max absolute difference: 7.11e-15 (< 1e-6 passed)

# 2. Part B Stage 1: Feature engineering, CV/tuning, experiment log, and ETA regression pipeline
PYTHONPATH=. python scripts/partB_eta_model.py
# -> Winner: Lasso (RUN-04) | FINAL Test RMSE: 4.9144 min (66.68% reduction vs baseline 14.7496 min) | Test R2: 0.8890

# 3. Part B Stage 2: Cancellation-risk classifier, OOF cost threshold sweep, and TreeSHAP audit
PYTHONPATH=. python scripts/partB_cancel_risk.py
# -> Champion: (e) XGBoost (scale_pos_weight) | Optimal OOF threshold: 0.61 | Test PR-AUC: 0.3443 | Test Cost: INR 5355.35/1k

# 4. Part B Stage 3: PyTorch neural-network challenger and head-to-head comparison
PYTHONPATH=. python scripts/partB_neural_challenger.py
# -> Parameter count check passed: 4353 == 4353 | Stage 3 CancelMLP @ t=0.66 -> Test PR-AUC=0.3130, Cost=INR 5273.83/1k

# 5. Part C: K-Means segmentation (K=3), PCA, anomaly detection, and item-based collaborative filtering
PYTHONPATH=. python scripts/partC_customer_intelligence.py
# -> Chosen K=3 (Dunn=0.3342) | IsoForest(0.01) F1=0.9750 | Global-mean RMSE=1.1751 vs Item-CF RMSE=1.0055

# 6. Part D (Index): Rebuild persisted cosine ChromaDB collection
PYTHONPATH=. python scripts/partD_build_index.py
# -> ChromaDB persisted collection 'zomato_help_center' count: 18 (space=cosine)

# 7. Part D (Assistant): Ticket triage, 4-retriever comparison, threshold sweep, guardrails, and judge
USE_LLM_STUB=1 PYTHONPATH=. python scripts/partD_support_assistant.py
# -> Few-Shot acc=100.00% | Best retriever: reranked (Hit@3=0.8750, MRR=0.8620) | Threshold: 0.25 | Human vs Judge MAD: 0.1250

# 8. Part E: API checks, release gates, 200-request latency log, drift, fairness/privacy, model cards & verification log
PYTHONPATH=. python scripts/partE_serving_and_responsible_ai.py
# -> ALL API CHECKS PASSED (exit status 0) | Release gates pass/fail verified | Reports & docs generated
[[FENCE]]

## Running the API Service

### Local Uvicorn Execution

[[FENCE]]bash
PYTHONPATH=. python scripts/partD_build_index.py
PYTHONPATH=. uvicorn app.main:app --host 0.0.0.0 --port 8000
[[FENCE]]

Verify health in another terminal:

[[FENCE]]bash
curl http://127.0.0.1:8000/health
[[FENCE]]

### Docker Container Execution

[[FENCE]]bash
docker build -t zomato-order-intelligence:latest .
docker run -d -p 8000:8000 zomato-order-intelligence:latest
curl http://127.0.0.1:8000/health
[[FENCE]]