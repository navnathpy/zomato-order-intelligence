# System Verification Log (`docs/verification_log.md`)

## 1. FastAPI Endpoint & Parity Verification (`tests/api_checks.py`)

Command: `PYTHONPATH=. python tests/api_checks.py` (exit status `0`)

```text
PASS: GET / -> 200
PASS: GET /health -> {'status': 'ok'}
PASS: GET /info -> 200 (models & feature lists verified)
PASS: POST /predict/eta with items=0 -> 422 Unprocessable Entity
PASS: 5-row API vs offline parity | max ETA diff=0.00e+00 (< 1e-9) | max cancel prob diff=0.00e+00 (< 1e-9)
PASS: POST /support/ask valid policy question -> 200 (grounded answer returned)
PASS: POST /support/ask prompt injection -> refused=True
ALL API CHECKS PASSED (exit status 0)


Loading weights:   0%|          | 0/103 [00:00<?, ?it/s]
Loading weights: 100%|##########| 103/103 [00:00<00:00, 1679.87it/s]
Warning: You are sending unauthenticated requests to the HF Hub. Please set a HF_TOKEN to enable higher rate limits and faster downloads.

Loading weights:   0%|          | 0/105 [00:00<?, ?it/s]
Loading weights: 100%|##########| 105/105 [00:00<00:00, 1598.40it/s]
```

---

## 2. Container Packaging & Health Check

```text
Docker CLI is not installed on this workstation; API verified via Uvicorn / FastAPI TestClient.
```

---

## 3. Release Gates — Passing Run & Deliberate Failure Run (`mlops/pipeline_gates.py`)

### 3a. Passing Run (`PYTHONPATH=. python mlops/pipeline_gates.py`, exit status `0`)

```text
[PASS] data_quality_gate: All data checks passed (0 post-imputation nulls, 20 features, 0 constant columns, minority share=6.54% >= 5.00%).
[PASS] model_gate: All model checks passed (ETA RMSE=4.9144 <= 10.3247; Cancel PR-AUC=0.3443 >= 0.1313; 0 NaNs).
[PASS] output_gate: All output checks passed (cancel labels in {0, 1}; min ETA=19.22 min > 0).
OVERALL RELEASE GATE RESULT: PASS (exit status 0)
```

### 3b. Deliberate Failing Run (`PYTHONPATH=. python mlops/pipeline_gates.py --fail-constant`, exit status `1`)

```text
[FAIL] data_quality_gate: Constant feature(s) detected with zero variance: ['items'].
[PASS] model_gate: All model checks passed (ETA RMSE=4.9144 <= 10.3247; Cancel PR-AUC=0.3443 >= 0.1313; 0 NaNs).
[PASS] output_gate: All output checks passed (cancel labels in {0, 1}; min ETA=19.22 min > 0).
OVERALL RELEASE GATE RESULT: FAIL (exiting with status 1)
```

---

## 4. Structured Logging & 200-Request Latency Benchmark (`logs/predictions.jsonl`)

- **Total simulated requests:** `200` (`100` `/predict/eta` + `100` `/predict/cancel-risk`)
- **Total errors:** `0`
- **Last-100 cancel-risk flagged gauge:** `0.2100` (`21.00%`)
- **Latency distribution (ms):** Mean = `43.6760` ms | **P50 = `43.4441` ms** | **P95 = `46.4971` ms** | **P99 = `82.0599` ms**

### 20 Sample Structured Log Lines (`logs/predictions.jsonl`, Zero PII / Raw Bodies)

```json
{"timestamp":"2026-12-15T15:33:41.261745+00:00","model_version":"eta-lasso-v1.0.0","endpoint":"/predict/eta","prediction":49.436,"confidence":0.889,"latency_ms":93.5917}
{"timestamp":"2026-12-15T15:33:41.293264+00:00","model_version":"cancel-xgb-v1.0.0","endpoint":"/predict/cancel-risk","prediction":{"cancel_probability":0.641616,"flag":1},"confidence":0.641616,"latency_ms":23.9945}
{"timestamp":"2026-12-15T15:33:41.331859+00:00","model_version":"eta-lasso-v1.0.0","endpoint":"/predict/eta","prediction":58.7326,"confidence":0.889,"latency_ms":32.2807}
{"timestamp":"2026-12-15T15:33:41.373887+00:00","model_version":"cancel-xgb-v1.0.0","endpoint":"/predict/cancel-risk","prediction":{"cancel_probability":0.031786,"flag":0},"confidence":0.968214,"latency_ms":36.3725}
{"timestamp":"2026-12-15T15:33:41.411429+00:00","model_version":"eta-lasso-v1.0.0","endpoint":"/predict/eta","prediction":58.6482,"confidence":0.889,"latency_ms":31.8924}
{"timestamp":"2026-12-15T15:33:41.446159+00:00","model_version":"cancel-xgb-v1.0.0","endpoint":"/predict/cancel-risk","prediction":{"cancel_probability":0.357556,"flag":0},"confidence":0.642444,"latency_ms":27.7851}
{"timestamp":"2026-12-15T15:33:41.482750+00:00","model_version":"eta-lasso-v1.0.0","endpoint":"/predict/eta","prediction":57.0078,"confidence":0.889,"latency_ms":29.6238}
{"timestamp":"2026-12-15T15:33:41.519980+00:00","model_version":"cancel-xgb-v1.0.0","endpoint":"/predict/cancel-risk","prediction":{"cancel_probability":0.248448,"flag":0},"confidence":0.751552,"latency_ms":30.3928}
{"timestamp":"2026-12-15T15:33:41.558040+00:00","model_version":"eta-lasso-v1.0.0","endpoint":"/predict/eta","prediction":58.9599,"confidence":0.889,"latency_ms":30.8862}
{"timestamp":"2026-12-15T15:33:41.594637+00:00","model_version":"cancel-xgb-v1.0.0","endpoint":"/predict/cancel-risk","prediction":{"cancel_probability":0.158391,"flag":0},"confidence":0.841609,"latency_ms":29.7794}
{"timestamp":"2026-12-15T15:33:41.630748+00:00","model_version":"eta-lasso-v1.0.0","endpoint":"/predict/eta","prediction":58.9621,"confidence":0.889,"latency_ms":29.3433}
{"timestamp":"2026-12-15T15:33:41.669221+00:00","model_version":"cancel-xgb-v1.0.0","endpoint":"/predict/cancel-risk","prediction":{"cancel_probability":0.175383,"flag":0},"confidence":0.824617,"latency_ms":32.0517}
{"timestamp":"2026-12-15T15:33:41.706613+00:00","model_version":"eta-lasso-v1.0.0","endpoint":"/predict/eta","prediction":43.3408,"confidence":0.889,"latency_ms":30.2127}
{"timestamp":"2026-12-15T15:33:41.746813+00:00","model_version":"cancel-xgb-v1.0.0","endpoint":"/predict/cancel-risk","prediction":{"cancel_probability":0.492754,"flag":0},"confidence":0.507246,"latency_ms":32.8525}
{"timestamp":"2026-12-15T15:33:41.788322+00:00","model_version":"eta-lasso-v1.0.0","endpoint":"/predict/eta","prediction":43.5205,"confidence":0.889,"latency_ms":34.1302}
{"timestamp":"2026-12-15T15:33:41.833551+00:00","model_version":"cancel-xgb-v1.0.0","endpoint":"/predict/cancel-risk","prediction":{"cancel_probability":0.338854,"flag":0},"confidence":0.661146,"latency_ms":37.5184}
{"timestamp":"2026-12-15T15:33:41.879030+00:00","model_version":"eta-lasso-v1.0.0","endpoint":"/predict/eta","prediction":61.4698,"confidence":0.889,"latency_ms":37.7124}
{"timestamp":"2026-12-15T15:33:41.930208+00:00","model_version":"cancel-xgb-v1.0.0","endpoint":"/predict/cancel-risk","prediction":{"cancel_probability":0.647235,"flag":1},"confidence":0.647235,"latency_ms":41.6994}
{"timestamp":"2026-12-15T15:33:41.982486+00:00","model_version":"eta-lasso-v1.0.0","endpoint":"/predict/eta","prediction":88.1807,"confidence":0.889,"latency_ms":42.7633}
{"timestamp":"2026-12-15T15:33:42.032824+00:00","model_version":"cancel-xgb-v1.0.0","endpoint":"/predict/cancel-risk","prediction":{"cancel_probability":0.141643,"flag":0},"confidence":0.858357,"latency_ms":40.4349}
```
