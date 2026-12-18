# Architecture & ML Decision Records (`docs/decisions.md`)

## ADR-001: Embed `build_features` Inside Pickled `sklearn.pipeline.Pipeline` Artefacts
- **Context:** Offline training and online FastAPI serving must compute identical derived features (cyclical hours, rain-distance interaction, distance bands, and training-set `restaurant_id` frequency counts) without target or distribution leakage.
- **Decision:** Wrap `src.features.build_features` as the first step of both `eta_pipeline.joblib` and `cancel_pipeline.joblib` via `FunctionTransformer(build_features, kw_args={"freq_counts": freq_counts})`.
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

## Operational Monitoring & Audit Cadence
- **Daily automated checks:** Run `mlops/pipeline_gates.py` and `mlops/drift.py` against rolling order logs to flag any feature exceeding `PSI > 0.20`.
- **Quarterly fairness & threshold review:** Audit per-city selection ratios, equal-opportunity differences, and the INR 15 vs. INR 120 cancellation cost trade-off across payment modes.
