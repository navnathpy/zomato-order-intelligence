# Part B, Stage 3 — Neural-Network Challenger (PyTorch)

## 1. Architecture & Dual Parameter Count Verification (Task 17)

- **Class:** `CancelMLP(nn.Module)` taking dense preprocessed Stage 2 features (`in_features = 31`, fitted strictly on the 80% stratified inner training split).
- **Layers:**
  1. `Linear(31 -> 64)` -> `BatchNorm1d(64)` -> `ReLU`
  2. `Linear(64 -> 32)` -> `BatchNorm1d(32)` -> `ReLU`
  3. `Linear(32 -> 1)` (raw logit output; no BatchNorm and no ReLU)
- **Initialisation:** All linear layers initialised with He / Kaiming normal initialisation (`nn.init.kaiming_normal_(weight, nonlinearity="relu")`) and zero biases.

### Parameter Count Verification

| Component | Formula | Count |
| --- | --- | --- |
| `fc1` (`Linear(31, 64)`) | `31 * 64 + 64` | `2048` |
| `bn1` (`BatchNorm1d(64)`) | `2 * 64` (scale + shift) | `128` |
| `fc2` (`Linear(64, 32)`) | `64 * 32 + 32` | `2080` |
| `bn2` (`BatchNorm1d(32)`) | `2 * 32` (scale + shift) | `64` |
| `out` (`Linear(32, 1)`) | `32 * 1 + 1` | `33` |
| **Total (Analytical Formula)** | Sum of above | **`4353`** |
| **Total (`sum(p.numel() for p in model.parameters())`)** | PyTorch parameter count | **`4353`** |

- **Assertion:** `formula_params == pytorch_params` (`4353 == 4353`) **passed**.

---

## 2. Loss, Optimiser, Scheduler & Training Loop (Tasks 18–20)

- **Loss:** `nn.BCEWithLogitsLoss(pos_weight=14.2774)` (negative-to-positive ratio of the 80% inner training split).
- **Optimiser:** `Adam(lr=0.01)` with mini-batch `DataLoader(batch_size=256, shuffle=True)`.
- **Five-step batch loop:** `optimizer.zero_grad()` -> forward pass -> loss -> `loss.backward()` -> `optimizer.step()`. Validation runs under `model.eval()` and `torch.no_grad()`.
- **Scheduler & early stopping:** `ReduceLROnPlateau(mode="max", factor=0.5, patience=3)` monitored on validation PR-AUC; early stopping patience = `8`, epoch cap = `60`.
- **Outcome:** Early stopping triggered at **epoch 10** (patience = 8; best validation PR-AUC `0.3015` at **epoch 2**).

### Training History (Per Epoch)

| Epoch | Train Loss | Val PR-AUC | Learning Rate |
| --- | --- | --- | --- |
| 1 | 1.1844 | 0.2589 | 0.010000 |
| 2 | 1.0409 | 0.3015 | 0.010000 |
| 3 | 0.99 | 0.2707 | 0.010000 |
| 4 | 0.9757 | 0.3003 | 0.010000 |
| 5 | 0.9165 | 0.2665 | 0.010000 |
| 6 | 0.8859 | 0.244 | 0.010000 |
| 7 | 0.8094 | 0.2528 | 0.005000 |
| 8 | 0.7482 | 0.2542 | 0.005000 |
| 9 | 0.7147 | 0.2218 | 0.005000 |
| 10 | 0.6698 | 0.2233 | 0.005000 |

### Checkpoint Save & Reload Verification

- **Saved weights:** `models/cancel_mlp.pt` (`0.0228 MB`, limit `< 25 MB`).
- **Reload parity assertion:** Reloaded `state_dict()` into a freshly constructed `CancelMLP(31)` and verified validation logits match within `1e-6` (`max_abs_diff = 0.00e+00`, **passed**).

---

## 3. Head-to-Head Test Set Comparison & Serving Recommendation (Task 21)

The MLP decision threshold (`0.66`) was selected strictly on validation-set probabilities by minimising expected cost (`INR 120` FN / `INR 15` FP per 1,000 orders; validation cost = `INR 5109.72`/1,000) and applied once to `data/test.csv`. The Stage 2 champion uses its saved `models/cancel_threshold.json` threshold (`0.61`).

| Model | Threshold (Train/Val) | Test PR-AUC | Test Recall | Test Precision | Test Cost (INR / 1,000) |
| --- | --- | --- | --- | --- | --- |
| Stage 2 Champion: (e) XGBoost (scale_pos_weight) | 0.61 | 0.3443 | 0.5541 | 0.2283 | 5355.35 |
| Stage 3 Challenger: PyTorch CancelMLP | 0.66 | 0.313 | 0.5096 | 0.2623 | 5273.83 |

### Serving Recommendation (83 words)

We recommend serving the **Stage 2 champion ((e) XGBoost (scale_pos_weight))** in production. Both models perform closely on the held-out test set—Stage 2 achieves PR-AUC `0.3443`, recall `0.5541`, precision `0.2283`, and operating cost `INR 5355.35` per 1,000 orders, compared with the PyTorch MLP's PR-AUC `0.3130`, recall `0.5096`, precision `0.2623`, and cost `INR 5273.83` per 1,000 orders. On tabular data of this size, the MLP does not produce a meaningful lift that justifies losing direct interpretability, adding PyTorch serving overhead, and complicating debugging and monitoring.
