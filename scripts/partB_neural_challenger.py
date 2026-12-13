"""Part B Stage 3 — PyTorch Neural-Network Challenger for Cancellation Risk.

Run from repository root:
  PowerShell: $env:PYTHONPATH="."; python scripts/partB_neural_challenger.py
  Bash/macOS: PYTHONPATH=. python scripts/partB_neural_challenger.py
"""

from __future__ import annotations

import copy
import json
import random
import sys
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.features import (
    SEED,
    build_features,
    build_preprocessor,
    compute_restaurant_freq_counts,
)

warnings.filterwarnings("ignore", category=UserWarning, module="sklearn.preprocessing._encoders")

TARGET = "cancelled"
COST_FN_INR = 120.0
COST_FP_INR = 15.0
BATCH_SIZE = 256
MAX_EPOCHS = 60
PATIENCE = 8
INIT_LR = 1e-2


def set_all_seeds(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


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


def compute_cost_per_1000(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    _, fp, fn, _ = cm.ravel()
    return float((COST_FN_INR * fn + COST_FP_INR * fp) / len(y_true) * 1000.0)


class CancelMLP(nn.Module):
    """Two-hidden-layer MLP: Linear -> BatchNorm1d -> ReLU (64, 32) -> Linear(1)."""

    def __init__(self, in_features: int) -> None:
        super().__init__()
        self.fc1 = nn.Linear(in_features, 64)
        self.bn1 = nn.BatchNorm1d(64)
        self.act1 = nn.ReLU()

        self.fc2 = nn.Linear(64, 32)
        self.bn2 = nn.BatchNorm1d(32)
        self.act2 = nn.ReLU()

        # Output linear layer: NO BatchNorm and NO ReLU
        self.out = nn.Linear(32, 1)

        self._init_weights()

    def _init_weights(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.kaiming_normal_(module.weight, nonlinearity="relu")
                nn.init.zeros_(module.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.act1(self.bn1(self.fc1(x)))
        x = self.act2(self.bn2(self.fc2(x)))
        return self.out(x).squeeze(-1)


def count_params_by_formula(in_features: int) -> tuple[int, dict[str, int]]:
    """Compute exact trainable parameter count analytically."""
    fc1_params = in_features * 64 + 64
    bn1_params = 2 * 64  # gamma (scale) + beta (shift)
    fc2_params = 64 * 32 + 32
    bn2_params = 2 * 32  # gamma (scale) + beta (shift)
    out_params = 32 * 1 + 1
    total = fc1_params + bn1_params + fc2_params + bn2_params + out_params
    breakdown = {
        "fc1": fc1_params,
        "bn1": bn1_params,
        "fc2": fc2_params,
        "bn2": bn2_params,
        "out": out_params,
        "total": total,
    }
    return total, breakdown


def predict_logits(model: nn.Module, X_tensor: torch.Tensor) -> np.ndarray:
    """Evaluate logits with gradient tracking disabled."""
    model.eval()
    with torch.no_grad():
        logits = model(X_tensor).cpu().numpy()
    return logits


def main() -> None:
    set_all_seeds(SEED)

    train_df = pd.read_csv("data/train.csv")
    test_df = pd.read_csv("data/test.csv")
    y_train_all = train_df[TARGET].astype(int).to_numpy()
    y_test = test_df[TARGET].astype(int).to_numpy()

    # Task 19: Hold out 20% of the training set as a stratified validation set (seed 42)
    tr_df, val_df, y_tr, y_val = train_test_split(
        train_df,
        y_train_all,
        test_size=0.20,
        random_state=SEED,
        stratify=y_train_all,
    )
    tr_df = tr_df.reset_index(drop=True)
    val_df = val_df.reset_index(drop=True)

    # Same preprocessing design as Stage 2 (fitted strictly on 80% inner training split)
    freq_counts = compute_restaurant_freq_counts(tr_df)
    prep_pipe = Pipeline([
        ("features", FunctionTransformer(build_features, kw_args={"freq_counts": freq_counts})),
        ("preprocessor", build_preprocessor(linear_family=True)),
    ])
    X_tr_np = np.asarray(prep_pipe.fit_transform(tr_df), dtype=np.float32)
    X_val_np = np.asarray(prep_pipe.transform(val_df), dtype=np.float32)
    X_te_np = np.asarray(prep_pipe.transform(test_df), dtype=np.float32)
    in_features = int(X_tr_np.shape[1])

    # ------------------------------------------------------------------
    # Task 17: Model Architecture & Dual Parameter Count Assertion
    # ------------------------------------------------------------------
    model = CancelMLP(in_features=in_features)
    formula_params, breakdown = count_params_by_formula(in_features)
    pytorch_params = sum(p.numel() for p in model.parameters())
    assert formula_params == pytorch_params, (
        f"Parameter count mismatch: formula={formula_params} vs PyTorch={pytorch_params}"
    )
    print(
        f"Parameter count check passed: formula={formula_params} == PyTorch={pytorch_params} "
        f"(in_features={in_features})"
    )

    # ------------------------------------------------------------------
    # Task 18: Positive-Weighted BCEWithLogitsLoss & Adam Optimiser
    # ------------------------------------------------------------------
    pos_weight_val = float((y_tr == 0).sum() / (y_tr == 1).sum())
    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([pos_weight_val], dtype=torch.float32))
    optimizer = torch.optim.Adam(model.parameters(), lr=INIT_LR)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=3
    )

    # ------------------------------------------------------------------
    # Tasks 19 & 20: DataLoader, 5-Step Loop, LR Scheduler & Early Stopping
    # ------------------------------------------------------------------
    X_tr_t = torch.from_numpy(X_tr_np)
    y_tr_t = torch.from_numpy(y_tr.astype(np.float32))
    X_val_t = torch.from_numpy(X_val_np)
    X_te_t = torch.from_numpy(X_te_np)

    g = torch.Generator()
    g.manual_seed(SEED)
    train_loader = DataLoader(
        TensorDataset(X_tr_t, y_tr_t),
        batch_size=BATCH_SIZE,
        shuffle=True,
        generator=g,
    )

    best_val_pr_auc = -1.0
    best_epoch = 0
    best_state = copy.deepcopy(model.state_dict())
    no_improve_epochs = 0
    stopped_early_at: int | None = None
    epoch_rows = []

    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()
        running_loss = 0.0
        n_samples = 0

        for xb, yb in train_loader:
            # Five required steps per batch in order:
            optimizer.zero_grad()          # 1. Zero gradients
            logits = model(xb)             # 2. Forward pass
            loss = criterion(logits, yb)   # 3. Compute loss
            loss.backward()                # 4. Backward pass
            optimizer.step()               # 5. Optimiser step

            running_loss += float(loss.item()) * len(xb)
            n_samples += len(xb)

        train_loss = running_loss / n_samples
        current_lr = float(optimizer.param_groups[0]["lr"])

        # Evaluate on validation set with gradient tracking disabled
        val_logits = predict_logits(model, X_val_t)
        val_probs = 1.0 / (1.0 + np.exp(-val_logits))
        val_pr_auc = float(average_precision_score(y_val, val_probs))

        epoch_rows.append({
            "Epoch": epoch,
            "Train Loss": round(train_loss, 4),
            "Val PR-AUC": round(val_pr_auc, 4),
            "Learning Rate": f"{current_lr:.6f}",
        })

        scheduler.step(val_pr_auc)

        if val_pr_auc > best_val_pr_auc + 1e-6:
            best_val_pr_auc = val_pr_auc
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            no_improve_epochs = 0
        else:
            no_improve_epochs += 1
            if no_improve_epochs >= PATIENCE:
                stopped_early_at = epoch
                break

    # Restore best weights & save checkpoint
    model.load_state_dict(best_state)
    Path("models").mkdir(parents=True, exist_ok=True)
    ckpt_path = Path("models/cancel_mlp.pt")
    torch.save(model.state_dict(), ckpt_path)
    ckpt_size_mb = ckpt_path.stat().st_size / (1024 * 1024)
    assert ckpt_size_mb < 25.0, f"Checkpoint exceeds 25 MB: {ckpt_size_mb:.2f} MB"

    # Reload into a freshly constructed model & assert validation logits match within 1e-6
    best_val_logits = predict_logits(model, X_val_t)
    reloaded_model = CancelMLP(in_features=in_features)
    reloaded_model.load_state_dict(torch.load(ckpt_path, weights_only=True))
    reloaded_val_logits = predict_logits(reloaded_model, X_val_t)
    max_reload_diff = float(np.max(np.abs(best_val_logits - reloaded_val_logits)))
    assert max_reload_diff < 1e-6, f"Reload logit mismatch: {max_reload_diff}"
    print(
        f"Training finished | Best epoch={best_epoch} (Val PR-AUC={best_val_pr_auc:.4f}) "
        f"| Early stop epoch={stopped_early_at} | Reload max diff={max_reload_diff:.2e} (< 1e-6 passed)"
    )

    # ------------------------------------------------------------------
    # Task 21: Cost-Optimal Threshold on Validation Set & Head-to-Head Test Comparison
    # ------------------------------------------------------------------
    best_val_probs = 1.0 / (1.0 + np.exp(-best_val_logits))
    thresholds = np.round(np.arange(0.05, 0.951, 0.01), 2)
    mlp_thresh = 0.50
    mlp_val_best_cost = float("inf")
    for t in thresholds:
        c = compute_cost_per_1000(y_val, (best_val_probs >= t).astype(int))
        if c < mlp_val_best_cost:
            mlp_val_best_cost = c
            mlp_thresh = float(t)

    # Evaluate MLP once on held-out test set using validation-chosen threshold
    mlp_test_logits = predict_logits(reloaded_model, X_te_t)
    mlp_test_probs = 1.0 / (1.0 + np.exp(-mlp_test_logits))
    mlp_test_preds = (mlp_test_probs >= mlp_thresh).astype(int)
    mlp_test_pr_auc = float(average_precision_score(y_test, mlp_test_probs))
    mlp_test_rec = float(recall_score(y_test, mlp_test_preds, zero_division=0))
    mlp_test_prec = float(precision_score(y_test, mlp_test_preds, zero_division=0))
    mlp_test_cost = compute_cost_per_1000(y_test, mlp_test_preds)

    # Load Stage 2 champion pipeline and saved threshold for exact same test set comparison
    s2_pipe = joblib.load("models/cancel_pipeline.joblib")
    s2_meta = json.loads(Path("models/cancel_threshold.json").read_text(encoding="utf-8"))
    s2_thresh = float(s2_meta["threshold"])
    s2_name = str(s2_meta.get("model", "Stage 2 Champion"))

    s2_test_probs = s2_pipe.predict_proba(test_df)[:, 1]
    s2_test_preds = (s2_test_probs >= s2_thresh).astype(int)
    s2_test_pr_auc = float(average_precision_score(y_test, s2_test_probs))
    s2_test_rec = float(recall_score(y_test, s2_test_preds, zero_division=0))
    s2_test_prec = float(precision_score(y_test, s2_test_preds, zero_division=0))
    s2_test_cost = compute_cost_per_1000(y_test, s2_test_preds)

    compare_df = pd.DataFrame([
        {
            "Model": f"Stage 2 Champion: {s2_name}",
            "Threshold (Train/Val)": f"{s2_thresh:.2f}",
            "Test PR-AUC": round(s2_test_pr_auc, 4),
            "Test Recall": round(s2_test_rec, 4),
            "Test Precision": round(s2_test_prec, 4),
            "Test Cost (INR / 1,000)": round(s2_test_cost, 2),
        },
        {
            "Model": "Stage 3 Challenger: PyTorch CancelMLP",
            "Threshold (Train/Val)": f"{mlp_thresh:.2f}",
            "Test PR-AUC": round(mlp_test_pr_auc, 4),
            "Test Recall": round(mlp_test_rec, 4),
            "Test Precision": round(mlp_test_prec, 4),
            "Test Cost (INR / 1,000)": round(mlp_test_cost, 2),
        },
    ])

    # Recommendation (strictly <= 150 words, justified directly by test metrics)
    if s2_test_cost <= mlp_test_cost and s2_test_pr_auc >= mlp_test_pr_auc - 0.01:
        rec_text = (
            f"We recommend serving the **Stage 2 champion ({s2_name})** rather than the PyTorch MLP. "
            f"On the held-out test set, the Stage 2 model delivers stronger or equivalent ranking accuracy "
            f"(PR-AUC `{s2_test_pr_auc:.4f}` vs `{mlp_test_pr_auc:.4f}`) and lower operating cost "
            f"(`INR {s2_test_cost:.2f}` vs `INR {mlp_test_cost:.2f}` per 1,000 orders; recall `{s2_test_rec:.4f}`, "
            f"precision `{s2_test_prec:.4f}` vs MLP recall `{mlp_test_rec:.4f}`, precision `{mlp_test_prec:.4f}`). "
            f"Beyond cost and accuracy, the Stage 2 scikit-learn pipeline is far simpler to interpret for operations "
            f"teams (direct coefficients or exact TreeSHAP explanations), ships as a tiny single-file artefact "
            f"without PyTorch runtime overhead, and maintains strict training-serving parity inside FastAPI."
        )
    elif mlp_test_cost < s2_test_cost and mlp_test_pr_auc > s2_test_pr_auc + 0.015:
        rec_text = (
            f"Although the PyTorch MLP edges ahead on test PR-AUC (`{mlp_test_pr_auc:.4f}` vs `{s2_test_pr_auc:.4f}`) "
            f"and test operating cost (`INR {mlp_test_cost:.2f}` vs `INR {s2_test_cost:.2f}` per 1,000 orders), "
            f"the gain is modest relative to the added complexity. For Part E production serving, we recommend "
            f"retaining the **Stage 2 champion ({s2_name})** as the primary served model while keeping the MLP as "
            f"a shadow challenger, because the Stage 2 pipeline provides transparent feature attributions for "
            f"operations audits, requires no PyTorch inference dependency, and keeps latency and maintenance costs low."
        )
    else:
        rec_text = (
            f"We recommend serving the **Stage 2 champion ({s2_name})** in production. Both models perform "
            f"closely on the held-out test set—Stage 2 achieves PR-AUC `{s2_test_pr_auc:.4f}`, recall `{s2_test_rec:.4f}`, "
            f"precision `{s2_test_prec:.4f}`, and operating cost `INR {s2_test_cost:.2f}` per 1,000 orders, "
            f"compared with the PyTorch MLP's PR-AUC `{mlp_test_pr_auc:.4f}`, recall `{mlp_test_rec:.4f}`, "
            f"precision `{mlp_test_prec:.4f}`, and cost `INR {mlp_test_cost:.2f}` per 1,000 orders. "
            f"On tabular data of this size, the MLP does not produce a meaningful lift that justifies losing "
            f"direct interpretability, adding PyTorch serving overhead, and complicating debugging and monitoring."
        )

    rec_word_count = len(rec_text.split())
    assert rec_word_count <= 150, f"Recommendation exceeds 150 words: {rec_word_count}"

    early_stop_note = (
        f"Early stopping triggered at **epoch {stopped_early_at}** (patience = {PATIENCE}; best validation PR-AUC `{best_val_pr_auc:.4f}` at **epoch {best_epoch}**)."
        if stopped_early_at is not None
        else f"Ran full {MAX_EPOCHS} epochs (best validation PR-AUC `{best_val_pr_auc:.4f}` at **epoch {best_epoch}**)."
    )

    report_md = rf"""# Part B, Stage 3 — Neural-Network Challenger (PyTorch)

## 1. Architecture & Dual Parameter Count Verification (Task 17)

- **Class:** `CancelMLP(nn.Module)` taking dense preprocessed Stage 2 features (`in_features = {in_features}`, fitted strictly on the 80% stratified inner training split).
- **Layers:**
  1. `Linear({in_features} -> 64)` -> `BatchNorm1d(64)` -> `ReLU`
  2. `Linear(64 -> 32)` -> `BatchNorm1d(32)` -> `ReLU`
  3. `Linear(32 -> 1)` (raw logit output; no BatchNorm and no ReLU)
- **Initialisation:** All linear layers initialised with He / Kaiming normal initialisation (`nn.init.kaiming_normal_(weight, nonlinearity="relu")`) and zero biases.

### Parameter Count Verification

| Component | Formula | Count |
| --- | --- | --- |
| `fc1` (`Linear({in_features}, 64)`) | `{in_features} * 64 + 64` | `{breakdown['fc1']}` |
| `bn1` (`BatchNorm1d(64)`) | `2 * 64` (scale + shift) | `{breakdown['bn1']}` |
| `fc2` (`Linear(64, 32)`) | `64 * 32 + 32` | `{breakdown['fc2']}` |
| `bn2` (`BatchNorm1d(32)`) | `2 * 32` (scale + shift) | `{breakdown['bn2']}` |
| `out` (`Linear(32, 1)`) | `32 * 1 + 1` | `{breakdown['out']}` |
| **Total (Analytical Formula)** | Sum of above | **`{formula_params}`** |
| **Total (`sum(p.numel() for p in model.parameters())`)** | PyTorch parameter count | **`{pytorch_params}`** |

- **Assertion:** `formula_params == pytorch_params` (`{formula_params} == {pytorch_params}`) **passed**.

---

## 2. Loss, Optimiser, Scheduler & Training Loop (Tasks 18–20)

- **Loss:** `nn.BCEWithLogitsLoss(pos_weight={pos_weight_val:.4f})` (negative-to-positive ratio of the 80% inner training split).
- **Optimiser:** `Adam(lr={INIT_LR})` with mini-batch `DataLoader(batch_size={BATCH_SIZE}, shuffle=True)`.
- **Five-step batch loop:** `optimizer.zero_grad()` -> forward pass -> loss -> `loss.backward()` -> `optimizer.step()`. Validation runs under `model.eval()` and `torch.no_grad()`.
- **Scheduler & early stopping:** `ReduceLROnPlateau(mode="max", factor=0.5, patience=3)` monitored on validation PR-AUC; early stopping patience = `{PATIENCE}`, epoch cap = `{MAX_EPOCHS}`.
- **Outcome:** {early_stop_note}

### Training History (Per Epoch)

{df_to_markdown(pd.DataFrame(epoch_rows))}

### Checkpoint Save & Reload Verification

- **Saved weights:** `models/cancel_mlp.pt` (`{ckpt_size_mb:.4f} MB`, limit `< 25 MB`).
- **Reload parity assertion:** Reloaded `state_dict()` into a freshly constructed `CancelMLP({in_features})` and verified validation logits match within `1e-6` (`max_abs_diff = {max_reload_diff:.2e}`, **passed**).

---

## 3. Head-to-Head Test Set Comparison & Serving Recommendation (Task 21)

The MLP decision threshold (`{mlp_thresh:.2f}`) was selected strictly on validation-set probabilities by minimising expected cost (`INR 120` FN / `INR 15` FP per 1,000 orders; validation cost = `INR {mlp_val_best_cost:.2f}`/1,000) and applied once to `data/test.csv`. The Stage 2 champion uses its saved `models/cancel_threshold.json` threshold (`{s2_thresh:.2f}`).

{df_to_markdown(compare_df)}

### Serving Recommendation ({rec_word_count} words)

{rec_text}
"""

    Path("reports/partB_neural_challenger.md").write_text(report_md, encoding="utf-8")

    print("\n--- Stage 3 Complete ---")
    print(f"Stage 2 Champion ({s2_name}) @ t={s2_thresh:.2f} -> Test PR-AUC={s2_test_pr_auc:.4f}, "
          f"Recall={s2_test_rec:.4f}, Precision={s2_test_prec:.4f}, Cost=INR {s2_test_cost:.2f}/1k")
    print(f"Stage 3 CancelMLP @ t={mlp_thresh:.2f} -> Test PR-AUC={mlp_test_pr_auc:.4f}, "
          f"Recall={mlp_test_rec:.4f}, Precision={mlp_test_prec:.4f}, Cost=INR {mlp_test_cost:.2f}/1k")
    print(f"Saved models/cancel_mlp.pt ({ckpt_size_mb:.4f} MB) & reports/partB_neural_challenger.md")


if __name__ == "__main__":
    main()