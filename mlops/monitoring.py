"""Structured JSONL prediction logging and in-memory operational metrics."""

from __future__ import annotations

import json
import threading
from collections import deque
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

ROOT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_LOG_PATH = ROOT_DIR / "logs" / "predictions.jsonl"


class PredictionMonitor:
    """Thread-safe counter, sliding-window gauge, latency tracker, and JSONL logger."""

    def __init__(self, log_path: Path | str = DEFAULT_LOG_PATH, window_size: int = 100) -> None:
        self.log_path = Path(log_path)
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self.total_predictions: int = 0
        self.total_errors: int = 0
        self.recent_cancel_flags: deque[int] = deque(maxlen=window_size)
        self.latencies_ms: list[float] = []

    def reset(self, clear_file: bool = False) -> None:
        with self._lock:
            self.total_predictions = 0
            self.total_errors = 0
            self.recent_cancel_flags.clear()
            self.latencies_ms.clear()
            if clear_file and self.log_path.exists():
                self.log_path.write_text("", encoding="utf-8")

    def record_error(self) -> None:
        with self._lock:
            self.total_errors += 1

    def record_prediction(
        self,
        endpoint: str,
        model_version: str,
        prediction: Any,
        confidence: float,
        latency_ms: float,
        cancel_flag: int | None = None,
    ) -> dict[str, Any]:
        """Append one structured JSON log line (never storing raw inputs or PII)."""
        entry = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "model_version": str(model_version),
            "endpoint": str(endpoint),
            "prediction": prediction,
            "confidence": round(float(confidence), 6),
            "latency_ms": round(float(latency_ms), 4),
        }
        line = json.dumps(entry, separators=(",", ":"))
        with self._lock:
            self.total_predictions += 1
            self.latencies_ms.append(float(latency_ms))
            if cancel_flag is not None:
                self.recent_cancel_flags.append(int(cancel_flag))
            with open(self.log_path, "a", encoding="utf-8") as f:
                f.write(line + "\n")
        return entry

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            flag_rate = (
                float(sum(self.recent_cancel_flags) / len(self.recent_cancel_flags))
                if self.recent_cancel_flags
                else 0.0
            )
            if self.latencies_ms:
                arr = np.asarray(self.latencies_ms, dtype=float)
                p50 = float(np.percentile(arr, 50))
                p95 = float(np.percentile(arr, 95))
                p99 = float(np.percentile(arr, 99))
                mean_lat = float(arr.mean())
            else:
                p50 = p95 = p99 = mean_lat = 0.0

            return {
                "counters": {
                    "total_predictions": self.total_predictions,
                    "total_errors": self.total_errors,
                },
                "gauges": {
                    "recent_cancel_flag_rate_last_100": round(flag_rate, 4),
                    "recent_cancel_window_count": len(self.recent_cancel_flags),
                },
                "latency_ms": {
                    "count": len(self.latencies_ms),
                    "mean": round(mean_lat, 4),
                    "p50": round(p50, 4),
                    "p95": round(p95, 4),
                    "p99": round(p99, 4),
                },
            }


monitor = PredictionMonitor()