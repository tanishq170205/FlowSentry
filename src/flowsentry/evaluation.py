from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, f1_score, precision_recall_curve


def threshold_at_precision(labels: np.ndarray, scores: np.ndarray, target: float = 0.9) -> float:
    precision, _, thresholds = precision_recall_curve(labels, scores)
    candidates = thresholds[precision[:-1] >= target]
    return float(candidates[0]) if len(candidates) else 1.0


def precision_at_k(labels: np.ndarray, scores: np.ndarray, k: int) -> float:
    if len(labels) == 0:
        return 0.0
    indices = np.argsort(scores)[::-1][: min(k, len(labels))]
    return float(np.mean(labels[indices]))


def classification_metrics(labels: np.ndarray, scores: np.ndarray, threshold: float = 0.5) -> dict[str, float]:
    return {
        "pr_auc": float(average_precision_score(labels, scores)),
        "f1": float(f1_score(labels, scores >= threshold, zero_division=0)),
        "precision_at_100": precision_at_k(labels, scores, 100),
        "precision_at_500": precision_at_k(labels, scores, 500),
    }


def temporal_degradation(frame: pd.DataFrame, score_columns: list[str]) -> pd.DataFrame:
    records = []
    for timestep, group in frame.groupby("timestep", sort=True):
        if group["label"].nunique() < 2:
            continue
        for model in score_columns:
            records.append({"timestep": int(timestep), "strategy": model, "pr_auc": float(average_precision_score(group["label"], group[model]))})
    return pd.DataFrame(records)


def latency_percentiles(samples_ms: list[float]) -> dict[str, float]:
    values = np.asarray(samples_ms)
    return {f"p{p}_ms": float(np.percentile(values, p)) for p in (50, 95, 99)}

