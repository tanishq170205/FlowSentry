from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class FeatureDriftResult:
    drift_share: float
    drifted_features: list[str]
    scores: dict[str, float]
    drifted: bool


def _psi(reference: pd.Series, current: pd.Series, bins: int = 10) -> float:
    reference = pd.to_numeric(reference, errors="coerce").dropna().to_numpy()
    current = pd.to_numeric(current, errors="coerce").dropna().to_numpy()
    if not len(reference) or not len(current):
        return 0.0
    edges = np.unique(np.quantile(reference, np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:
        return 0.0
    expected = np.histogram(reference, bins=edges)[0] / len(reference)
    actual = np.histogram(np.clip(current, edges[0], edges[-1]), bins=edges)[0] / len(current)
    expected, actual = np.maximum(expected, 1e-6), np.maximum(actual, 1e-6)
    return float(np.sum((actual - expected) * np.log(actual / expected)))


def feature_drift(reference: pd.DataFrame, current: pd.DataFrame, threshold: float = 0.2) -> FeatureDriftResult:
    common = [column for column in reference.select_dtypes(include="number") if column in current]
    scores = {column: _psi(reference[column], current[column]) for column in common}
    drifted = [column for column, score in scores.items() if score > threshold]
    share = len(drifted) / max(len(common), 1)
    result = FeatureDriftResult(share, drifted, scores, share >= 0.3)
    try:
        from evidently import Report
        from evidently.presets import DataDriftPreset
        report = Report([DataDriftPreset()])
        report.run(reference_data=reference[common], current_data=current[common])
    except (ImportError, AttributeError, TypeError):
        pass
    return result
