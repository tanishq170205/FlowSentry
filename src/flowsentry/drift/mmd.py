from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class MMDResult:
    score: float
    threshold: float
    drifted: bool
    gamma: float
    reference_samples: int
    current_samples: int


def _pairwise_sq_distances(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    return np.maximum((left * left).sum(1)[:, None] + (right * right).sum(1)[None, :] - 2 * left @ right.T, 0.0)


def maximum_mean_discrepancy(
    reference: np.ndarray, current: np.ndarray, threshold: float = 0.08,
    gamma: float | None = None,
) -> MMDResult:
    reference, current = np.asarray(reference, dtype=float), np.asarray(current, dtype=float)
    if reference.ndim != 2 or current.ndim != 2 or reference.shape[1] != current.shape[1]:
        raise ValueError("reference and current must be 2D matrices with equal feature dimensions")
    if len(reference) < 2 or len(current) < 2:
        raise ValueError("MMD requires at least two samples per window")
    if gamma is None:
        sample = np.vstack([reference[:500], current[:500]])
        distances = _pairwise_sq_distances(sample, sample)
        positive = distances[distances > 0]
        gamma = 1.0 / max(float(np.median(positive)), 1e-12)
    kxx = np.exp(-gamma * _pairwise_sq_distances(reference, reference))
    kyy = np.exp(-gamma * _pairwise_sq_distances(current, current))
    kxy = np.exp(-gamma * _pairwise_sq_distances(reference, current))
    np.fill_diagonal(kxx, 0.0)
    np.fill_diagonal(kyy, 0.0)
    score = float(
        kxx.sum() / (len(reference) * (len(reference) - 1))
        + kyy.sum() / (len(current) * (len(current) - 1))
        - 2 * kxy.mean()
    )
    score = max(score, 0.0)
    return MMDResult(score, threshold, score > threshold, float(gamma), len(reference), len(current))

