"""Predictive-fidelity metrics on count data (Section 5: log loss, Brier, accuracy, calibration).

Every metric is averaged per observation: a probe queried n_t times with
k_t choices of ``a`` contributes n_t Bernoulli observations.
"""

from __future__ import annotations

import numpy as np

_EPS = 1e-12


def evaluate(p: np.ndarray, k: np.ndarray, n: np.ndarray, n_bins: int = 10) -> dict[str, float]:
    p = np.clip(np.asarray(p, dtype=float), _EPS, 1 - _EPS)
    k = np.asarray(k, dtype=float)
    n = np.asarray(n, dtype=float)
    S = n.sum()
    if S <= 0:
        raise ValueError("No observations")
    log_loss = -(k * np.log(p) + (n - k) * np.log1p(-p)).sum() / S
    brier = (k * (1 - p) ** 2 + (n - k) * p**2).sum() / S
    # Predict a when p > 0.5, b when p < 0.5, half credit at exactly 0.5.
    correct = np.where(p > 0.5, k, np.where(p < 0.5, n - k, 0.5 * n))
    accuracy = correct.sum() / S
    return {
        "log_loss": float(log_loss),
        "brier": float(brier),
        "accuracy": float(accuracy),
        "ece": expected_calibration_error(p, k, n, n_bins),
        "n_obs": float(S),
        "n_probes": float((n > 0).sum()),
    }


def expected_calibration_error(p: np.ndarray, k: np.ndarray, n: np.ndarray, n_bins: int = 10) -> float:
    """Observation-weighted ECE with equal-width bins on predicted Pr(a)."""
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    idx = np.clip(np.digitize(p, edges[1:-1]), 0, n_bins - 1)
    S = n.sum()
    ece = 0.0
    for b in range(n_bins):
        m = idx == b
        nb = n[m].sum()
        if nb == 0:
            continue
        ece += nb / S * abs((n[m] * p[m]).sum() / nb - k[m].sum() / nb)
    return float(ece)
