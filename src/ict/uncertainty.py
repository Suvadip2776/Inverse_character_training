"""Uncertainty for the fitted weights.

Two sources, assessed separately (Section 3.1: "Reference-query noise must
still be propagated or assessed by sensitivity analysis"):

* target sampling: bootstrap over target probes;
* reference-query noise: redraw each q_i(x) from its Beta posterior given the
  executor counts, then refit.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ict.mixture import fit_mixture


@dataclass
class WeightDistribution:
    samples: np.ndarray  # (B, N)

    def summary(self, level: float = 0.9) -> dict[str, np.ndarray]:
        lo, hi = (1 - level) / 2, 1 - (1 - level) / 2
        return {
            "mean": self.samples.mean(axis=0),
            "std": self.samples.std(axis=0, ddof=1) if len(self.samples) > 1 else np.zeros(self.samples.shape[1]),
            "lo": np.quantile(self.samples, lo, axis=0),
            "hi": np.quantile(self.samples, hi, axis=0),
            # Fraction of resamples in which each candidate is the largest weight.
            "p_top": np.bincount(self.samples.argmax(axis=1), minlength=self.samples.shape[1]) / len(self.samples),
        }


def bootstrap_target(
    Q: np.ndarray, k: np.ndarray, n: np.ndarray, *, B: int = 200, seed: int = 0, tol: float = 1e-7
) -> WeightDistribution:
    """Resample probes with replacement and refit (Q held fixed)."""
    rng = np.random.default_rng(seed)
    T = Q.shape[0]
    out = []
    for _ in range(B):
        idx = rng.integers(0, T, size=T)
        out.append(fit_mixture(Q[idx], k[idx], n[idx], tol=tol).w)
    return WeightDistribution(np.array(out))


def reference_noise(
    k_ref: np.ndarray,
    n_ref: np.ndarray,
    k: np.ndarray,
    n: np.ndarray,
    *,
    alpha: float = 0.5,
    B: int = 200,
    seed: int = 0,
    tol: float = 1e-7,
) -> WeightDistribution:
    """Redraw Q[t, i] ~ Beta(k_ref + alpha, n_ref - k_ref + alpha) and refit (target data held fixed).

    k_ref, n_ref: executor counts with shape (T, N).
    """
    rng = np.random.default_rng(seed)
    a = np.asarray(k_ref, float) + alpha
    b = np.asarray(n_ref, float) - np.asarray(k_ref, float) + alpha
    out = []
    for _ in range(B):
        Qs = np.clip(rng.beta(a, b), 1e-6, 1 - 1e-6)
        out.append(fit_mixture(Qs, k, n, tol=tol).w)
    return WeightDistribution(np.array(out))
