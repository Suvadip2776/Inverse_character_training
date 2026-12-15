"""Fit Method 1 on a train split and report held-out fidelity, identifiability and uncertainty."""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np

from ict.metrics import evaluate
from ict.mixture import fit_mixture, fit_single_best, identifiability, smooth_probabilities
from ict.uncertainty import bootstrap_target, reference_noise


def split_indices(T: int, holdout: float, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Random probe split, fixed before any fitting. holdout=0 uses every probe for training."""
    if not 0 <= holdout < 1:
        raise ValueError("holdout must be in [0, 1)")
    perm = np.random.default_rng(seed).permutation(T)
    n_test = int(round(holdout * T))
    return np.sort(perm[n_test:]), np.sort(perm[:n_test])


def fit_and_report(
    k_ref: np.ndarray,
    n_ref: np.ndarray,
    k: np.ndarray,
    n: np.ndarray,
    constitution_ids: Sequence[str],
    *,
    probe_ids: Sequence[str] | None = None,
    alpha: float = 0.5,
    holdout: float = 0.2,
    seed: int = 0,
    n_bootstrap: int = 200,
    tol: float = 1e-8,
    level: float = 0.9,
) -> dict[str, Any]:
    """Run Method 1 end to end.

    k_ref, n_ref: executor counts (T, N). k, n: target counts (T,).
    Probes without any valid target answer are dropped.
    """
    k_ref, n_ref = np.asarray(k_ref), np.asarray(n_ref)
    k, n = np.asarray(k), np.asarray(n)
    keep = n > 0
    if probe_ids is not None:
        probe_ids = [p for p, m in zip(probe_ids, keep) if m]
    k_ref, n_ref, k, n = k_ref[keep], n_ref[keep], k[keep], n[keep]
    T, N = k_ref.shape
    if T == 0:
        raise ValueError("No probe has a valid target answer")

    Q = smooth_probabilities(k_ref, n_ref, alpha)
    tr, te = split_indices(T, holdout, seed)

    mix = fit_mixture(Q[tr], k[tr], n[tr], tol=tol)
    best_i, vertex_losses = fit_single_best(Q[tr], k[tr], n[tr])
    w_single = np.eye(N)[best_i]
    w_uniform = np.full(N, 1.0 / N)
    models = {"mixture": mix.w, "single_best": w_single, "uniform": w_uniform}

    def scores(idx: np.ndarray) -> dict[str, dict[str, float]] | None:
        if len(idx) == 0:
            return None
        return {name: evaluate(Q[idx] @ w, k[idx], n[idx]) for name, w in models.items()}

    ident = identifiability(Q[tr])
    boot = bootstrap_target(Q[tr], k[tr], n[tr], B=n_bootstrap, seed=seed, tol=max(tol, 1e-7)).summary(level)
    refn = reference_noise(k_ref[tr], n_ref[tr], k[tr], n[tr], alpha=alpha, B=n_bootstrap, seed=seed,
                           tol=max(tol, 1e-7)).summary(level)

    order = np.argsort(-mix.w)
    weights = [
        {
            "constitution": constitution_ids[i],
            "w": float(mix.w[i]),
            "bootstrap_ci": [float(boot["lo"][i]), float(boot["hi"][i])],
            "bootstrap_p_top": float(boot["p_top"][i]),
            "ref_noise_ci": [float(refn["lo"][i]), float(refn["hi"][i])],
            "single_vertex_nll": float(vertex_losses[i]),
        }
        for i in order
    ]
    return {
        "method": "mixture_of_constitution_conditioned_behaviours (Section 3.1)",
        "n_probes": {"train": int(len(tr)), "test": int(len(te))},
        "n_target_obs": {"train": int(n[tr].sum()), "test": int(n[te].sum())},
        "smoothing_alpha": alpha,
        "fit": {
            "nll": mix.nll,
            "mean_nll": mix.nll / float(n[tr].sum()),
            "converged": mix.converged,
            "kkt_gap": mix.kkt_gap,
            "iterations": mix.n_iter,
        },
        "single_best": constitution_ids[best_i],
        "weights": weights,
        "identifiability": {
            "injective": ident.injective,
            "sigma_min": ident.sigma_min,
            "condition": ident.condition,
        },
        "train_metrics": scores(tr),
        "test_metrics": scores(te),
        "ci_level": level,
        "test_probe_ids": [probe_ids[i] for i in te] if probe_ids is not None else None,
    }
