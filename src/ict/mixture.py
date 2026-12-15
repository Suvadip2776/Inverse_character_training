"""Method 1 (Section 3.1): mixture of constitution-conditioned behaviours.

Notation follows the proposal. For probes x_1..x_T and candidates C_1..C_N,

    Q[t, i] = q_i(x_t) = Pr{J selects a over b | x_t, C_i}
    p_w(x_t) = (Q @ w)[t],         w in the simplex Delta^{N-1}.

Target observations are stored as counts: k[t] times the target chose ``a``
out of n[t] valid queries of probe t (n[t] = 1 for a single query). Equation (1)
then reads

    l_T(w) = -sum_t [ k_t log p_w(x_t) + (n_t - k_t) log(1 - p_w(x_t)) ],

which is convex in w for fixed Q.

The fit uses EM for a mixture with fixed components (equivalently, the
multiplicative update w_i <- w_i * G_i(w) / sum_t n_t). Each step keeps w on
the simplex, never increases l_T, and the stopping rule is the KKT gap of the
convex problem, so a converged fit is a certified global minimiser up to `tol`.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

_EPS = 1e-12


def smooth_probabilities(k: np.ndarray, n: np.ndarray, alpha: float = 0.5) -> np.ndarray:
    """Posterior-mean estimate (k + alpha) / (n + 2 alpha) under a Beta(alpha, alpha) prior.

    alpha = 0.5 (Jeffreys) keeps every estimate strictly inside (0, 1), which the
    log-likelihood needs. With n = 0 the estimate is 0.5.
    """
    k = np.asarray(k, dtype=float)
    n = np.asarray(n, dtype=float)
    if alpha <= 0:
        raise ValueError("alpha must be positive so estimates stay inside (0, 1)")
    return (k + alpha) / (n + 2.0 * alpha)


def _check(Q: np.ndarray, k: np.ndarray, n: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    Q = np.asarray(Q, dtype=float)
    k = np.asarray(k, dtype=float)
    n = np.asarray(n, dtype=float)
    if Q.ndim != 2:
        raise ValueError("Q must be a (T, N) matrix")
    if k.shape != (Q.shape[0],) or n.shape != (Q.shape[0],):
        raise ValueError("k and n must have shape (T,) matching Q's rows")
    if np.any(k < 0) or np.any(k > n):
        raise ValueError("Need 0 <= k <= n")
    if np.any(Q <= 0) or np.any(Q >= 1):
        raise ValueError("Q must lie strictly inside (0, 1); smooth it first")
    return Q, k, n


def mixture_nll(w: np.ndarray, Q: np.ndarray, k: np.ndarray, n: np.ndarray) -> float:
    """Equation (1): binary negative log-likelihood of the mixture p_w = Q w."""
    p = np.clip(np.asarray(Q) @ np.asarray(w), _EPS, 1 - _EPS)
    return float(-(k * np.log(p) + (n - k) * np.log1p(-p)).sum())


def _scaled_neg_grad(w: np.ndarray, Q: np.ndarray, k: np.ndarray, n: np.ndarray) -> np.ndarray:
    """G_i(w) = sum_t [ k_t q_ti / p_t + (n_t - k_t)(1 - q_ti)/(1 - p_t) ] = -d l_T / d w_i."""
    p = np.clip(Q @ w, _EPS, 1 - _EPS)
    return (k / p) @ Q + ((n - k) / (1 - p)) @ (1 - Q)


@dataclass
class MixtureFit:
    w: np.ndarray            # fitted weights on the simplex, shape (N,)
    nll: float               # l_T(w_hat)
    n_iter: int
    converged: bool
    kkt_gap: float           # max_i G_i / sum(n) - 1; 0 at the exact optimum


def fit_mixture(
    Q: np.ndarray,
    k: np.ndarray,
    n: np.ndarray,
    *,
    w0: np.ndarray | None = None,
    tol: float = 1e-8,
    max_iter: int = 100_000,
) -> MixtureFit:
    """Solve equation (1): w_hat = argmin_{w in simplex} l_T(w).

    Optimality (KKT) for this problem: with S = sum_t n_t, G_i(w) <= S for every
    i, with equality wherever w_i > 0. We stop when max_i G_i / S - 1 < tol.
    The update w_i <- w_i G_i / S is EM and stays on the simplex. It cannot
    move a weight that is exactly zero, so w0 must be strictly positive.
    """
    Q, k, n = _check(Q, k, n)
    _, N = Q.shape
    S = n.sum()
    if S <= 0:
        raise ValueError("No target observations")
    w = np.full(N, 1.0 / N) if w0 is None else np.asarray(w0, dtype=float).copy()
    if w.shape != (N,) or np.any(w <= 0) or not np.isclose(w.sum(), 1.0):
        raise ValueError("w0 must be a strictly positive point on the simplex")

    gap = np.inf
    it = 0
    for it in range(1, max_iter + 1):
        G = _scaled_neg_grad(w, Q, k, n)
        gap = float(G.max() / S - 1.0)
        if gap < tol:
            break
        w = w * G / S
        w /= w.sum()  # guard against drift from rounding
    converged = gap < tol
    return MixtureFit(w=w, nll=mixture_nll(w, Q, k, n), n_iter=it, converged=converged, kkt_gap=gap)


def fit_single_best(Q: np.ndarray, k: np.ndarray, n: np.ndarray) -> tuple[int, np.ndarray]:
    """Baseline: i_hat = argmin_i l_T(u_i) over simplex vertices. Returns (i_hat, losses)."""
    Q, k, n = _check(Q, k, n)
    losses = -(k[:, None] * np.log(Q) + (n - k)[:, None] * np.log1p(-Q)).sum(axis=0)
    return int(np.argmin(losses)), losses


@dataclass
class IdentifiabilityReport:
    injective: bool          # equation (4) holds numerically
    sigma_min: float         # smallest singular value of Q restricted to {v : 1^T v = 0}
    sigma_max: float
    condition: float         # sigma_max / sigma_min on that subspace
    null_direction: np.ndarray | None  # a direction v (1^T v = 0) with Q v ~ 0, if not injective


def identifiability(Q: np.ndarray, rtol: float = 1e-9) -> IdentifiabilityReport:
    """Check equation (4): ker(Q) ∩ {v : 1^T v = 0} = {0}.

    Let B be an orthonormal basis of {v : 1^T v = 0} (N x (N-1)). The map
    w -> Q w is injective on the simplex exactly when Q B has full column rank.
    sigma_min(Q B) measures how far the probes are from losing identifiability:
    two weights that differ by d (with 1^T d = 0) give predictions that differ
    by at least sigma_min * ||d||_2. This is a population statement; with noisy
    choices a small sigma_min means poorly determined weights.
    """
    Q = np.asarray(Q, dtype=float)
    _, N = Q.shape
    if N == 1:
        return IdentifiabilityReport(True, np.inf, np.inf, 1.0, None)
    # Orthonormal basis of the complement of 1 via QR of [1 | I].
    M = np.concatenate([np.ones((N, 1)), np.eye(N)], axis=1)
    basis, _ = np.linalg.qr(M)
    B = basis[:, 1:N]
    _, s, Vt = np.linalg.svd(Q @ B, full_matrices=True)
    s_full = np.zeros(N - 1)
    s_full[: len(s)] = s
    smax = float(s_full.max())
    smin = float(s_full.min())
    injective = smin > rtol * max(smax, 1.0)
    null_dir = None if injective else B @ Vt[-1]
    cond = smax / smin if smin > 0 else np.inf
    return IdentifiabilityReport(injective, smin, smax, cond, null_dir)
