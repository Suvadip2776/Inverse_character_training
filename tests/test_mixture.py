import numpy as np
import pytest

from ict.mixture import fit_mixture, fit_single_best, identifiability, mixture_nll, smooth_probabilities
from ict.synthetic import make_problem, recovery_metrics


def simplex_grid(step: float = 0.01):
    m = int(round(1 / step))
    for a in range(m + 1):
        for b in range(m + 1 - a):
            yield np.array([a, b, m - a - b]) / m


def test_em_matches_grid_search_global_minimum():
    rng = np.random.default_rng(1)
    Q = rng.uniform(0.05, 0.95, size=(40, 3))
    n = np.full(40, 3)
    k = rng.binomial(n, Q @ np.array([0.6, 0.3, 0.1]))
    fit = fit_mixture(Q, k, n, tol=1e-10)
    assert fit.converged
    assert np.isclose(fit.w.sum(), 1) and np.all(fit.w >= 0)
    grid_best = min(mixture_nll(w, Q, k, n) for w in simplex_grid())
    assert fit.nll <= grid_best + 1e-9


def test_em_reaches_boundary_optimum():
    # Target behaves exactly like constitution 0: optimum is the vertex e_0.
    Q = np.array([[0.9, 0.1, 0.5], [0.8, 0.3, 0.5], [0.1, 0.9, 0.5], [0.2, 0.6, 0.5]])
    n = np.full(4, 1000)
    k = np.round(Q[:, 0] * n)
    fit = fit_mixture(Q, k, n, tol=1e-9)
    assert fit.converged
    assert fit.w[0] > 0.99


def test_mixture_never_worse_than_single_vertex():
    prob = make_problem(6, 200, support=2, seed=3)
    Q = smooth_probabilities(prob.k_ref, prob.n_ref)
    fit = fit_mixture(Q, prob.k, prob.n)
    _, losses = fit_single_best(Q, prob.k, prob.n)
    assert fit.nll <= losses.min() + 1e-9


def test_recovers_true_weights_with_enough_data():
    prob = make_problem(10, 3000, support=3, n_ref=50, n_target=5, seed=0)
    Q = smooth_probabilities(prob.k_ref, prob.n_ref)
    fit = fit_mixture(Q, prob.k, prob.n)
    rec = recovery_metrics(fit.w, prob.w_true)
    assert rec["support_recall_top_s"] == 1.0
    assert rec["tv"] < 0.1


def test_smoothing_stays_inside_unit_interval():
    q = smooth_probabilities(np.array([0, 5, 0]), np.array([5, 5, 0]))
    assert np.all((q > 0) & (q < 1))
    assert q[2] == 0.5


def test_rejects_unsmoothed_q():
    with pytest.raises(ValueError):
        fit_mixture(np.array([[0.0, 1.0]]), np.array([1]), np.array([1]))


def test_identifiability_detects_duplicate_columns():
    rng = np.random.default_rng(0)
    Q = rng.uniform(0.1, 0.9, size=(20, 3))
    assert identifiability(Q).injective
    Qd = np.column_stack([Q, Q[:, 0]])  # constitution 3 duplicates constitution 0
    rep = identifiability(Qd)
    assert not rep.injective
    v = rep.null_direction
    assert abs(v.sum()) < 1e-8 and np.linalg.norm(Qd @ v) < 1e-8


def test_identifiability_affine_combination():
    # Column 2 is the average of columns 0 and 1: w and w + t(1/2, 1/2, -1) predict identically.
    rng = np.random.default_rng(0)
    A = rng.uniform(0.1, 0.9, size=(15, 2))
    Q = np.column_stack([A, A.mean(axis=1)])
    assert not identifiability(Q).injective


def test_identifiability_too_few_probes():
    # T = 2 probes cannot pin down N = 5 weights (4 free parameters).
    Q = np.random.default_rng(0).uniform(0.1, 0.9, size=(2, 5))
    assert not identifiability(Q).injective
