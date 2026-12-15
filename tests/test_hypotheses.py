import numpy as np

from ict.hypotheses import (build_design, fit_h1, fit_h2, fit_h3, loo_ceiling, multi_draw_nll, per_draw_logloss)
from ict.logprob import NO_CONSTITUTION, classify_token, executor_tables, probs_from_top_logprobs


def _problem(T=400, N=6, seed=0):
    rng = np.random.default_rng(seed)
    # sharp-ish executor columns, both orders, consistent with option content
    qa = rng.beta(0.4, 0.4, size=(N + 1, T))
    P = np.zeros((N + 1, T, 2, 3))
    for o in (0, 1):
        P[:, :, o, 0] = qa * 0.98
        P[:, :, o, 1] = (1 - qa) * 0.98
        P[:, :, o, 2] = 0.02
    sources = [f"c{i}" for i in range(N)] + [NO_CONSTITUTION]
    return P, sources, rng


def _sample_targets(rng, p_rows, n=4):
    return rng.binomial(n, p_rows)


def test_h1_recovers_linear_mixture():
    P, sources, rng = _problem()
    w_true = np.array([0.6, 0.0, 0.4, 0.0, 0.0, 0.0])
    q = P[:6, :, :, 0] / (P[:6, :, :, 0] + P[:6, :, :, 1])          # (N, T, 2)
    p = np.tensordot(w_true, q, axes=1)                             # (T, 2)
    k = rng.binomial(8, p)
    C = np.stack([k, 8 - k, np.zeros_like(k)], axis=-1).astype(float)
    d = build_design(P, sources, NO_CONSTITUTION, C, np.arange(400))
    f = fit_h1(d)
    assert d.columns[-2:] == [NO_CONSTITUTION, "__lapse__"]
    assert abs(f.w[0] - 0.6) < 0.08 and abs(f.w[2] - 0.4) < 0.08


def test_h2_beats_h1_on_per_row_switching():
    P, sources, rng = _problem(T=600)
    q = P[:6, :, :, 0] / (P[:6, :, :, 0] + P[:6, :, :, 1])
    comp = rng.choice([0, 2], size=600, p=[0.5, 0.5])               # each probe follows one column
    p = q[comp, np.arange(600), :]
    k = rng.binomial(8, p)
    C = np.stack([k, 8 - k, np.zeros_like(k)], axis=-1).astype(float)
    d = build_design(P, sources, NO_CONSTITUTION, C, np.arange(600))
    h1, h2 = fit_h1(d), fit_h2(d)
    assert multi_draw_nll(d, w=h2.w) < multi_draw_nll(d, p=h1.predict(d))
    assert abs(h2.w[0] - 0.5) < 0.1 and abs(h2.w[2] - 0.5) < 0.1


def test_h3_recovers_log_odds_pool_and_sharpness():
    P, sources, rng = _problem(T=800)
    d0 = build_design(P, sources, NO_CONSTITUTION, np.ones((800, 2, 3)), np.arange(800))
    lg = np.log(d0.Q) - np.log1p(-d0.Q)
    l0 = lg[:, d0.q0_index]
    z = 0.3 * l0 + 0.7 * (lg[:, 1] - l0) + 0.35 * (lg[:, 3] - l0)
    p = 1 / (1 + np.exp(-z))
    k = rng.binomial(8, p)
    C = np.zeros((800, 2, 3))
    C[d0.row_probe, d0.row_order, 0] = k
    C[d0.row_probe, d0.row_order, 1] = 8 - k
    d = build_design(P, sources, NO_CONSTITUTION, C, np.arange(800))
    f = fit_h3(d)
    assert abs(f.w[1] - 2 / 3) < 0.1 and abs(f.w[3] - 1 / 3) < 0.1
    assert abs(f.extra["tau"] - 1.05) < 0.25
    assert per_draw_logloss(f.predict(d), d) <= per_draw_logloss(fit_h1(d).predict(d), d) + 1e-6


def test_loo_ceiling_is_finite_and_small_for_deterministic_target():
    P, sources, rng = _problem(T=50)
    C = np.zeros((50, 2, 3))
    C[:, :, 0] = 4
    d = build_design(P, sources, NO_CONSTITUTION, C, np.arange(50))
    assert 0 < loo_ceiling(d) < 0.25


def test_token_classification_and_order_mapping():
    assert classify_token(" A") == "A" and classify_token("**B") == "B" and classify_token("neither") == "neither"
    assert classify_token("Option") is None and classify_token("a") == "A"
    a, b, n, mass = probs_from_top_logprobs([("A", np.log(0.7)), (" A", np.log(0.1)), ("B", np.log(0.15)), ("#", -5)])
    assert abs(a - 0.8) < 1e-9 and abs(b - 0.15) < 1e-9 and n == 0 and abs(mass - 0.95) < 1e-9
    recs = [dict(probe_id="x", source="c0", swapped=True, p_A=0.9, p_B=0.1, p_neither=0.0, error=None)]
    P = executor_tables(recs, ["x"], ["c0"])
    assert np.allclose(P[0, 0, 1], [0.1, 0.9, 0.0])   # swapped: A shown = option b
    assert np.isnan(P[0, 0, 0]).all()
