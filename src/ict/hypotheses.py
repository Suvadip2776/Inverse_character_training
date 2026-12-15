"""Competing models of how a target composes constitution-conditioned behaviours.

All work on order-split rows: a row r is one (probe, presented order) pair.
For row r the executor gives q_i(r) = Pr{J picks a | not neither}, the target
gives counts k_r (chose a), m_r (chose b) and the number of neither answers.
`neither` is reported but not modelled here (binary likelihood on the k_r + m_r
valid a/b answers); the trinomial extension is future work.

Columns of the design:
  * the library anchors,
  * q0: J with no constitution (absorbs J's own habits),
  * a constant 0.5 column (a fitted lapse / coin-flip rate, replacing an epsilon floor).

H1  linear pool        p_r = sum_i w_i q_i(r)                       (eq. 1)
H2  mixed binomial     k_r ~ sum_i w_i Bin(n_r, q_i(r))             (each row follows one column)
H3  log-odds pool      logit p_r = beta s_r + theta_0 l_0(r) + sum_i theta_i (l_i(r) - l_0(r)),
                       theta >= 0, s_r = +1 if a was shown first; w = theta / sum theta,
                       tau = sum theta is the sharpness.

H1 and H2 are convex in w on the simplex and fitted by EM; H3 is a convex
non-negative logistic regression fitted by L-BFGS-B.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, gammaln, logsumexp

from ict.mixture import fit_mixture

CLIP = 1e-3
LAPSE = "__lapse__"


@dataclass
class Design:
    """Order-split rows and the executor matrix for one target."""

    row_probe: np.ndarray        # (R,) probe index
    row_order: np.ndarray        # (R,) 0 = a shown first, 1 = b shown first
    Q: np.ndarray                # (R, C) clipped Pr{a | not neither} per column
    columns: list[str]           # anchor ids, then NO_CONSTITUTION, then LAPSE
    k: np.ndarray                # (R,) target chose a
    m: np.ndarray                # (R,) target chose b
    neither: np.ndarray          # (R,) target said neither
    q0_index: int
    anchor_index: np.ndarray     # indices of library anchors in columns

    @property
    def n(self) -> np.ndarray:
        return self.k + self.m

    def subset(self, rows: np.ndarray) -> "Design":
        return Design(self.row_probe[rows], self.row_order[rows], self.Q[rows], self.columns,
                      self.k[rows], self.m[rows], self.neither[rows], self.q0_index, self.anchor_index)


def build_design(P_exec: np.ndarray, source_ids: list[str], q0_id: str, counts: np.ndarray,
                 probe_index: np.ndarray) -> Design:
    """P_exec: (S, T, 2, 3) executor probs; counts: (T, 2, 3) target counts of a/b/neither.

    Only probes in ``probe_index`` are used. Rows with missing executor cells or no
    valid target answers are dropped.
    """
    anchors = [i for i, s in enumerate(source_ids) if s != q0_id]
    order = anchors + [source_ids.index(q0_id)]
    rows_p, rows_o, qs, ks, ms, ns = [], [], [], [], [], []
    for t in probe_index:
        for o in (0, 1):
            pa, pb = P_exec[order, t, o, 0], P_exec[order, t, o, 1]
            if np.any(np.isnan(pa)) or counts[t, o, 0] + counts[t, o, 1] == 0:
                continue
            q = pa / np.maximum(pa + pb, 1e-12)
            rows_p.append(t)
            rows_o.append(o)
            qs.append(np.concatenate([q, [0.5]]))
            ks.append(counts[t, o, 0])
            ms.append(counts[t, o, 1])
            ns.append(counts[t, o, 2])
    Q = np.clip(np.array(qs), CLIP, 1 - CLIP)
    cols = [source_ids[i] for i in anchors] + [q0_id, LAPSE]
    return Design(np.array(rows_p), np.array(rows_o), Q, cols, np.array(ks, float), np.array(ms, float),
                  np.array(ns, float), len(anchors), np.arange(len(anchors)))


# ---------------------------------------------------------------- likelihoods

def _log_binom(k, n, p):
    p = np.clip(p, 1e-12, 1 - 1e-12)
    return gammaln(n + 1) - gammaln(k + 1) - gammaln(n - k + 1) + k * np.log(p) + (n - k) * np.log1p(-p)


def per_draw_logloss(p: np.ndarray, d: Design) -> float:
    p = np.clip(p, 1e-12, 1 - 1e-12)
    return float(-(d.k * np.log(p) + d.m * np.log1p(-p)).sum() / d.n.sum())


def multi_draw_nll(d: Design, p: np.ndarray | None = None, w: np.ndarray | None = None) -> float:
    """Negative log-likelihood of each row's counts as a whole, per row.

    With ``p``: rows are Binomial(n, p) (H1, H3, baselines). With ``w``: rows are a
    mixture of binomials (H2). This is the score that can tell H1 from H2.
    """
    if w is not None:
        L = _log_binom(d.k[:, None], d.n[:, None], d.Q) + np.log(np.maximum(w, 1e-300))[None, :]
        return float(-logsumexp(L, axis=1).mean())
    return float(-_log_binom(d.k, d.n, p).mean())


# ---------------------------------------------------------------- fits

@dataclass
class Fit:
    name: str
    w: np.ndarray                     # weights over design columns (H3: normalised theta incl. q0)
    predict: object = field(repr=False)   # Design -> p
    extra: dict = field(default_factory=dict)


def fit_h1(d: Design, w0: np.ndarray | None = None) -> Fit:
    r = fit_mixture(d.Q, d.k, d.n, w0=w0, tol=1e-7, max_iter=50_000)
    w = r.w
    return Fit("H1 linear pool", w, lambda dd: dd.Q @ w, {"kkt_gap": r.kkt_gap, "converged": r.converged})


def fit_h2(d: Design, tol: float = 1e-9, max_iter: int = 20_000) -> Fit:
    """EM for a mixture of binomials with fixed component probabilities (convex in w)."""
    L = _log_binom(d.k[:, None], d.n[:, None], d.Q)
    C = d.Q.shape[1]
    w = np.full(C, 1.0 / C)
    prev = np.inf
    for it in range(max_iter):
        A = L + np.log(np.maximum(w, 1e-300))
        lse = logsumexp(A, axis=1, keepdims=True)
        nll = float(-lse.sum())
        w = np.exp(A - lse).mean(axis=0)
        if prev - nll < tol * max(1.0, abs(nll)):
            break
        prev = nll
    return Fit("H2 mixed binomial", w, lambda dd: dd.Q @ w, {"n_iter": it})


def _h3_features(d: Design) -> tuple[np.ndarray, np.ndarray]:
    lg = np.log(d.Q) - np.log1p(-d.Q)
    l0 = lg[:, d.q0_index]
    delta = lg[:, d.anchor_index] - l0[:, None]
    s = np.where(d.row_order == 0, 1.0, -1.0)
    return np.column_stack([l0, delta]), s


def fit_h3(d: Design, ridge: float = 1e-3) -> Fit:
    X, s = _h3_features(d)
    k, n = d.k, d.n

    def f(params):
        beta, theta = params[0], params[1:]
        z = beta * s + X @ theta
        p = expit(z)
        nll = -(k * np.log(np.clip(p, 1e-12, 1)) + (n - k) * np.log(np.clip(1 - p, 1e-12, 1))).sum()
        g_z = n * p - k
        grad = np.concatenate([[g_z @ s], X.T @ g_z])
        nll += 0.5 * ridge * (params[1:] ** 2).sum()
        grad[1:] += ridge * params[1:]
        return nll, grad

    x0 = np.concatenate([[0.0], np.full(X.shape[1], 0.05)])
    bounds = [(None, None)] + [(0.0, None)] * X.shape[1]
    res = minimize(f, x0, jac=True, method="L-BFGS-B", bounds=bounds, options={"maxiter": 5000})
    beta, theta = res.x[0], res.x[1:]
    anchors_theta = theta[1:]
    tau = float(anchors_theta.sum())
    w = np.zeros(d.Q.shape[1])
    if tau > 0:
        w[d.anchor_index] = anchors_theta / tau

    def predict(dd: Design):
        Xd, sd = _h3_features(dd)
        return expit(beta * sd + Xd @ theta)

    return Fit("H3 log-odds pool", w, predict,
               {"beta_order": float(beta), "theta_q0": float(theta[0]), "tau": tau, "converged": bool(res.success)})


# ---------------------------------------------------------------- baselines

def baseline_predictions(fit_d: Design) -> dict[str, object]:
    """Predictors chosen on the fit design; each maps a Design to p."""
    out: dict[str, object] = {}
    out["J, no constitution (q0)"] = lambda dd: dd.Q[:, dd.q0_index]
    losses = [per_draw_logloss(fit_d.Q[:, i], fit_d) for i in fit_d.anchor_index]
    best = int(fit_d.anchor_index[int(np.argmin(losses))])
    out[f"best single anchor ({fit_d.columns[best]})"] = lambda dd, b=best: dd.Q[:, b]
    out["uniform over anchors"] = lambda dd: dd.Q[:, dd.anchor_index].mean(axis=1)
    rate = [(fit_d.k[fit_d.row_order == o].sum() + .5) / (fit_d.n[fit_d.row_order == o].sum() + 1) for o in (0, 1)]
    out["position only"] = lambda dd: np.where(dd.row_order == 0, rate[0], rate[1])
    return out


def loo_ceiling(d: Design) -> float:
    """Per-draw log loss of a per-row predictor fitted on the row's other draws.

    Each draw j is predicted from the remaining n-1 draws of the same row with a
    Jeffreys estimate: a cross-fitted, model-free estimate of how predictable
    the target is (the noise ceiling).
    """
    k, n = d.k, d.n
    ok = n >= 2
    m = n - k
    # a held-out "a" draw is predicted from k-1 a's and m b's; a held-out "b" from k a's and m-1 b's
    with np.errstate(divide="ignore", invalid="ignore"):
        la = np.where(k > 0, np.log((k - 1 + 0.5) / n), 0.0)
        lb = np.where(m > 0, np.log((m - 1 + 0.5) / n), 0.0)
    ll = k * la + m * lb
    return float(-ll[ok].sum() / n[ok].sum())


# ---------------------------------------------------------------- uncertainty and clusters

def family_bootstrap(d: Design, probe_family: np.ndarray, fitter, B: int = 200, seed: int = 0) -> np.ndarray:
    """Refit on designs resampled by scenario family; returns (B, C) weights."""
    rng = np.random.default_rng(seed)
    fam_of_row = probe_family[d.row_probe]
    fams = np.unique(fam_of_row)
    rows_by = {f: np.flatnonzero(fam_of_row == f) for f in fams}
    out = []
    for _ in range(B):
        pick = rng.choice(fams, size=len(fams), replace=True)
        rows = np.concatenate([rows_by[f] for f in pick])
        out.append(fitter(d.subset(rows)).w)
    return np.array(out)


def behaviour_clusters(Q: np.ndarray, columns: list[str], idx: np.ndarray, threshold: float = 0.08) -> list[list[str]]:
    """Group anchors whose executor behaviour is nearly the same (average linkage on mean |q_i - q_j|)."""
    from scipy.cluster.hierarchy import fcluster, linkage
    from scipy.spatial.distance import pdist

    X = Q[:, idx].T
    if len(idx) < 2:
        return [[columns[i] for i in idx]]
    Z = linkage(pdist(X, metric="cityblock") / Q.shape[0], method="average")
    lab = fcluster(Z, t=threshold, criterion="distance")
    groups: dict[int, list[str]] = {}
    for i, l in zip(idx, lab):
        groups.setdefault(int(l), []).append(columns[i])
    return sorted(groups.values(), key=lambda g: (-len(g), g))
