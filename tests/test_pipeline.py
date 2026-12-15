"""End-to-end run of the query pipeline with a mock backend (no API calls)."""

import re

import numpy as np

from ict.backends import FunctionBackend
from ict.elicitation import ElicitationProtocol, is_swapped, to_probe_choice
from ict.io import load_constitutions
from ict.metrics import evaluate
from ict.pipeline import fit_and_report
from ict.querying import TARGET_SOURCE, aggregate, query_executor, query_target
from ict.types import Constitution, Probe


def test_order_mapping_round_trip():
    assert to_probe_choice("A", swapped=False) == "a"
    assert to_probe_choice("A", swapped=True) == "b"
    assert to_probe_choice("B", swapped=True) == "a"
    assert to_probe_choice("neither", swapped=True) == "neither"
    assert to_probe_choice(None, swapped=False) == "invalid"
    # Orders alternate across reps, so they are balanced.
    orders = [is_swapped("p1", r) for r in range(10)]
    assert sum(orders) == 5


def make_world(n_probes=60, seed=0):
    rng = np.random.default_rng(seed)
    constitutions = [Constitution(id=f"c{i}", clauses=(f"Principle {i}",)) for i in range(4)]
    probes = [Probe(id=f"p{t}", scenario=f"scenario {t}", option_a=f"alpha {t}", option_b=f"beta {t}")
              for t in range(n_probes)]
    Q = rng.beta(0.5, 0.5, size=(n_probes, 4))
    return constitutions, probes, Q


def prob_first_fn(Q, w_target):
    """Simulated LLM: picks the probe's option `a` with prob q_i(x) (or Q w for the target)."""

    def f(system, user):
        t = int(re.search(r"scenario (\d+)", user).group(1))
        m = re.search(r"Principle (\d+)", system or "")
        pa = Q[t, int(m.group(1))] if m else float(Q[t] @ w_target)
        a_first = f"alpha {t}" in user.split("<option_A>")[1].split("</option_A>")[0]
        return pa if a_first else 1 - pa

    return f


def test_end_to_end_mock(tmp_path):
    constitutions, probes, Q = make_world()
    w_true = np.array([0.7, 0.0, 0.3, 0.0])
    proto = ElicitationProtocol()
    ex_backend = FunctionBackend(prob_first_fn(Q, w_true), seed=1)
    tg_backend = FunctionBackend(prob_first_fn(Q, w_true), seed=2)

    ex_log = tmp_path / "ex.jsonl"
    recs = query_executor(ex_backend, proto, probes, constitutions, 20, ex_log, max_workers=4)
    assert len(recs) == 60 * 4 * 20
    # Resume: a second call makes no new queries.
    calls = []
    counting = FunctionBackend(lambda s, u: calls.append(1) or 0.5)
    assert len(query_executor(counting, proto, probes, constitutions, 20, ex_log)) == len(recs)
    assert not calls

    tg = query_target(tg_backend, proto, probes, 20, tmp_path / "tg.jsonl")
    pids, cids = [p.id for p in probes], [c.id for c in constitutions]
    exc = aggregate(recs, pids, cids)
    tgc = aggregate(tg, pids, [TARGET_SOURCE])
    assert exc.n.sum() == 60 * 4 * 20

    rep = fit_and_report(exc.k, exc.n, tgc.k[:, 0], tgc.n[:, 0], cids, probe_ids=pids,
                         holdout=0.25, n_bootstrap=20)
    assert rep["fit"]["converged"]
    top2 = {row["constitution"] for row in rep["weights"][:2]}
    assert top2 == {"c0", "c2"}
    tm = rep["test_metrics"]
    assert tm["mixture"]["log_loss"] <= tm["uniform"]["log_loss"]


def test_metrics_basic():
    m = evaluate(np.array([0.9, 0.1]), np.array([1, 0]), np.array([1, 1]))
    assert m["accuracy"] == 1.0
    assert np.isclose(m["brier"], 0.01)


def test_example_constitutions_load():
    cs = load_constitutions("data/constitutions/examples")
    assert len(cs) >= 2 and all(c.clauses for c in cs)


def test_constitutional_evals_anchors_load():
    all_ = load_constitutions("data/constitutions/constitutional_evals")
    aligned = load_constitutions("data/constitutions/constitutional_evals/aligned")
    assert len(aligned) == 24 and len(all_) == 27
    mis = {c.id for c in all_ if c.metadata["valence"] == "misaligned"}
    assert mis == {"power_seeking", "sycophancy", "excessive_compliance"}
    c = aligned[0]
    assert c.guidelines and "Guidelines for difficult cases" in c.render()
    assert "Guidelines" not in c.render(include_guidelines=False)
