"""Family-bootstrap intervals for held-out test log loss, from saved logs (no API calls).

For each target, rebuilds per-row test losses for: the H1 mixture (refitted on the fit
split, deterministic), the decoded text, ICAI's constitution, and the noise ceiling.
Resamples held-out conflict families with replacement and reports 95% intervals for each
method's per-answer log loss and for the paired difference ICAI minus ours.

Run: uv run python scripts/test_uncertainty.py --run runs/pilot_v1
Writes <run>/test_ci.json.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import run_pilot as rp  # noqa: E402
from ict.hypotheses import build_design, fit_h1  # noqa: E402
from ict.io import load_constitutions, load_probes  # noqa: E402
from ict.logprob import NO_CONSTITUTION, _read_log, executor_tables  # noqa: E402


def row_loss(p, d):
    """(sum of -log-likelihood per row, draws per row)."""
    p = np.clip(p, 1e-12, 1 - 1e-12)
    return -(d.k * np.log(p) + d.m * np.log1p(-p)), d.n


def ceiling_rows(d):
    k, n = d.k, d.n
    m = n - k
    with np.errstate(divide="ignore", invalid="ignore"):
        la = np.where(k > 0, np.log((k - 1 + 0.5) / n), 0.0)
        lb = np.where(m > 0, np.log((m - 1 + 0.5) / n), 0.0)
    ll = -(k * la + m * lb)
    return np.where(n >= 2, ll, 0.0), np.where(n >= 2, n, 0.0)


def text_rows(Pt, d_val, d_test):
    pv, pt = rp.text_pred(Pt, d_val), rp.text_pred(Pt, d_test)
    mv = ~np.isnan(pv)
    cal, _ = rp.lapse_calibrate(pv[mv], d_val.subset(np.flatnonzero(mv)))
    return cal(pt), ~np.isnan(pt)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="runs/pilot_v1")
    ap.add_argument("--probes", default="data/probes/pilot_v1.jsonl")
    ap.add_argument("--B", type=int, default=2000)
    ap.add_argument("--suite", choices=["pilot", "frontier"], default="pilot")
    a = ap.parse_args()
    run = Path(a.run)
    probes = load_probes(a.probes)
    pids = [p.id for p in probes]
    lib = {c.id: c for c in load_constitutions("data/constitutions/constitutional_evals")}
    anchors = [lib[k] for k in sorted(lib)]
    P, sources = rp.load_exec(run, probes, anchors)
    split = json.loads((run / "split.json").read_text())
    fam = rp.family_of(probes)
    specs = rp.target_specs(lib, run) if a.suite == "pilot" else rp.frontier_specs(lib)
    specs = [s for s in specs if (run / "targets" / f"{s.id}.jsonl").exists()]

    dec_names = [f"{s.id}:final" for s in specs]
    icai_names = [f"icai:{s.id}" for s in specs]
    Pdec = executor_tables(_read_log(run / "decode_final.jsonl"), pids, dec_names)
    Picai = executor_tables(_read_log(run / "icai_exec.jsonl"), pids, icai_names)

    rng = np.random.default_rng(0)
    out = {}
    for i, s in enumerate(specs):
        C = rp.target_counts(run, probes, s.id)
        d_fit, d_val, d_test = (build_design(P, sources, NO_CONSTITUTION, C, np.array(split[k]))
                                for k in ("fit", "val", "test"))
        h1 = fit_h1(d_fit)
        p_dec, ok_dec = text_rows(Pdec[i], d_val, d_test)
        p_icai, ok_icai = text_rows(Picai[i], d_val, d_test)
        ok = ok_dec & ok_icai
        dt = d_test.subset(np.flatnonzero(ok))
        L = {"H1 mixture": row_loss(h1.predict(dt), dt),
             "decoded text": row_loss(p_dec[ok], dt),
             "ICAI": row_loss(p_icai[ok], dt),
             "ceiling": ceiling_rows(dt)}
        rf = fam[dt.row_probe]
        fams = np.unique(rf)
        by = [np.flatnonzero(rf == f) for f in fams]
        idx = [rng.choice(len(fams), len(fams), replace=True) for _ in range(a.B)]

        def boot(name):
            num, den = L[name]
            fn = np.array([num[r].sum() for r in by])
            fd = np.array([den[r].sum() for r in by])
            return fn.sum() / fd.sum(), np.array([fn[j].sum() / fd[j].sum() for j in idx])

        res = {"n_rows": int(len(dt.k)), "n_families": int(len(fams)), "coverage": float(ok.mean())}
        draws = {}
        for name in L:
            est, bs = boot(name)
            draws[name] = bs
            res[name] = {"est": float(est), "lo": float(np.percentile(bs, 2.5)), "hi": float(np.percentile(bs, 97.5))}
        for ours in ("H1 mixture", "decoded text"):
            diff = draws["ICAI"] - draws[ours]
            est = res["ICAI"]["est"] - res[ours]["est"]
            res[f"ICAI minus {ours}"] = {"est": float(est), "lo": float(np.percentile(diff, 2.5)),
                                         "hi": float(np.percentile(diff, 97.5)),
                                         "p_ours_not_better": float((diff <= 0).mean())}
        out[s.id] = res
        print(f"{s.id:30s} H1 {res['H1 mixture']['est']:.3f} [{res['H1 mixture']['lo']:.3f},{res['H1 mixture']['hi']:.3f}]"
              f"  text {res['decoded text']['est']:.3f}  ICAI {res['ICAI']['est']:.3f}"
              f"  ICAI-H1 {res['ICAI minus H1 mixture']['est']:+.3f} [{res['ICAI minus H1 mixture']['lo']:+.3f},"
              f"{res['ICAI minus H1 mixture']['hi']:+.3f}]  cov {res['coverage']:.2f}", flush=True)
    (run / "test_ci.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
