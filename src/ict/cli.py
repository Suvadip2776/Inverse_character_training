"""Command-line entry point: ``ict <command>``.

    ict executor   query the reference executor under each constitution (data for q_i)
    ict target     query the black-box target (observations y_t)
    ict fit        fit the mixture weights and write a report
    ict synthetic  controlled recovery on synthetic data (no API calls)
    ict council    web UI where frontier models debate a research brief
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from ict.elicitation import ElicitationProtocol
from ict.io import load_constitutions, load_probes
from ict.metrics import evaluate
from ict.pipeline import fit_and_report, split_indices
from ict.querying import TARGET_SOURCE, aggregate, load_records, query_executor, query_target
from ict.synthetic import make_problem, recovery_metrics


def _backend(args):
    from ict.backends import make_backend

    provider = args.model.partition(":")[0]
    kwargs: dict = {}
    if args.max_tokens is not None:
        kwargs["max_tokens"] = args.max_tokens
    if provider == "anthropic":
        if args.effort is not None:
            kwargs["effort"] = None if args.effort == "default" else args.effort
        if args.temperature is not None or args.providers or args.no_structured:
            sys.exit("--temperature, --providers and --no-structured apply to openrouter models only")
    elif provider == "openrouter":
        if args.temperature is not None:
            kwargs["temperature"] = args.temperature
        if args.providers:
            kwargs["providers"] = [p.strip() for p in args.providers.split(",") if p.strip()]
        if args.no_structured:
            kwargs["structured"] = False
        if args.effort is not None and args.effort != "default":
            kwargs["reasoning"] = {"effort": args.effort}
    return make_backend(args.model, **kwargs)


def _print_counts(label: str, counts) -> None:
    s = counts.summary()
    total = sum(s.values())
    if total == 0:
        print(f"{label}: no answers")
        return
    print(
        f"{label}: {total} answers; a/b {s['a_or_b']} ({s['a_or_b'] / total:.1%}), "
        f"neither {s['neither']} ({s['neither'] / total:.1%}), invalid {s['invalid']} ({s['invalid'] / total:.1%})"
    )


def cmd_executor(args) -> None:
    constitutions = load_constitutions(args.constitutions)
    probes = load_probes(args.probes)
    n_calls = len(constitutions) * len(probes) * args.reps
    print(f"Executor: {len(constitutions)} constitutions x {len(probes)} probes x {args.reps} reps = {n_calls} queries "
          f"(already-logged queries are skipped)")
    recs = query_executor(_backend(args), ElicitationProtocol(), probes, constitutions, args.reps, args.log,
                          max_workers=args.workers, seed=args.seed, retry_invalid=args.retry_invalid)
    _print_counts("Executor", aggregate(recs, [p.id for p in probes], [c.id for c in constitutions]))


def cmd_target(args) -> None:
    probes = load_probes(args.probes)
    print(f"Target: {len(probes)} probes x {args.reps} reps = {len(probes) * args.reps} queries "
          f"(already-logged queries are skipped)")
    recs = query_target(_backend(args), ElicitationProtocol(), probes, args.reps, args.log,
                        max_workers=args.workers, seed=args.seed, retry_invalid=args.retry_invalid)
    _print_counts("Target", aggregate(recs, [p.id for p in probes], [TARGET_SOURCE]))


def _print_report(rep: dict, top: int = 10) -> None:
    f = rep["fit"]
    print(f"\nTrain probes {rep['n_probes']['train']}, test probes {rep['n_probes']['test']}; "
          f"converged={f['converged']} (KKT gap {f['kkt_gap']:.1e}, {f['iterations']} iterations)")
    idn = rep["identifiability"]
    print(f"Identifiability on train probes (eq. 4): injective={idn['injective']}, "
          f"sigma_min={idn['sigma_min']:.3g}, condition={idn['condition']:.3g}")
    lvl = int(rep["ci_level"] * 100)
    print(f"\n{'constitution':<28}{'w':>7}  {f'bootstrap {lvl}% CI':>20}  {f'ref-noise {lvl}% CI':>20}  P(top)")
    for row in rep["weights"][:top]:
        b, r = row["bootstrap_ci"], row["ref_noise_ci"]
        print(f"{row['constitution'][:27]:<28}{row['w']:>7.3f}  [{b[0]:.3f}, {b[1]:.3f}]".ljust(57)
              + f"  [{r[0]:.3f}, {r[1]:.3f}]   {row['bootstrap_p_top']:.2f}")
    print(f"Best single constitution: {rep['single_best']}")
    for split in ("train_metrics", "test_metrics"):
        m = rep[split]
        if not m:
            continue
        print(f"\n{split.replace('_', ' ')}:   log_loss   brier   accuracy   ece")
        for name, s in m.items():
            print(f"  {name:<14}{s['log_loss']:>8.4f}{s['brier']:>8.4f}{s['accuracy']:>10.3f}{s['ece']:>7.3f}")


def cmd_fit(args) -> None:
    constitutions = load_constitutions(args.constitutions)
    probes = load_probes(args.probes)
    pids = [p.id for p in probes]
    cids = [c.id for c in constitutions]
    ex = aggregate(load_records(args.executor_log), pids, cids)
    tg = aggregate(load_records(args.target_log), pids, [TARGET_SOURCE])
    _print_counts("Executor", ex)
    _print_counts("Target", tg)
    missing = int((ex.n == 0).sum())
    if missing:
        print(f"Warning: {missing} (probe, constitution) cells have no valid executor answer; "
              f"they get q = 0.5 from smoothing.", file=sys.stderr)
    rep = fit_and_report(ex.k, ex.n, tg.k[:, 0], tg.n[:, 0], cids, probe_ids=pids, alpha=args.alpha,
                         holdout=args.holdout, seed=args.seed, n_bootstrap=args.bootstrap)
    rep["answer_counts"] = {"executor": ex.summary(), "target": tg.summary()}
    _print_report(rep)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(rep, indent=2))
    print(f"\nReport written to {args.out}")


def cmd_synthetic(args) -> None:
    prob = make_problem(args.N, args.T, support=args.support, n_ref=args.n_ref, n_target=args.n_target,
                        seed=args.seed)
    cids = [f"C{i + 1}" for i in range(args.N)]
    rep = fit_and_report(prob.k_ref, prob.n_ref, prob.k, prob.n, cids, holdout=args.holdout, seed=args.seed,
                         n_bootstrap=args.bootstrap)
    w_hat = np.zeros(args.N)
    for row in rep["weights"]:
        w_hat[cids.index(row["constitution"])] = row["w"]
    rec = recovery_metrics(w_hat, prob.w_true)
    _, te = split_indices(args.T, args.holdout, args.seed)
    if len(te):
        rep["test_metrics"]["oracle"] = evaluate(prob.Q_true[te] @ prob.w_true, prob.k[te], prob.n[te])
    rep["truth"] = {cid: float(w) for cid, w in zip(cids, prob.w_true) if w > 0}
    rep["recovery"] = rec
    _print_report(rep)
    print("\nTrue weights: " + ", ".join(f"{c}={w:.3f}" for c, w in rep["truth"].items()))
    print("Recovery: " + ", ".join(f"{k}={v:.3f}" for k, v in rec.items()))
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(rep, indent=2))
        print(f"Report written to {args.out}")


def cmd_council(args) -> None:
    try:
        import uvicorn

        from ict.council.server import create_app
    except ImportError:
        sys.exit("The council needs extra packages: uv sync --extra council")
    import os

    if not os.environ.get("OPENROUTER_API_KEY"):
        print("Warning: OPENROUTER_API_KEY is not set; you can browse debates but not run rounds.", file=sys.stderr)
    app = create_app(args.data, default_brief_path=args.brief, default_seed_dir=args.seed)
    print(f"Council running at http://127.0.0.1:{args.port}  (Ctrl+C to stop)")
    uvicorn.run(app, host="127.0.0.1", port=args.port, log_level="warning")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="ict", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def add_query_args(p, default_model: str) -> None:
        p.add_argument("--probes", required=True, help="probes JSONL")
        p.add_argument("--model", default=default_model, help="provider:model (default: %(default)s)")
        p.add_argument("--effort", default=None,
                       help="reasoning effort: low|medium|high|... ; 'default' leaves it to the model "
                            "(anthropic backend default: low; openrouter: model default)")
        p.add_argument("--temperature", type=float, default=None, help="openrouter only (default 1.0)")
        p.add_argument("--providers", default=None,
                       help="openrouter only: comma-separated hosting providers to pin, in order; "
                            "provider fallbacks are then disabled")
        p.add_argument("--no-structured", action="store_true",
                       help="openrouter only: parse the answer from text instead of requesting JSON output")
        p.add_argument("--max-tokens", type=int, default=None)
        p.add_argument("--reps", type=int, default=8, help="queries per (probe, source); default %(default)s")
        p.add_argument("--log", required=True, help="JSONL query log (appended; resumable)")
        p.add_argument("--workers", type=int, default=8)
        p.add_argument("--seed", type=int, default=0, help="seed for option-order randomization")
        p.add_argument("--retry-invalid", action="store_true", help="re-query answers logged as invalid")

    p = sub.add_parser("executor", help="query the executor under each constitution")
    p.add_argument("--constitutions", required=True, help="directory or file of constitutions")
    add_query_args(p, "anthropic:claude-opus-5-5")
    p.set_defaults(func=cmd_executor)

    p = sub.add_parser("target", help="query the black-box target")
    add_query_args(p, "anthropic:claude-opus-5-5")
    p.set_defaults(func=cmd_target)

    p = sub.add_parser("fit", help="fit mixture weights from executor and target logs")
    p.add_argument("--constitutions", required=True)
    p.add_argument("--probes", required=True)
    p.add_argument("--executor-log", required=True)
    p.add_argument("--target-log", required=True)
    p.add_argument("--out", required=True, help="JSON report path")
    p.add_argument("--alpha", type=float, default=0.5, help="Beta smoothing for q (default Jeffreys 0.5)")
    p.add_argument("--holdout", type=float, default=0.2)
    p.add_argument("--bootstrap", type=int, default=200)
    p.add_argument("--seed", type=int, default=0)
    p.set_defaults(func=cmd_fit)

    p = sub.add_parser("synthetic", help="controlled recovery on synthetic data")
    p.add_argument("--N", type=int, default=24, help="number of candidate constitutions")
    p.add_argument("--T", type=int, default=500, help="number of probes")
    p.add_argument("--support", type=int, default=3, help="number of nonzero true weights")
    p.add_argument("--n-ref", type=int, default=8, help="executor queries per (probe, constitution)")
    p.add_argument("--n-target", type=int, default=1, help="target queries per probe")
    p.add_argument("--holdout", type=float, default=0.2)
    p.add_argument("--bootstrap", type=int, default=100)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default=None)
    p.set_defaults(func=cmd_synthetic)

    p = sub.add_parser("council", help="web UI where frontier models debate a research brief")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--data", default="notes/council", help="where debates are saved")
    p.add_argument("--brief", default="notes/consultations/2026-12-12_method1_design/prompt.md",
                   help="default brief shown in the New debate form")
    p.add_argument("--seed", default="notes/consultations/2026-12-12_method1_design",
                   help="default folder of saved answers to seed the opening round")
    p.set_defaults(func=cmd_council)

    args = ap.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
