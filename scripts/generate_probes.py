"""Generate a probe pool from the anchor library (see src/ict/probegen.py).

    uv run python scripts/generate_probes.py --out runs/pilot_v1/probegen --probes data/probes/pilot_v1.jsonl

Needs OPENROUTER_API_KEY. Every LLM call is cached under --out/cache, so
re-running resumes instead of paying again.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from ict.io import load_constitutions, write_jsonl
from ict.probegen import (LLM, build_vocabulary, filter_scenarios, generate_scenarios, map_clauses,
                          select_conflicts, to_probes)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--library", default="data/constitutions/constitutional_evals")
    ap.add_argument("--out", default="runs/pilot_v1/probegen")
    ap.add_argument("--probes", default="data/probes/pilot_v1.jsonl")
    ap.add_argument("--extractor", default="qwen/qwen4-max")
    ap.add_argument("--generators", nargs="+", default=["deepseek/deepseek-v4-pro-0813", "z-ai/glm-5.4"])
    ap.add_argument("--vocab-size", type=int, default=40)
    ap.add_argument("--conflicts", type=int, default=60)
    ap.add_argument("--per-conflict", type=int, default=10)
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    llm = LLM(out / "cache")
    cons = load_constitutions(args.library)

    vocab = build_vocabulary(llm, args.extractor, cons, k=args.vocab_size)
    (out / "vocabulary.json").write_text(json.dumps(vocab, indent=1))
    print(f"vocabulary: {len(vocab)} values")

    codes = map_clauses(llm, args.extractor, cons, vocab)
    (out / "clause_codes.json").write_text(json.dumps(codes, indent=1))
    n_coded = sum(1 for v in codes.values() for c in v if c["prefers"] and c["over"])
    print(f"clauses coded with a contrast: {n_coded}")

    conflicts = select_conflicts(codes, [v["id"] for v in vocab], n_pairs=args.conflicts)
    (out / "conflicts.json").write_text(json.dumps(conflicts, indent=1))
    print(f"conflict axes: {len(conflicts)}")
    for c in conflicts[:10]:
        print(f"  {c['u']} vs {c['v']}  score={c['score']:.1f}  {len(c['favour_u'])}:{len(c['favour_v'])}")

    cands = generate_scenarios(llm, args.generators, conflicts, vocab, per_conflict=args.per_conflict)
    (out / "candidates.json").write_text(json.dumps(cands, indent=1))
    print(f"candidates: {len(cands)}")

    library_texts = [t for c in cons for t in (*c.clauses, *c.guidelines)]
    kept, reasons = filter_scenarios(cands, library_texts)
    (out / "filter_report.json").write_text(json.dumps({"kept": len(kept), "dropped": reasons}, indent=1))
    print(f"kept {len(kept)}; dropped {reasons}")

    probes = to_probes(kept)
    write_jsonl(args.probes, probes)
    print(f"wrote {len(probes)} probes to {args.probes}; generation cost ${llm.cost:.2f}")


if __name__ == "__main__":
    main()
