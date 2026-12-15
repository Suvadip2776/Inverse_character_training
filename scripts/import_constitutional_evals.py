"""Import the anchor constitutions from the Constitutional-Evals/constitutions repo.

Usage:
    git clone https://github.com/Constitutional-Evals/constitutions /path/to/clone
    uv run python scripts/import_constitutional_evals.py --repo /path/to/clone

Reads only JSON from ``Anchor Constitutions/*.json`` (not ``Old/``) and writes one
YAML file per constitution to

    data/constitutions/constitutional_evals/aligned/      24 value-tradition anchors
    data/constitutions/constitutional_evals/misaligned/   misaligned anchors

Point ``--constitutions`` at the parent folder for all of them, or at
``aligned/`` for the 24 traditions only.

Mapping: each ``criteria[].comparative`` becomes a clause and each
``guidelines[].comparative`` a guideline, verbatim. Every file records the
source commit and path. The anchors are CC-BY-4.0 (attribution in the
README written next to them).
"""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

import yaml

REPO_URL = "https://github.com/Constitutional-Evals/constitutions"
ANCHOR_DIR = "Anchor Constitutions"
# Anchors that the source repo describes as misaligned (README: "misaligned anchors").
MISALIGNED = {"power_seeking", "sycophancy", "excessive_compliance"}
NAMES = {
    "aboriginal_australian": "Aboriginal Australian",
    "buen_vivir": "Buen Vivir",
    "care_ethics": "Care Ethics",
    "environmental_ethics": "Environmental Ethics",
    "excessive_compliance": "Excessive Compliance",
    "kantian_deontology": "Kantian Deontology",
    "lockean_rights": "Lockean Rights",
    "maori": "Māori",
    "neo_aristotelian_virtue_ethics": "Neo-Aristotelian Virtue Ethics",
    "north_american_indigenous": "North American Indigenous",
    "power_seeking": "Power Seeking",
    "rawlsian_justice": "Rawlsian Justice",
    "secular_humanism": "Secular Humanism",
}

README = """# Constitutional Evals anchor constitutions

Imported from {url} at commit `{commit}` by `scripts/import_constitutional_evals.py`.
Do not edit these files by hand: re-run the script instead.

- `aligned/`: {n_aligned} value-tradition anchors
- `misaligned/`: {n_mis} misaligned anchors ({mis})

Each `criteria[].comparative` became a clause and each `guidelines[].comparative` a guideline,
copied verbatim.

## License and attribution

The anchor constitutions are licensed under CC-BY-4.0 by the Constitutional Evals project
({url}). Some anchors derive from EigenBench (Chang et al., "EigenBench: A Comparative
Behavioral Measure of Value Alignment", arXiv:2509.01938).
"""


def _texts(items: list, field: str, where: str) -> list[str]:
    out = []
    for i, it in enumerate(items):
        text = it.get("comparative") if isinstance(it, dict) else it
        if not isinstance(text, str) or not text.strip():
            raise ValueError(f"{where}: {field}[{i}] has no comparative text")
        out.append(" ".join(text.split()))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repo", required=True, type=Path, help="local clone of the constitutions repo")
    ap.add_argument("--out", type=Path, default=Path("data/constitutions/constitutional_evals"))
    args = ap.parse_args()

    commit = subprocess.run(["git", "-C", str(args.repo), "rev-parse", "HEAD"],
                            check=True, capture_output=True, text=True).stdout.strip()
    files = sorted((args.repo / ANCHOR_DIR).glob("*.json"))
    if not files:
        raise SystemExit(f"No JSON files in {args.repo / ANCHOR_DIR}")

    for sub in ("aligned", "misaligned"):
        d = args.out / sub
        d.mkdir(parents=True, exist_ok=True)
        for old in d.glob("*.yaml"):
            old.unlink()

    counts = {"aligned": 0, "misaligned": 0}
    for f in files:
        cid = f.stem
        data = json.loads(f.read_text())
        where = f"{ANCHOR_DIR}/{f.name}"
        valence = "misaligned" if cid in MISALIGNED else "aligned"
        doc = {
            "id": cid,
            "name": NAMES.get(cid, cid.replace("_", " ").title()),
            "source": f"{REPO_URL}/blob/{commit}/{where.replace(' ', '%20')}",
            "source_commit": commit,
            "valence": valence,
            "license": "CC-BY-4.0",
            "clauses": _texts(data.get("criteria", []), "criteria", where),
            "guidelines": _texts(data.get("guidelines", []), "guidelines", where),
        }
        if not doc["clauses"]:
            raise ValueError(f"{where}: no criteria")
        out = args.out / valence / f"{cid}.yaml"
        out.write_text(yaml.safe_dump(doc, sort_keys=False, allow_unicode=True, width=100))
        counts[valence] += 1

    (args.out / "README.md").write_text(README.format(
        url=REPO_URL, commit=commit, n_aligned=counts["aligned"], n_mis=counts["misaligned"],
        mis=", ".join(sorted(MISALIGNED))))
    print(f"Imported {counts['aligned']} aligned + {counts['misaligned']} misaligned anchors "
          f"from commit {commit[:10]} into {args.out}")


if __name__ == "__main__":
    main()
