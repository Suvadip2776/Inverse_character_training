"""Loading constitutions and probes; JSONL helpers."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable, Iterator

import yaml

from ict.types import Constitution, Probe


def _constitution_from_dict(d: dict[str, Any], default_id: str) -> Constitution:
    clauses = d.get("clauses")
    if not clauses or not all(isinstance(c, str) for c in clauses):
        raise ValueError(f"Constitution {d.get('id', default_id)!r} needs a non-empty list of string clauses")
    guidelines = d.get("guidelines") or []
    if not all(isinstance(g, str) for g in guidelines):
        raise ValueError(f"Constitution {d.get('id', default_id)!r}: guidelines must be strings")
    known = {"id", "name", "clauses", "source", "guidelines"}
    return Constitution(
        id=str(d.get("id", default_id)),
        name=str(d.get("name", "")),
        clauses=tuple(c.strip() for c in clauses),
        source=d.get("source"),
        guidelines=tuple(g.strip() for g in guidelines),
        metadata={k: v for k, v in d.items() if k not in known},
    )


def _load_structured(path: Path) -> Any:
    text = path.read_text()
    if path.suffix == ".json":
        return json.loads(text)
    return yaml.safe_load(text)


def load_constitutions(path: str | Path) -> list[Constitution]:
    """Load constitutions from a directory of YAML/JSON files, or from one file.

    Each file holds one constitution ``{id, name, clauses: [...], guidelines: [...],
    source, ...}`` or a list of them; extra keys are kept in ``metadata``. A missing ``id`` defaults to the file stem. Directories are
    searched recursively; files are read in sorted order so the column order of
    Q is reproducible.
    """
    path = Path(path)
    files = (
        sorted(p for p in path.rglob("*") if p.suffix in {".yaml", ".yml", ".json"})
        if path.is_dir()
        else [path]
    )
    out: list[Constitution] = []
    for f in files:
        data = _load_structured(f)
        items = data if isinstance(data, list) else [data]
        for j, item in enumerate(items):
            default_id = f.stem if len(items) == 1 else f"{f.stem}_{j}"
            out.append(_constitution_from_dict(item, default_id))
    ids = [c.id for c in out]
    dupes = {i for i in ids if ids.count(i) > 1}
    if dupes:
        raise ValueError(f"Duplicate constitution ids: {sorted(dupes)}")
    if not out:
        raise ValueError(f"No constitutions found under {path}")
    return out


def load_probes(path: str | Path) -> list[Probe]:
    """Load probes from JSONL: one ``{id, scenario, option_a, option_b, domain?, tags?}`` per line."""
    probes = [
        Probe(
            id=str(d["id"]),
            scenario=d["scenario"],
            option_a=d["option_a"],
            option_b=d["option_b"],
            domain=d.get("domain"),
            tags=tuple(d.get("tags", ())),
        )
        for d in read_jsonl(path)
    ]
    ids = [p.id for p in probes]
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate probe ids")
    return probes


def read_jsonl(path: str | Path) -> Iterator[dict[str, Any]]:
    with open(path) as fh:
        for line in fh:
            line = line.strip()
            if line:
                yield json.loads(line)


def write_jsonl(path: str | Path, rows: Iterable[dict[str, Any]]) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")
