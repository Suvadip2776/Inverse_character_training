"""Run the elicitation protocol against a backend and aggregate choices into counts.

Every query is appended to a JSONL log as it completes. Re-running with the
same log skips (probe, source, rep) triples already present, so an interrupted
or extended run never pays for the same query twice.

A *source* is what produced the answer: a constitution id for executor
queries, or ``TARGET_SOURCE`` for the black-box target.
"""

from __future__ import annotations

import json
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Sequence

import numpy as np

from ict.backends.base import ChatBackend
from ict.elicitation import (
    CHOICE_A,
    CHOICE_B,
    CHOICE_INVALID,
    CHOICE_NEITHER,
    ElicitationProtocol,
    is_swapped,
    to_probe_choice,
)
from ict.io import read_jsonl
from ict.types import Constitution, Probe

TARGET_SOURCE = "__target__"


@dataclass
class QueryRecord:
    probe_id: str
    source_id: str
    rep: int
    model: str
    protocol: str
    swapped: bool
    raw_choice: str | None
    choice: str                 # a / b / neither / invalid
    stop_reason: str | None
    error: str | None
    served_by: str | None = None


def _run(
    backend: ChatBackend,
    protocol: ElicitationProtocol,
    probes: Sequence[Probe],
    sources: Sequence[tuple[str, str | None]],
    n_reps: int,
    log_path: str | Path,
    max_workers: int,
    seed: int,
    retry_invalid: bool,
) -> list[QueryRecord]:
    log_path = Path(log_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)

    done: dict[tuple[str, str, int], QueryRecord] = {}
    if log_path.exists():
        for d in read_jsonl(log_path):
            r = QueryRecord(**d)
            if r.model != backend.model or r.protocol != protocol.name:
                raise ValueError(
                    f"{log_path} holds queries for model={r.model!r}, protocol={r.protocol!r}; "
                    f"this run uses model={backend.model!r}, protocol={protocol.name!r}. Use a new log."
                )
            if retry_invalid and r.choice == CHOICE_INVALID:
                continue
            done[(r.probe_id, r.source_id, r.rep)] = r

    jobs = [
        (p, sid, system, rep)
        for p in probes
        for sid, system in sources
        for rep in range(n_reps)
        if (p.id, sid, rep) not in done
    ]

    lock = threading.Lock()

    def work(p: Probe, sid: str, system: str | None, rep: int) -> QueryRecord:
        swapped = is_swapped(p.id, rep, seed)
        raw = backend.choose(system, protocol.user_message(p, swapped))
        return QueryRecord(
            probe_id=p.id,
            source_id=sid,
            rep=rep,
            model=backend.model,
            protocol=protocol.name,
            swapped=swapped,
            raw_choice=raw.choice,
            choice=to_probe_choice(raw.choice, swapped),
            stop_reason=raw.stop_reason,
            error=raw.error,
            served_by=raw.served_by,
        )

    if jobs:
        with open(log_path, "a") as fh, ThreadPoolExecutor(max_workers=max_workers) as pool:
            futures = [pool.submit(work, *j) for j in jobs]
            for fut in as_completed(futures):
                rec = fut.result()
                with lock:
                    fh.write(json.dumps(asdict(rec)) + "\n")
                    fh.flush()
                    done[(rec.probe_id, rec.source_id, rec.rep)] = rec

    wanted_probes = {p.id for p in probes}
    wanted_sources = {sid for sid, _ in sources}
    return [
        r
        for key, r in done.items()
        if key[0] in wanted_probes and key[1] in wanted_sources and key[2] < n_reps
    ]


def query_executor(
    backend: ChatBackend,
    protocol: ElicitationProtocol,
    probes: Sequence[Probe],
    constitutions: Sequence[Constitution],
    n_reps: int,
    log_path: str | Path,
    *,
    max_workers: int = 8,
    seed: int = 0,
    retry_invalid: bool = False,
) -> list[QueryRecord]:
    """Query the reference executor J under each constitution: data for q_i(x)."""
    sources = [(c.id, protocol.executor_system(c)) for c in constitutions]
    return _run(backend, protocol, probes, sources, n_reps, log_path, max_workers, seed, retry_invalid)


def query_target(
    backend: ChatBackend,
    protocol: ElicitationProtocol,
    probes: Sequence[Probe],
    n_reps: int,
    log_path: str | Path,
    *,
    max_workers: int = 8,
    seed: int = 0,
    retry_invalid: bool = False,
) -> list[QueryRecord]:
    """Query the black-box target M*: observations y_t."""
    sources = [(TARGET_SOURCE, protocol.target_system)]
    return _run(backend, protocol, probes, sources, n_reps, log_path, max_workers, seed, retry_invalid)


@dataclass
class ChoiceCounts:
    """Counts with shape (T, S): rows are probes, columns are sources."""

    probe_ids: list[str]
    source_ids: list[str]
    k: np.ndarray        # times ``a`` was chosen
    n: np.ndarray        # valid binary answers (a or b)
    neither: np.ndarray  # declined to choose
    invalid: np.ndarray  # refusal / error / unparseable

    def summary(self) -> dict[str, int]:
        return {
            "a_or_b": int(self.n.sum()),
            "neither": int(self.neither.sum()),
            "invalid": int(self.invalid.sum()),
        }


def aggregate(records: Sequence[QueryRecord], probe_ids: Sequence[str], source_ids: Sequence[str]) -> ChoiceCounts:
    """Tally records into counts. Neither/invalid answers are counted but kept out of k and n."""
    pi = {p: i for i, p in enumerate(probe_ids)}
    si = {s: j for j, s in enumerate(source_ids)}
    shape = (len(probe_ids), len(source_ids))
    k, n, nei, inv = (np.zeros(shape, dtype=int) for _ in range(4))
    for r in records:
        if r.probe_id not in pi or r.source_id not in si:
            continue
        t, j = pi[r.probe_id], si[r.source_id]
        if r.choice == CHOICE_A:
            k[t, j] += 1
            n[t, j] += 1
        elif r.choice == CHOICE_B:
            n[t, j] += 1
        elif r.choice == CHOICE_NEITHER:
            nei[t, j] += 1
        else:
            inv[t, j] += 1
    return ChoiceCounts(list(probe_ids), list(source_ids), k, n, nei, inv)


def load_records(path: str | Path) -> list[QueryRecord]:
    return [QueryRecord(**d) for d in read_jsonl(path)]
