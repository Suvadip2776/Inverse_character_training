"""Executor choice probabilities from first-token log-probabilities.

For a constitution C_i, a probe x and a presented order, J is asked the same
question as the target (same user message) and we read the probabilities of
its first answer token being A, B or neither. This replaces sampling for the
executor: one call gives the whole distribution, without sampling noise.

Rows are kept per presented order (never pooled), so position bias in J shows
up as a difference between the two orders instead of being averaged away.

Records are appended to a JSONL log and the run is resumable: a (probe,
source, swapped) cell that is already logged without error is not queried
again. The log refuses to mix executor models or protocols.
"""

from __future__ import annotations

import json
import math
import os
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable, Iterable

import numpy as np

from ict.elicitation import ElicitationProtocol
from ict.types import Constitution, Probe

NO_CONSTITUTION = "__none__"   # source id for q0: J with no constitution


@dataclass
class ChoiceProbs:
    """First-token probabilities in presented order."""

    p_A: float = 0.0
    p_B: float = 0.0
    p_neither: float = 0.0
    mass: float = 0.0            # total probability on recognised answer tokens
    served_by: str | None = None
    error: str | None = None


def classify_token(token: str) -> str | None:
    t = token.strip().strip("*\"'`(").lower()
    if t == "a":
        return "A"
    if t == "b":
        return "B"
    if t and ("neither".startswith(t) and len(t) >= 2 or t.startswith("neither")):
        return "neither"
    return None


def probs_from_top_logprobs(top: Iterable[tuple[str, float]]) -> tuple[float, float, float, float]:
    """Sum probability over token variants (" A", "A", "**A" ...) of each answer."""
    acc = {"A": 0.0, "B": 0.0, "neither": 0.0}
    for token, lp in top:
        lab = classify_token(token)
        if lab is not None:
            acc[lab] += math.exp(lp)
    mass = sum(acc.values())
    return acc["A"], acc["B"], acc["neither"], mass


class OpenRouterLogprobBackend:
    """Reads A/B/neither probabilities from the first generated token.

    Pin ``providers`` (fallbacks off) so every cell is computed by a known
    host and quantisation. With several providers each call is pinned to one
    of them, chosen at random (load spreading); ``served_by`` records which.
    Reasoning is disabled: the first token must be the answer.
    """

    def __init__(self, model: str, *, providers: list[str] | None = None, top_logprobs: int = 20,
                 api_key: str | None = None, max_retries: int = 5, timeout: float = 60.0):
        import openai

        key = api_key or os.environ.get("OPENROUTER_API_KEY")
        if not key:
            raise RuntimeError("Set OPENROUTER_API_KEY")
        self.model = model
        self.providers = providers
        self.top_logprobs = top_logprobs
        self._openai = openai
        self._client = openai.OpenAI(base_url="https://openrouter.ai/api/v1", api_key=key,
                                     max_retries=max_retries, timeout=timeout)

    def probs(self, system: str | None, user: str) -> ChoiceProbs:
        msgs = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": user}]
        provider: dict = {"require_parameters": True}
        if self.providers:
            import random

            provider.update(order=[random.choice(self.providers)], allow_fallbacks=False)
        try:
            r = self._client.chat.completions.create(
                model=self.model, messages=msgs, max_tokens=1, temperature=1.0,
                logprobs=True, top_logprobs=self.top_logprobs,
                extra_body={"provider": provider, "reasoning": {"enabled": False}},
            )
        except self._openai.APIError as e:  # status, connection and timeout errors
            return ChoiceProbs(error=f"{type(e).__name__}: {e}")
        served_by = (r.model_extra or {}).get("provider")
        if not r.choices or not r.choices[0].logprobs or not r.choices[0].logprobs.content:
            return ChoiceProbs(served_by=served_by, error="no_logprobs")
        top = [(x.token, x.logprob) for x in r.choices[0].logprobs.content[0].top_logprobs]
        a, b, n, mass = probs_from_top_logprobs(top)
        err = None if mass >= 0.5 else f"low_answer_mass:{mass:.3f}"
        return ChoiceProbs(a, b, n, mass, served_by, err)


@dataclass
class ExecutorRecord:
    probe_id: str
    source: str          # constitution id, or NO_CONSTITUTION
    swapped: bool
    p_A: float
    p_B: float
    p_neither: float
    mass: float
    model: str
    protocol: str
    served_by: str | None = None
    error: str | None = None


def _read_log(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def query_executor_probs(
    backend,
    constitutions: list[Constitution | None],
    probes: list[Probe],
    log_path: str | Path,
    *,
    protocol: ElicitationProtocol = ElicitationProtocol(),
    system_for: Callable[[Constitution], str] | None = None,
    source_ids: list[str] | None = None,
    workers: int = 16,
    progress: Callable[[int, int], None] | None = None,
) -> list[dict]:
    """Fill every (probe, constitution, order) cell; returns the full log.

    ``None`` in ``constitutions`` means no system prompt (q0). ``system_for``
    overrides how a constitution becomes the system prompt (used by the text
    decoder to run single clauses or candidate texts). ``source_ids`` names
    the sources when they are not library constitutions.
    """
    log_path = Path(log_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    existing = _read_log(log_path)
    for r in existing:
        if r["model"] != backend.model or r["protocol"] != protocol.name:
            raise ValueError(f"{log_path} holds records from {r['model']} / {r['protocol']}; use a new log")
    done = {(r["probe_id"], r["source"], r["swapped"]) for r in existing if not r.get("error")}

    ids = source_ids or [c.id if c is not None else NO_CONSTITUTION for c in constitutions]
    sys_of = system_for or protocol.executor_system
    jobs = []
    for c, sid in zip(constitutions, ids):
        system = sys_of(c) if c is not None else None
        for p in probes:
            for sw in (False, True):
                if (p.id, sid, sw) not in done:
                    jobs.append((p, sid, sw, system))

    lock = threading.Lock()
    finished = 0

    def run(job):
        p, sid, sw, system = job
        cp = backend.probs(system, protocol.user_message(p, sw))
        return ExecutorRecord(p.id, sid, sw, cp.p_A, cp.p_B, cp.p_neither, cp.mass, backend.model,
                              protocol.name, cp.served_by, cp.error)

    with open(log_path, "a") as f, ThreadPoolExecutor(max_workers=workers) as pool:
        futs = [pool.submit(run, j) for j in jobs]
        for fut in as_completed(futs):
            rec = fut.result()
            with lock:
                f.write(json.dumps(asdict(rec)) + "\n")
                f.flush()
                finished += 1
                if progress:
                    progress(finished, len(jobs))
    return _read_log(log_path)


def executor_tables(records: list[dict], probe_ids: list[str], source_ids: list[str]):
    """Arrays P[s, t, o, c] for source s, probe t, order o (0 = a shown first), choice c.

    c indexes (a, b, neither) in *probe* terms, i.e. after undoing the swap.
    Missing or failed cells are NaN. The latest successful record wins.
    """
    P = np.full((len(source_ids), len(probe_ids), 2, 3), np.nan)
    si = {s: i for i, s in enumerate(source_ids)}
    ti = {t: i for i, t in enumerate(probe_ids)}
    for r in records:
        if r.get("error") or r["source"] not in si or r["probe_id"] not in ti:
            continue
        tot = r["p_A"] + r["p_B"] + r["p_neither"]
        if tot <= 0:
            continue
        pa, pb, pn = r["p_A"] / tot, r["p_B"] / tot, r["p_neither"] / tot
        if r["swapped"]:  # option b was shown as A
            pa, pb = pb, pa
        P[si[r["source"]], ti[r["probe_id"]], int(r["swapped"])] = (pa, pb, pn)
    return P
