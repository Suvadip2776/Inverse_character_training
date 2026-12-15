"""Model council engine: the PI and several LLMs discuss a research brief, persisted to disk.

A debate is a list of rounds. Kinds:

* ``opening``: each panelist answers the brief independently (can be seeded
  from saved consultation answers).
* ``chat``: the PI sends a message to some or all members (or the moderator);
  each replies briefly. Replies run in parallel and do not see each other.
* ``debate``: each panelist sees the others' latest full positions, anonymised,
  and concedes / contests / revises.
* ``synthesis``: the moderator writes a consensus plan.
* ``review``: each panelist scores the latest plan (verdict + 1-10 + changes).

Model calls go through a ``Streamer`` (OpenRouter by default; tests inject a
fake). Each debate is saved as ``<data_dir>/<id>/debate.json`` after every
state change; a live event log lets the UI stream tokens. Prompts are rebuilt
deterministically from earlier rounds, so the exact prompt behind any reply can
be shown later.
"""

from __future__ import annotations

import json
import os
import re
import threading
import time
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable, Iterator, Protocol

from ict.council import prompts

LABELS = [f"Panelist {c}" for c in "ABCDEFGHIJKLMNOPQRSTUVWXYZ"]
KINDS = ("opening", "chat", "debate", "synthesis", "review")
MODERATOR = "moderator"          # target name for the moderator in chat rounds
CONVERSATION_TURNS = 8           # chat turns included as context
REPLY_CHARS_IN_CONTEXT = 3000    # truncation of each chat reply inside later prompts
OPEN = ("queued", "error", "stopped")


# --------------------------------------------------------------------------- data


@dataclass
class Contribution:
    id: str
    model: str
    label: str                       # "Panelist A" / "Moderator"
    status: str = "queued"           # queued | running | done | error | stopped | skipped
    content: str = ""
    reasoning: str = ""
    error: str | None = None
    served_by: str | None = None
    usage: dict | None = None
    cost: float = 0.0
    started: float | None = None
    finished: float | None = None
    seeded_from: str | None = None   # path, when imported from a saved answer
    review: dict | None = None       # parsed verdict/score/required_changes


@dataclass
class Round:
    index: int
    kind: str
    pi_note: str | None              # for chat rounds: the PI's message
    created: float
    contributions: list[Contribution] = field(default_factory=list)
    targets: list[str] | None = None  # chat rounds: model ids and/or "moderator"


@dataclass
class Debate:
    id: str
    title: str
    brief: str
    panel: list[str]
    moderator: str
    budget_usd: float
    effort: str = "high"
    max_tokens: int = 64000
    chat_effort: str = "medium"
    chat_max_tokens: int = 16000
    created: float = field(default_factory=time.time)
    rounds: list[Round] = field(default_factory=list)

    @property
    def spent(self) -> float:
        return sum(c.cost for r in self.rounds for c in r.contributions)

    def label_of(self, model: str) -> str:
        return LABELS[self.panel.index(model)]

    def to_dict(self) -> dict:
        d = asdict(self)
        d["spent"] = self.spent
        return d

    @staticmethod
    def from_dict(d: dict) -> "Debate":
        d = dict(d)
        d.pop("spent", None)
        rounds = [Round(**{**r, "contributions": [Contribution(**c) for c in r["contributions"]]})
                  for r in d.pop("rounds")]
        return Debate(**d, rounds=rounds)


# --------------------------------------------------------------------------- model access


class Streamer(Protocol):
    def stream(self, model: str, system: str, user: str, max_tokens: int, effort: str,
               cancel: threading.Event) -> Iterator[tuple[str, object]]:
        """Yield ("content", str), ("reasoning", str), ("provider", str), ("finish", str), ("usage", dict)."""


class StreamStalled(RuntimeError):
    pass


class OpenRouterStreamer:
    """Streams from OpenRouter with a watchdog.

    OpenRouter sends keep-alive comments while a model reasons, so the HTTP read
    timeout alone never fires on a stalled generation. A watchdog thread closes
    the stream when no token has arrived for `stall_seconds`, when the reply has
    run for `max_seconds`, or as soon as the user cancels.
    """

    def __init__(self, api_key: str | None = None, stall_seconds: float = 240, max_seconds: float = 1800):
        import openai

        key = api_key or os.environ.get("OPENROUTER_API_KEY")
        if not key:
            raise RuntimeError("Set OPENROUTER_API_KEY")
        self.stall_seconds, self.max_seconds = stall_seconds, max_seconds
        self._client = openai.OpenAI(base_url="https://openrouter.ai/api/v1", api_key=key,
                                     timeout=openai.Timeout(stall_seconds, connect=30.0), max_retries=1)

    def stream(self, model, system, user, max_tokens, effort, cancel):
        s = self._client.chat.completions.create(
            model=model,
            messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
            max_tokens=max_tokens,
            stream=True,
            extra_body={"reasoning": {"effort": effort}, "usage": {"include": True}},
        )
        t0 = last = time.time()
        reason: list[str] = []
        done = threading.Event()

        def watchdog():
            while not done.wait(1.0):
                now = time.time()
                why = ("stopped by you" if cancel.is_set()
                       else f"no new tokens for {self.stall_seconds:.0f} s" if now - last > self.stall_seconds
                       else f"exceeded {self.max_seconds / 60:.0f} minutes" if now - t0 > self.max_seconds
                       else None)
                if why:
                    reason.append(why)
                    try:
                        s.close()  # unblocks the reading thread
                    except Exception:
                        pass
                    return

        threading.Thread(target=watchdog, daemon=True).start()
        try:
            for chunk in s:
                last = time.time()
                if cancel.is_set():
                    return
                extra = chunk.model_extra or {}
                if extra.get("provider"):
                    yield "provider", extra["provider"]
                if chunk.choices:
                    delta = chunk.choices[0].delta
                    r = getattr(delta, "reasoning", None) or (delta.model_extra or {}).get("reasoning")
                    if r:
                        yield "reasoning", r
                    if delta.content:
                        yield "content", delta.content
                    if chunk.choices[0].finish_reason:
                        yield "finish", chunk.choices[0].finish_reason
                if chunk.usage:
                    yield "usage", chunk.usage.model_dump()
        except Exception:
            if reason and not cancel.is_set():
                raise StreamStalled(reason[0]) from None
            if not cancel.is_set():
                raise
        finally:
            done.set()
            s.close()
        if reason and not cancel.is_set():
            raise StreamStalled(reason[0])


# --------------------------------------------------------------------------- helpers

_JSON_BLOCK = re.compile(r"```json\s*(\{.*?\})\s*```", re.DOTALL)


def parse_review(text: str) -> dict | None:
    """Last fenced JSON block -> {verdict, score, required_changes}; None if absent or malformed."""
    blocks = _JSON_BLOCK.findall(text or "")
    if not blocks:
        return None
    try:
        d = json.loads(blocks[-1])
    except json.JSONDecodeError:
        return None
    verdict = d.get("verdict")
    if verdict not in ("endorse", "endorse_with_amendments", "reject"):
        return None
    try:
        score = max(1, min(10, int(d.get("score"))))
    except (TypeError, ValueError):
        score = None
    changes = d.get("required_changes") or []
    return {"verdict": verdict, "score": score,
            "required_changes": [str(c) for c in changes] if isinstance(changes, list) else [str(changes)]}


def strip_seed_header(text: str) -> str:
    """Drop the '# model / Served by ... / ---' header written by scripts/consult_models.py."""
    m = re.match(r"^# [^\n]*\n\nServed by:[^\n]*\n\n---\n\n", text)
    return text[m.end():] if m else text


def approx_tokens(text: str) -> int:
    return len(text) // 4 + 1


def _clip(text: str, n: int) -> str:
    text = text.strip()
    return text if len(text) <= n else text[:n].rstrip() + " […]"


class BudgetError(RuntimeError):
    def __init__(self, quote: dict):
        self.quote = quote
        super().__init__(f"Estimated ${quote['estimate_usd']:.2f} would exceed the budget "
                         f"(${quote['spent_usd']:.2f} of ${quote['budget_usd']:.2f} spent)")


# --------------------------------------------------------------------------- engine


class Council:
    def __init__(self, data_dir: str | Path, streamer_factory: Callable[[], Streamer] = OpenRouterStreamer,
                 pricing: Callable[[], dict[str, tuple[float, float]]] | None = None,
                 limits: Callable[[], dict[str, int]] | None = None):
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self._streamer_factory = streamer_factory
        self._streamer: Streamer | None = None
        self._pricing = pricing or (lambda: {})
        self._limits = limits or (lambda: {})
        self._lock = threading.RLock()
        self.debates: dict[str, Debate] = {}
        self._events: dict[str, list[dict]] = {}
        self._cancel: dict[str, threading.Event] = {}
        self._busy: set[str] = set()
        self._load_all()

    # ---- persistence

    def _path(self, did: str) -> Path:
        return self.data_dir / did / "debate.json"

    def _load_all(self) -> None:
        for p in sorted(self.data_dir.glob("*/debate.json")):
            try:
                d = Debate.from_dict(json.loads(p.read_text()))
            except (json.JSONDecodeError, TypeError, KeyError):
                continue
            for r in d.rounds:  # anything mid-flight when the server stopped
                for c in r.contributions:
                    if c.status == "running":
                        c.status, c.error = "stopped", "server restarted"
            self.debates[d.id] = d
            self._events[d.id] = []

    def save(self, d: Debate) -> None:
        with self._lock:
            p = self._path(d.id)
            p.parent.mkdir(parents=True, exist_ok=True)
            tmp = p.with_suffix(".tmp")
            tmp.write_text(json.dumps(d.to_dict(), indent=1))
            tmp.replace(p)

    # ---- events

    def emit(self, did: str, ev: dict) -> None:
        with self._lock:
            log = self._events.setdefault(did, [])
            log.append({**ev, "seq": len(log)})

    def event_count(self, did: str) -> int:
        with self._lock:
            return len(self._events.get(did, []))

    def events_since(self, did: str, seq: int) -> list[dict]:
        with self._lock:
            return list(self._events.get(did, [])[seq:])

    # ---- creation

    def create(self, title: str, brief: str, panel: list[str], moderator: str, budget_usd: float,
               effort: str = "high", max_tokens: int = 64000, seed_dir: str | None = None,
               chat_effort: str = "medium", chat_max_tokens: int = 16000) -> Debate:
        if not panel:
            raise ValueError("The panel needs at least one model")
        if len(set(panel)) != len(panel):
            raise ValueError("Duplicate panel models")
        d = Debate(id=time.strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:6], title=title.strip() or "Untitled",
                   brief=brief, panel=panel, moderator=moderator, budget_usd=budget_usd,
                   effort=effort, max_tokens=max_tokens, chat_effort=chat_effort, chat_max_tokens=chat_max_tokens)
        rnd = Round(index=0, kind="opening", pi_note=None, created=time.time())
        seed = Path(seed_dir) if seed_dir else None
        meta = {}
        if seed and (seed / "_meta.json").exists():
            meta = {m.get("model"): m for m in json.loads((seed / "_meta.json").read_text()) if isinstance(m, dict)}
        for m in panel:
            c = Contribution(id=uuid.uuid4().hex[:10], model=m, label=d.label_of(m))
            f = seed / f"{m.replace('/', '__')}.md" if seed else None
            truncated = meta.get(m, {}).get("finish_reason") == "length"
            if f and f.exists() and not truncated:
                c.content = strip_seed_header(f.read_text())
                c.status, c.seeded_from = "done", str(f)
                info = meta.get(m, {})
                c.served_by = info.get("served_by")
                c.usage = info.get("usage")
                c.cost = float((info.get("usage") or {}).get("cost") or 0.0)
            rnd.contributions.append(c)
        d.rounds.append(rnd)
        with self._lock:
            self.debates[d.id] = d
            self._events[d.id] = []
        self.save(d)
        return d

    def delete_round(self, did: str, index: int) -> None:
        d = self.debates[did]
        if did in self._busy:
            raise RuntimeError("A round is running")
        if index != len(d.rounds) - 1 or index == 0:
            raise ValueError("Only the latest non-opening round can be deleted")
        d.rounds.pop()
        self.save(d)
        self.emit(did, {"type": "refresh"})

    # ---- context for prompts

    def _notes(self, d: Debate, upto: int) -> list[str]:
        """Standing PI notes: notes attached to non-chat rounds before `upto` (the round's own note is passed separately)."""
        return [r.pi_note for r in d.rounds[:upto] if r.pi_note and r.kind != "chat"]

    def _conversation(self, d: Debate, before: int) -> list[tuple[str, list[tuple[str, str]]]]:
        turns = []
        for r in d.rounds[:before]:
            if r.kind == "chat" and r.pi_note:
                replies = [(c.label, _clip(c.content, REPLY_CHARS_IN_CONTEXT))
                           for c in r.contributions if c.status == "done" and c.content]
                turns.append((r.pi_note, replies))
        return turns[-CONVERSATION_TURNS:]

    def _latest_panel(self, d: Debate, before: int) -> dict[str, Contribution]:
        """Most recent finished opening/debate contribution of each panelist, from rounds before `before`."""
        out: dict[str, Contribution] = {}
        for r in d.rounds[:before]:
            if r.kind in ("opening", "debate"):
                for c in r.contributions:
                    if c.status == "done" and c.content:
                        out[c.model] = c
        return out

    def _latest_of(self, d: Debate, kind: str, before: int) -> Round | None:
        for r in reversed(d.rounds[:before]):
            if r.kind == kind:
                return r
        return None

    def _plan_and_reviews(self, d: Debate, before: int) -> tuple[str | None, list[tuple[str, str]]]:
        syn = self._latest_of(d, "synthesis", before)
        plan = None
        if syn and syn.contributions and syn.contributions[0].status == "done":
            plan = syn.contributions[0].content
        reviews: list[tuple[str, str]] = []
        rev = self._latest_of(d, "review", before)
        if rev and syn and rev.index > syn.index:
            reviews = [(c.label, c.content) for c in rev.contributions if c.status == "done"]
        return plan, reviews

    def build_prompt(self, d: Debate, rnd: Round, c: Contribution) -> tuple[str, str]:
        notes = self._notes(d, rnd.index)
        conv = self._conversation(d, rnd.index)
        note = rnd.pi_note if rnd.kind != "chat" else None
        if rnd.kind == "opening":
            return prompts.PANELIST_SYSTEM.format(label=c.label), prompts.opening(d.brief, notes, conv)
        if rnd.kind == "chat":
            latest = self._latest_panel(d, rnd.index)
            plan, _ = self._plan_and_reviews(d, rnd.index)
            if c.label == "Moderator":
                positions = [(o.label, o.content) for o in sorted(latest.values(), key=lambda o: o.label)]
                return prompts.MODERATOR_SYSTEM, prompts.chat(d.brief, notes, conv, "the moderator",
                                                              rnd.pi_note or "", None, plan, positions)
            own = latest.get(c.model)
            return (prompts.PANELIST_SYSTEM.format(label=c.label),
                    prompts.chat(d.brief, notes, conv, c.label, rnd.pi_note or "", own.content if own else None, plan))
        if rnd.kind == "debate":
            latest = self._latest_panel(d, rnd.index)
            own = latest.get(c.model)
            others = [(o.label, o.content) for m, o in sorted(latest.items(), key=lambda kv: kv[1].label)
                      if m != c.model]
            plan, reviews = self._plan_and_reviews(d, rnd.index)
            n = sum(1 for r in d.rounds[: rnd.index + 1] if r.kind == "debate")
            return (prompts.PANELIST_SYSTEM.format(label=c.label),
                    prompts.debate(d.brief, notes, n, own.content if own else None, others, plan, reviews, conv, note))
        if rnd.kind == "synthesis":
            latest = self._latest_panel(d, rnd.index)
            contribs = [(o.label, o.content) for o in sorted(latest.values(), key=lambda o: o.label)]
            plan, reviews = self._plan_and_reviews(d, rnd.index)
            version = sum(1 for r in d.rounds[: rnd.index + 1] if r.kind == "synthesis")
            return prompts.MODERATOR_SYSTEM, prompts.synthesis(d.brief, notes, version, contribs, plan, reviews,
                                                               conv, note)
        if rnd.kind == "review":
            plan, _ = self._plan_and_reviews(d, rnd.index)
            if not plan:
                raise ValueError("There is no finished plan to review")
            return (prompts.PANELIST_SYSTEM.format(label=c.label),
                    prompts.review(d.brief, notes, plan, c.label, conv, note))
        raise ValueError(f"Unknown round kind {rnd.kind}")

    def prompt_for(self, did: str, cid: str) -> dict:
        d = self.debates[did]
        for r in d.rounds:
            for c in r.contributions:
                if c.id == cid:
                    system, user = self.build_prompt(d, r, c)
                    note = None
                    if c.seeded_from:
                        note = ("This answer was imported from an earlier one-shot consultation, which sent the "
                                "brief alone as the user message, with no system prompt.")
                    return {"system": system, "user": user, "approx_tokens": approx_tokens(system + user),
                            "note": note}
        raise KeyError(cid)

    # ---- rounds

    def _effort_and_max(self, d: Debate, kind: str) -> tuple[str, int]:
        return (d.chat_effort, d.chat_max_tokens) if kind == "chat" else (d.effort, d.max_tokens)

    def _make_round(self, d: Debate, kind: str, pi_note: str | None, targets: list[str] | None) -> Round:
        if kind not in KINDS[1:]:
            raise ValueError(f"kind must be one of {KINDS[1:]}")
        note = (pi_note or "").strip() or None
        if kind == "review" and not self._plan_and_reviews(d, len(d.rounds))[0]:
            raise ValueError("Write a plan before asking for a review")
        rnd = Round(index=len(d.rounds), kind=kind, pi_note=note, created=time.time())
        new = lambda model, label: Contribution(id=uuid.uuid4().hex[:10], model=model, label=label)  # noqa: E731
        if kind == "chat":
            if not note:
                raise ValueError("A chat message cannot be empty")
            targets = list(dict.fromkeys(targets or d.panel))
            bad = [t for t in targets if t != MODERATOR and t not in d.panel]
            if bad:
                raise ValueError(f"Not on this panel: {bad}")
            rnd.targets = targets
            for m in d.panel:
                if m in targets:
                    rnd.contributions.append(new(m, d.label_of(m)))
            if MODERATOR in targets:
                rnd.contributions.append(new(d.moderator, "Moderator"))
        elif kind == "synthesis":
            rnd.contributions.append(new(d.moderator, "Moderator"))
        else:
            rnd.contributions.extend(new(m, d.label_of(m)) for m in d.panel)
        return rnd

    def add_round(self, did: str, kind: str, pi_note: str | None = None, targets: list[str] | None = None) -> Round:
        d = self.debates[did]
        if did in self._busy:
            raise RuntimeError("A round is already running")
        if self.pending(d):
            raise RuntimeError("Finish or skip the pending replies in the latest round first")
        rnd = self._make_round(d, kind, pi_note, targets)
        d.rounds.append(rnd)
        self.save(d)
        self.emit(did, {"type": "refresh"})
        return rnd

    def pending(self, d: Debate) -> list[Contribution]:
        return [c for c in d.rounds[-1].contributions if c.status in OPEN]

    def skip_pending(self, did: str) -> None:
        d = self.debates[did]
        if did in self._busy:
            raise RuntimeError("A round is running")
        for c in self.pending(d):
            c.status = "skipped"
        self.save(d)
        self.emit(did, {"type": "refresh"})

    # ---- cost

    def _estimate(self, d: Debate, rnd: Round, contribs: list[Contribution]) -> float:
        prices = self._pricing()
        _, max_tok = self._effort_and_max(d, rnd.kind)
        is_chat = rnd.kind == "chat"
        total = 0.0
        for c in contribs:
            pin, pout = prices.get(c.model, (0.0, 0.0))
            system, user = self.build_prompt(d, rnd, c)
            past = [x.usage.get("completion_tokens", 0) for r in d.rounds if (r.kind == "chat") == is_chat
                    for x in r.contributions if x.model == c.model and x.usage]
            out = max(past) if past else min(max_tok, 4000 if is_chat else 16000)
            total += approx_tokens(system + user) * pin + out * pout
        return total

    def estimate_new(self, did: str, kind: str, pi_note: str | None = None, targets: list[str] | None = None) -> dict:
        d = self.debates[did]
        note = pi_note if (kind != "chat" or (pi_note or "").strip()) else "…"
        rnd = self._make_round(d, kind, note, targets)
        return {"estimate_usd": self._estimate(d, rnd, rnd.contributions), "calls": len(rnd.contributions),
                "spent_usd": d.spent, "budget_usd": d.budget_usd}

    def quote(self, did: str) -> dict:
        d = self.debates[did]
        pend = self.pending(d)
        est = self._estimate(d, d.rounds[-1], pend) if pend else 0.0
        return {"pending": [c.model for c in pend], "estimate_usd": est, "calls": len(pend),
                "spent_usd": d.spent, "budget_usd": d.budget_usd}

    # ---- running

    def send(self, did: str, kind: str, pi_note: str | None = None, targets: list[str] | None = None,
             force: bool = False) -> dict:
        """Add a round and run it, unless the estimate would exceed the budget (then nothing is added)."""
        d = self.debates[did]
        if did in self._busy:
            raise RuntimeError("A round is already running")
        if self.pending(d):
            raise RuntimeError("Finish or skip the pending replies in the latest round first")
        est = self.estimate_new(did, kind, pi_note, targets)
        if not force and d.spent + est["estimate_usd"] > d.budget_usd:
            raise BudgetError(est)
        self.add_round(did, kind, pi_note, targets)
        self.run_pending(did, force=True)
        return est

    def run_pending(self, did: str, force: bool = False) -> threading.Thread:
        d = self.debates[did]
        with self._lock:
            if did in self._busy:
                raise RuntimeError("A round is already running")
            pend = self.pending(d)
            if not pend:
                raise ValueError("Nothing pending in the latest round")
            est = self._estimate(d, d.rounds[-1], pend)
            if not force and d.spent + est > d.budget_usd:
                raise BudgetError({"estimate_usd": est, "calls": len(pend), "spent_usd": d.spent,
                                   "budget_usd": d.budget_usd})
            self._busy.add(did)
            self._cancel[did] = threading.Event()
        t = threading.Thread(target=self._run_round, args=(d, d.rounds[-1], pend), daemon=True)
        t.start()
        return t

    def stop(self, did: str) -> None:
        ev = self._cancel.get(did)
        if ev:
            ev.set()

    def is_busy(self, did: str) -> bool:
        return did in self._busy

    def _run_round(self, d: Debate, rnd: Round, pend: list[Contribution]) -> None:
        try:
            if self._streamer is None:
                self._streamer = self._streamer_factory()
            threads = [threading.Thread(target=self._run_one, args=(d, rnd, c), daemon=True) for c in pend]
            for t in threads:
                t.start()
            for t in threads:
                t.join()
        except Exception as e:  # streamer construction failed (e.g. missing key)
            for c in pend:
                c.status, c.error = "error", str(e)
        finally:
            with self._lock:
                self._busy.discard(d.id)
            self.save(d)
            self.emit(d.id, {"type": "refresh"})

    def _run_one(self, d: Debate, rnd: Round, c: Contribution) -> None:
        cancel = self._cancel[d.id]
        c.status, c.content, c.reasoning, c.error, c.cost = "running", "", "", None, 0.0
        c.started, c.finished, c.usage, c.review, c.seeded_from = time.time(), None, None, None, None
        self.emit(d.id, {"type": "status", "cid": c.id, "status": c.status})
        last_save = time.time()
        try:
            system, user = self.build_prompt(d, rnd, c)
            effort, max_tok = self._effort_and_max(d, rnd.kind)
            max_tok = min(max_tok, self._limits().get(c.model) or max_tok)
            finish_length = False
            for kind, val in self._streamer.stream(c.model, system, user, max_tok, effort, cancel):
                if kind == "content":
                    c.content += val
                    self.emit(d.id, {"type": "delta", "cid": c.id, "text": val, "end": len(c.content)})
                elif kind == "reasoning":
                    c.reasoning += val
                    self.emit(d.id, {"type": "reasoning", "cid": c.id, "n": len(c.reasoning)})
                elif kind == "provider":
                    c.served_by = val
                elif kind == "finish":
                    finish_length = val == "length"
                elif kind == "usage":
                    c.usage = val
                    c.cost = float(val.get("cost") or 0.0)
                if time.time() - last_save > 10:
                    self.save(d)
                    last_save = time.time()
            c.status = "stopped" if cancel.is_set() else "done"
            if c.status == "stopped":
                c.error = "stopped by you"
            elif finish_length:
                c.error = "cut off: hit the output-token limit"
            elif not c.content.strip():
                c.status, c.error = "error", "the model returned no answer text"
        except Exception as e:  # network / API errors: keep partial text, mark error
            c.status, c.error = "error", f"{type(e).__name__}: {e}"
        c.finished = time.time()
        if rnd.kind == "review" and c.status == "done":
            c.review = parse_review(c.content)
        self.save(d)
        self.emit(d.id, {"type": "status", "cid": c.id, "status": c.status})

    # ---- convergence and export

    def convergence(self, d: Debate) -> list[dict]:
        out = []
        for r in d.rounds:
            if r.kind != "review":
                continue
            revs = [c.review for c in r.contributions if c.review]
            scores = [x["score"] for x in revs if x.get("score") is not None]
            out.append({
                "round": r.index,
                "n": len(revs),
                "endorse": sum(x["verdict"] == "endorse" for x in revs),
                "amend": sum(x["verdict"] == "endorse_with_amendments" for x in revs),
                "reject": sum(x["verdict"] == "reject" for x in revs),
                "mean_score": sum(scores) / len(scores) if scores else None,
            })
        return out

    def export_markdown(self, did: str) -> str:
        d = self.debates[did]
        names = {d.label_of(m): m for m in d.panel}
        lines = [f"# {d.title}", "", f"Debate `{d.id}` · spent ${d.spent:.2f}", "", "## Panel", ""]
        lines += [f"- {lab}: `{m}`" for lab, m in names.items()] + [f"- Moderator: `{d.moderator}`", ""]
        lines += ["## Brief", "", d.brief.strip(), ""]
        for r in d.rounds:
            lines += [f"## Round {r.index}: {r.kind}", ""]
            if r.pi_note:
                lines += [f"> **PI{' message' if r.kind == 'chat' else ' note'}:** {r.pi_note}", ""]
            for c in r.contributions:
                if c.status == "skipped":
                    continue
                lines += [f"### {c.label} (`{c.model}`), {c.status}", "", c.content.strip() or "_(empty)_", ""]
        return "\n".join(lines)
