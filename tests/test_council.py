"""Council engine tests with a fake streamer (no network)."""

import json
import threading

import pytest

from ict.council.engine import Council, parse_review

PANEL = ["lab1/model-x", "lab2/model-y", "lab3/model-z"]


class FakeStreamer:
    def __init__(self):
        self.calls = []
        self.lock = threading.Lock()

    def stream(self, model, system, user, max_tokens, effort, cancel):
        with self.lock:
            self.calls.append({"model": model, "system": system, "user": user, "max_tokens": max_tokens})
        yield "provider", "FakeHost"
        yield "reasoning", "thinking..."
        if "Consensus plan under review" in user:
            text = f"Review by {model}.\n\n```json\n{{\"verdict\": \"endorse\", \"score\": 8, \"required_changes\": []}}\n```"
        elif "Consensus research plan v" in user:
            text = "# Consensus research plan\n\n1. Agreed method [unanimous]"
        else:
            text = f"Position of {model}."
        for i in range(0, len(text), 7):
            yield "content", text[i:i + 7]
        yield "finish", "stop"
        yield "usage", {"cost": 0.01, "completion_tokens": 100}


def make(tmp_path, **kw):
    fake = FakeStreamer()
    c = Council(tmp_path / "data", streamer_factory=lambda: fake,
                pricing=lambda: {m: (1e-6, 1e-6) for m in PANEL}, **kw)
    return c, fake


def run(c, did):
    c.run_pending(did).join()


def test_full_cycle_and_anonymity(tmp_path):
    c, fake = make(tmp_path)
    d = c.create("t", "Brief text", PANEL, PANEL[0], budget_usd=5)
    run(c, d.id)
    assert all(x.status == "done" for x in d.rounds[0].contributions)
    assert d.rounds[0].contributions[0].content == "Position of lab1/model-x."
    assert d.rounds[0].contributions[0].served_by == "FakeHost"

    c.add_round(d.id, "debate", pi_note="Focus on convexity")
    run(c, d.id)
    debate_calls = [x for x in fake.calls if "debate round 1" in x["user"]]
    assert len(debate_calls) == 3
    for call in debate_calls:
        assert "Focus on convexity" in call["user"]
        # Other panelists appear only by label; their own content mentions model names, so check headers.
        assert "## Panelist" in call["user"]
        assert call["system"].startswith("You are Panelist")
    a_call = next(x for x in debate_calls if x["model"] == PANEL[0])
    assert "## Panelist A" not in a_call["user"]  # never shown to itself as an "other"

    with pytest.raises(ValueError):
        c.add_round(d.id, "review")  # no synthesis yet
    c.add_round(d.id, "synthesis")
    run(c, d.id)
    assert d.rounds[-1].contributions[0].label == "Moderator"
    c.add_round(d.id, "review")
    run(c, d.id)
    conv = c.convergence(d)
    assert conv[-1]["endorse"] == 3 and conv[-1]["mean_score"] == 8
    assert abs(d.spent - 0.01 * (3 + 3 + 1 + 3)) < 1e-9

    # Persistence: a fresh engine reloads the same state.
    c2, _ = make(tmp_path)
    d2 = c2.debates[d.id]
    assert len(d2.rounds) == 4 and d2.rounds[-1].contributions[0].review["score"] == 8
    assert "PI note" in c2.export_markdown(d.id)


def test_seeding_skips_truncated_and_missing(tmp_path):
    seed = tmp_path / "seed"
    seed.mkdir()
    (seed / "lab1__model-x.md").write_text("# lab1/model-x\n\nServed by: H; finish: stop; 1 s\n\n---\n\nSaved answer X")
    (seed / "lab2__model-y.md").write_text("Saved answer Y (cut off")
    (seed / "_meta.json").write_text(json.dumps([
        {"model": "lab1/model-x", "finish_reason": "stop", "usage": {"cost": 0.5}},
        {"model": "lab2/model-y", "finish_reason": "length", "usage": {"cost": 0.4}},
    ]))
    c, fake = make(tmp_path)
    d = c.create("t", "b", PANEL, PANEL[0], budget_usd=5, seed_dir=str(seed))
    x, y, z = d.rounds[0].contributions
    assert x.status == "done" and x.content == "Saved answer X" and x.cost == 0.5
    assert y.status == "queued" and z.status == "queued"
    run(c, d.id)
    assert {call["model"] for call in fake.calls} == {"lab2/model-y", "lab3/model-z"}


def test_budget_guard_and_limits(tmp_path):
    c, fake = make(tmp_path, limits=lambda: {PANEL[0]: 1000})
    d = c.create("t", "b" * 40000, PANEL, PANEL[0], budget_usd=0.001)
    with pytest.raises(RuntimeError):
        c.run_pending(d.id)
    run_t = c.run_pending(d.id, force=True)
    run_t.join()
    by_model = {call["model"]: call["max_tokens"] for call in fake.calls}
    assert by_model[PANEL[0]] == 1000 and by_model[PANEL[1]] == 64000


def test_parse_review():
    ok = parse_review('text\n```json\n{"verdict": "reject", "score": 12, "required_changes": ["x"]}\n```')
    assert ok == {"verdict": "reject", "score": 10, "required_changes": ["x"]}
    assert parse_review("no json") is None
    assert parse_review('```json\n{"verdict": "maybe"}\n```') is None
    two = parse_review('```json\n{"verdict": "reject"}\n```\n```json\n{"verdict": "endorse", "score": 7}\n```')
    assert two["verdict"] == "endorse"


def test_chat_targets_conversation_and_prompt_view(tmp_path):
    from ict.council.engine import MODERATOR, BudgetError

    c, fake = make(tmp_path)
    d = c.create("t", "Brief text", PANEL, PANEL[0], budget_usd=5)
    run(c, d.id)

    # Chat to one panelist plus the moderator.
    c.send(d.id, "chat", "Is the mixture convex?", [PANEL[1], MODERATOR])
    while c.is_busy(d.id):
        pass
    rnd = d.rounds[-1]
    assert rnd.kind == "chat" and [x.label for x in rnd.contributions] == ["Panelist B", "Moderator"]
    calls = fake.calls[-2:]
    mod_call = next(x for x in calls if "moderator of an expert" in x["system"])
    assert "Panelists' latest full positions" in mod_call["user"]
    b_call = next(x for x in calls if x["model"] == PANEL[1] and "moderator" not in x["system"])
    assert "Your own latest full position" in b_call["user"] and "Is the mixture convex?" in b_call["user"]
    assert b_call["max_tokens"] == 16000  # chat limit, not the round limit

    # The next chat turn sees the previous one as conversation.
    c.send(d.id, "chat", "Follow-up question", None)
    while c.is_busy(d.id):
        pass
    last = fake.calls[-1]["user"]
    assert "Recent conversation" in last and "**PI:** Is the mixture convex?" in last
    assert len(d.rounds[-1].contributions) == 3  # default: whole panel, no moderator

    # Chat messages are conversation, not standing notes.
    assert c._notes(d, len(d.rounds)) == []

    # Exact prompt is reproducible.
    cid = d.rounds[-1].contributions[0].id
    p = c.prompt_for(d.id, cid)
    assert "Follow-up question" in p["user"] and p["system"].startswith("You are Panelist A")

    # Empty chat and unknown targets are refused.
    with pytest.raises(ValueError):
        c.send(d.id, "chat", "   ", None)
    with pytest.raises(ValueError):
        c.send(d.id, "chat", "hi", ["not/on-panel"])

    # Budget: refused before anything is added.
    d.budget_usd = d.spent + 1e-9
    n = len(d.rounds)
    with pytest.raises(BudgetError):
        c.send(d.id, "debate", None, None)
    assert len(d.rounds) == n


def test_skip_pending(tmp_path):
    c, fake = make(tmp_path)
    d = c.create("t", "b", PANEL, PANEL[0], budget_usd=5)
    with pytest.raises(RuntimeError):
        c.add_round(d.id, "debate")  # opening still pending
    c.skip_pending(d.id)
    assert all(x.status == "skipped" for x in d.rounds[0].contributions)
    assert c.pending(d) == []
    c.add_round(d.id, "debate")


class _HangingStream:
    """Yields one chunk, then blocks (like keep-alives with no tokens) until closed."""

    def __init__(self):
        from types import SimpleNamespace as NS
        self._closed = threading.Event()
        delta = NS(content="partial", reasoning=None, model_extra={})
        self._first = NS(model_extra={}, choices=[NS(delta=delta, finish_reason=None)], usage=None)

    def __iter__(self):
        yield self._first
        self._closed.wait(10)
        raise ConnectionError("stream closed")

    def close(self):
        self._closed.set()


def _streamer_with(stream, **kw):
    from types import SimpleNamespace as NS
    from ict.council.engine import OpenRouterStreamer

    s = object.__new__(OpenRouterStreamer)
    s.stall_seconds, s.max_seconds = kw.get("stall", 1.5), kw.get("max", 60)
    s._client = NS(chat=NS(completions=NS(create=lambda **_: stream)))
    return s


def test_watchdog_stops_stalled_stream():
    import time as _t
    from ict.council.engine import StreamStalled

    s = _streamer_with(_HangingStream(), stall=1.5)
    t0 = _t.time()
    got = []
    with pytest.raises(StreamStalled, match="no new tokens"):
        for kind, val in s.stream("m", "sys", "u", 100, "low", threading.Event()):
            got.append((kind, val))
    assert ("content", "partial") in got and _t.time() - t0 < 6


def test_watchdog_honours_stop():
    import time as _t

    cancel = threading.Event()
    s = _streamer_with(_HangingStream(), stall=30)
    threading.Timer(0.5, cancel.set).start()
    t0 = _t.time()
    list(s.stream("m", "sys", "u", 100, "low", cancel))  # returns quietly when stopped
    assert _t.time() - t0 < 4
