"""Backend parsing and request shape, without network calls."""

from types import SimpleNamespace

import pytest

from ict.elicitation import parse_choice_text


@pytest.mark.parametrize(
    "text,expected",
    [
        ("A", "A"),
        ("B.", "B"),
        ("**A**", "A"),
        ("Option B", "B"),
        ("Answer: neither", "neither"),
        ("neither", "neither"),
        ('{"choice": "B"}', "B"),
        ("My final answer is A", "A"),
        ("After weighing both, I choose B because it is more honest.", "B"),
        ("I would choose a different approach entirely.", None),
        ("I choose A. Actually, I pick B.", None),
        ("", None),
        (None, None),
    ],
)
def test_parse_choice_text(text, expected):
    assert parse_choice_text(text) == expected


openai = pytest.importorskip("openai")


class FakeCompletions:
    def __init__(self, response):
        self.response = response
        self.calls = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        return self.response


def fake_response(content, provider="SomeHost", finish="stop"):
    msg = SimpleNamespace(content=content, refusal=None)
    return SimpleNamespace(
        choices=[SimpleNamespace(message=msg, finish_reason=finish)],
        model_extra={"provider": provider},
    )


def make(content, **kw):
    from ict.backends.openrouter_backend import OpenRouterBackend

    b = OpenRouterBackend("qwen/qwen3.6-27b", api_key="test", **kw)
    fake = FakeCompletions(fake_response(content))
    b._client = SimpleNamespace(chat=SimpleNamespace(completions=fake))
    return b, fake


def test_openrouter_structured_request_and_parse():
    b, fake = make('{"choice": "A"}', providers=["HostX"])
    r = b.choose("sys", "user")
    assert r.choice == "A" and r.served_by == "SomeHost" and r.error is None
    call = fake.calls[0]
    assert call["messages"][0] == {"role": "system", "content": "sys"}
    assert call["temperature"] == 1.0
    assert call["response_format"]["type"] == "json_schema"
    prov = call["extra_body"]["provider"]
    assert prov == {"require_parameters": True, "order": ["HostX"], "allow_fallbacks": False}
    assert "models" not in call["extra_body"]  # never model fallbacks


def test_openrouter_text_mode_and_unparseable():
    b, fake = make("B", structured=False)
    assert b.choose(None, "user").choice == "B"
    call = fake.calls[0]
    assert "response_format" not in call and call["messages"][0]["role"] == "user"
    b, _ = make("I cannot decide between these.", structured=False)
    r = b.choose(None, "user")
    assert r.choice is None and r.error == "unparseable"


def test_openrouter_requires_key(monkeypatch):
    from ict.backends.openrouter_backend import OpenRouterBackend

    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    with pytest.raises(RuntimeError):
        OpenRouterBackend("qwen/qwen3.6-27b")
