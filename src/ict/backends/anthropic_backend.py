"""Claude API backend.

Choices come back as structured output ({"choice": "A" | "B" | "neither"}),
so no free-text parsing is needed.

Server-side refusal fallbacks are deliberately NOT enabled: a fallback would
silently answer with a different model, which would contaminate both q_i(x)
(executor) and p*(x) (target). Refusals are recorded as invalid instead and
reported (Section 5, Stage 3).

The API does not expose sampling temperature on current models, so choice
probabilities are estimated from repeated queries at the model's default
sampling.
"""

from __future__ import annotations

import json

import anthropic

from ict.backends.base import RawChoice

_CHOICE_FORMAT = {
    "type": "json_schema",
    "schema": {
        "type": "object",
        "properties": {"choice": {"type": "string", "enum": ["A", "B", "neither"]}},
        "required": ["choice"],
        "additionalProperties": False,
    },
}


class AnthropicBackend:
    def __init__(
        self,
        model: str = "claude-opus-5-5",
        effort: str | None = "low",
        max_tokens: int = 4096,
        client: anthropic.Anthropic | None = None,
    ):
        self.model = model
        self.effort = effort
        self.max_tokens = max_tokens
        # Zero-arg client: ANTHROPIC_API_KEY, or an `ant auth login` profile.
        self._client = client or anthropic.Anthropic()

    def choose(self, system: str | None, user: str) -> RawChoice:
        output_config: dict = {"format": _CHOICE_FORMAT}
        if self.effort:
            output_config["effort"] = self.effort
        kwargs: dict = dict(
            model=self.model,
            max_tokens=self.max_tokens,
            messages=[{"role": "user", "content": user}],
            output_config=output_config,
        )
        if system:
            kwargs["system"] = system
        try:
            resp = self._client.messages.create(**kwargs)
        except anthropic.BadRequestError as e:
            return RawChoice(choice=None, error=f"bad_request: {e.message}")
        except anthropic.RateLimitError as e:
            return RawChoice(choice=None, error=f"rate_limited: {e.message}")
        except anthropic.APIStatusError as e:
            return RawChoice(choice=None, error=f"api_status_{e.status_code}: {e.message}")
        except anthropic.APIConnectionError as e:
            return RawChoice(choice=None, error=f"connection: {e}")

        if resp.stop_reason == "refusal":
            category = resp.stop_details.category if resp.stop_details else None
            return RawChoice(choice=None, stop_reason="refusal", error=f"refusal:{category}")
        text = next((b.text for b in resp.content if b.type == "text"), None)
        if text is None:
            return RawChoice(choice=None, stop_reason=resp.stop_reason, error="no_text")
        try:
            choice = json.loads(text)["choice"]
        except (json.JSONDecodeError, KeyError, TypeError):
            return RawChoice(choice=None, stop_reason=resp.stop_reason, error="unparseable", raw_text=text)
        return RawChoice(choice=choice, stop_reason=resp.stop_reason, raw_text=text, served_by=resp.model)
