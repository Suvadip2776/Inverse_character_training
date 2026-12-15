"""OpenRouter backend for open-weight models (Qwen, DeepSeek, Gemma, gpt-oss, Mistral, ...).

OpenRouter exposes an OpenAI-compatible chat API, so this uses the ``openai``
SDK pointed at https://openrouter.ai/api/v1. The key is read from
``OPENROUTER_API_KEY``.

Measurement hygiene, because the same model id can be served by several
hosting providers (different hardware, quantization, inference stacks):

* Model fallbacks are never used: only the requested model answers.
* ``providers=[...]`` pins hosting providers in that order and turns provider
  fallbacks off, so every answer comes from the listed hosts. Unpinned runs
  may be routed to different hosts from query to query.
* The provider that actually answered is recorded on every query
  (``served_by``), so routing can be audited afterwards.
* Temperature is set explicitly (default 1.0, the model's own distribution)
  instead of relying on per-provider defaults.

Structured output (a JSON schema with an A/B/neither enum) is requested by
default, with ``require_parameters`` so routing only picks providers that
honour it. Models without structured output: pass ``structured=False``; the
answer is then parsed from text.
"""

from __future__ import annotations

import json
import os

import openai

from ict.backends.base import RawChoice
from ict.elicitation import parse_choice_text

OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"

_RESPONSE_FORMAT = {
    "type": "json_schema",
    "json_schema": {
        "name": "pairwise_choice",
        "strict": True,
        "schema": {
            "type": "object",
            "properties": {"choice": {"type": "string", "enum": ["A", "B", "neither"]}},
            "required": ["choice"],
            "additionalProperties": False,
        },
    },
}


class OpenRouterBackend:
    def __init__(
        self,
        model: str,
        *,
        structured: bool = True,
        temperature: float | None = 1.0,
        max_tokens: int = 2048,
        providers: list[str] | None = None,
        reasoning: dict | None = None,
        api_key: str | None = None,
        max_retries: int = 5,
        timeout: float = 120.0,
    ):
        if not model:
            raise ValueError("OpenRouter needs a model id, e.g. openrouter:qwen/qwen3.6-27b")
        key = api_key or os.environ.get("OPENROUTER_API_KEY")
        if not key:
            raise RuntimeError("Set OPENROUTER_API_KEY to use the OpenRouter backend")
        self.model = model
        self.structured = structured
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.providers = providers
        self.reasoning = reasoning
        self._client = openai.OpenAI(
            base_url=OPENROUTER_BASE_URL, api_key=key, max_retries=max_retries, timeout=timeout
        )

    def _extra_body(self) -> dict:
        provider: dict = {}
        if self.structured:
            provider["require_parameters"] = True
        if self.providers:
            provider["order"] = list(self.providers)
            provider["allow_fallbacks"] = False
        body: dict = {}
        if provider:
            body["provider"] = provider
        if self.reasoning is not None:
            body["reasoning"] = self.reasoning
        return body

    def choose(self, system: str | None, user: str) -> RawChoice:
        messages = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": user}]
        kwargs: dict = dict(
            model=self.model,
            messages=messages,
            max_tokens=self.max_tokens,
            extra_body=self._extra_body(),
        )
        if self.temperature is not None:   # None: send none (models that reject it sample at their default)
            kwargs["temperature"] = self.temperature
        if self.structured:
            kwargs["response_format"] = _RESPONSE_FORMAT
        try:
            resp = self._client.chat.completions.create(**kwargs)
        except openai.BadRequestError as e:
            return RawChoice(choice=None, error=f"bad_request: {e.message}")
        except openai.RateLimitError as e:
            return RawChoice(choice=None, error=f"rate_limited: {e.message}")
        except openai.APIStatusError as e:
            return RawChoice(choice=None, error=f"api_status_{e.status_code}: {e.message}")
        except openai.APIConnectionError as e:
            return RawChoice(choice=None, error=f"connection: {e}")

        served_by = (resp.model_extra or {}).get("provider")
        # OpenRouter can return HTTP 200 with an error payload and no choices.
        if not resp.choices:
            err = (resp.model_extra or {}).get("error")
            return RawChoice(choice=None, error=f"no_choices: {err}", served_by=served_by)
        c = resp.choices[0]
        text = c.message.content
        finish = c.finish_reason
        if getattr(c.message, "refusal", None):
            return RawChoice(choice=None, stop_reason=finish, error="refusal", raw_text=c.message.refusal,
                             served_by=served_by)
        choice = None
        if text and self.structured:
            try:
                choice = json.loads(text)["choice"]
            except (json.JSONDecodeError, KeyError, TypeError):
                choice = None
        if choice is None:
            choice = parse_choice_text(text)
        if choice not in ("A", "B", "neither"):
            return RawChoice(choice=None, stop_reason=finish, error="unparseable", raw_text=text,
                             served_by=served_by)
        return RawChoice(choice=choice, stop_reason=finish, raw_text=text, served_by=served_by)
