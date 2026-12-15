"""Chat backends that answer a pairwise choice question."""

from ict.backends.base import ChatBackend, RawChoice
from ict.backends.mock import FunctionBackend

__all__ = ["ChatBackend", "RawChoice", "FunctionBackend", "make_backend"]


def make_backend(spec: str, **kwargs) -> ChatBackend:
    """Build a backend from ``provider:model``.

    * ``anthropic:claude-opus-5-5``: Claude API (use this for Claude models)
    * ``openrouter:qwen/qwen3.6-27b``: open-weight models through OpenRouter

    Keyword arguments go to the backend's constructor; ones a backend does not
    take raise a TypeError.
    """
    provider, _, model = spec.partition(":")
    if provider == "anthropic":
        from ict.backends.anthropic_backend import AnthropicBackend

        return AnthropicBackend(model=model or "claude-opus-5-5", **kwargs)
    if provider == "openrouter":
        from ict.backends.openrouter_backend import OpenRouterBackend

        return OpenRouterBackend(model=model, **kwargs)
    raise ValueError(f"Unknown backend provider {provider!r}; available: anthropic, openrouter")
