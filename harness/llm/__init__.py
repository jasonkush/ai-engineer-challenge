"""Pluggable LLM backend.

`backend = AnthropicBackend() if has_api_key() else FakeBackend()` — the full
harness (state machine, audit, re-run, resume, hooks, sandbox) runs end-to-end
against either. The real backend is the sanctioned Anthropic SDK connection; the
fake backend is a deterministic offline oracle so the harness is verifiable with
no key and no cost.
"""

from .base import LLMBackend, LLMResult
from .fake_backend import FakeBackend

__all__ = ["LLMBackend", "LLMResult", "FakeBackend", "make_backend"]


def make_backend(model: str, *, base_url: str | None = None, api_key: str | None = None):
    """Return the live backend if a key is available, else the deterministic fake.

    A key is "available" if a real ANTHROPIC_API_KEY is set (SDK default) or an
    explicit gateway key is passed. `base_url` redirects the Messages API to any
    Anthropic-compatible endpoint (e.g. a LiteLLM gateway) without changing the
    call format.
    """

    from ..config import has_api_key

    if api_key or has_api_key():
        from .anthropic_backend import AnthropicBackend

        return AnthropicBackend(model=model, base_url=base_url, api_key=api_key)
    return FakeBackend()
