"""LLM backend interface.

Two operations cover everything the harness needs:

  parse(...)  -> a validated Pydantic artifact (structured output; the
                 validation-rules layer). Used by every expert + the auditor.
  stream(...) -> streamed text, returning the full string. Used by the
                 orchestrator's user-facing dialogue (PDF requires streaming).

Both accept a `fixture` callable: a deterministic producer of the same result.
The fake backend calls it to synthesize artifacts offline; the real backend
ignores it. (It used to serve as a defensive fallback when a live parse returned
nothing — but that silently substituted offline *stubs* for a real build and
reported it as a pass, so the live backend now raises `TruncatedGenerationError`
instead. See `anthropic_backend.parse`.)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, TypeVar

from pydantic import BaseModel

T = TypeVar("T", bound=BaseModel)


class TruncatedGenerationError(RuntimeError):
    """A live structured-output call returned no parsable artifact.

    Raised by the real backend when `parsed_output` is None — typically
    `stop_reason == "max_tokens"` (the JSON was truncated mid-stream). The harness
    used to fall back to the offline test fixture here, which masked a hard
    failure as a green build of `*-ok` stubs; now it surfaces so the orchestrator
    fails the step honestly instead.
    """

    def __init__(self, role: str, stop_reason: str | None) -> None:
        self.role = role
        self.stop_reason = stop_reason
        super().__init__(
            f"no parsable output for role={role!r} (stop_reason={stop_reason})"
        )


@dataclass
class LLMResult:
    text: str
    # Token usage if the backend reports it (real backend only).
    input_tokens: int = 0
    output_tokens: int = 0


class LLMBackend:
    """Abstract backend. Subclasses implement parse() and stream()."""

    name: str = "abstract"

    # Token usage of the most recent parse() call. The real backend overwrites
    # these from the API response; the offline backend leaves them at 0 (no
    # spend). The benchmark reads them straight after each parse to attribute
    # cost per case — the paper's cost-accuracy axis — without changing parse()'s
    # return type (every agent call relies on it returning just the artifact).
    last_input_tokens: int = 0
    last_output_tokens: int = 0

    def parse(
        self,
        *,
        role: str,
        system: str,
        user: str,
        schema: type[T],
        fixture: Callable[[], T] | None = None,
        temperature: float | None = None,
        think: bool = True,
    ) -> T:
        raise NotImplementedError

    def stream(
        self,
        *,
        role: str,
        system: str,
        user: str,
        on_text: Callable[[str], None] | None = None,
        fixture: Callable[[], str] | None = None,
        think: bool = True,
    ) -> LLMResult:
        raise NotImplementedError

    def web_search(self, *, query: str, max_uses: int = 5) -> str | None:
        """Run an Anthropic server-side web_search and return distilled text.

        Server-side tools run on Anthropic infra (no raw egress from this box),
        so this is the preferred research path when a live backend is available.
        Returns None when web search isn't available (e.g. the offline backend),
        which lets the caller fall back to the self-hosted proxy or offline stub.
        """

        return None
