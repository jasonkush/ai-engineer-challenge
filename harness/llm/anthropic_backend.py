"""Real Anthropic SDK backend.

Uses the sanctioned connection (the Anthropic SDK) for LLM servicing only — all
delegation/tracking/audit/re-run logic is the harness's own code.

API choices follow the current SDK surface:
  * structured artifacts via `client.messages.stream(..., output_format=Schema)`
    -> `get_final_message().parsed_output` (this is the validation-rules layer).
    Streaming (not `messages.parse`) so a high max_tokens is accepted — a large
    non-streaming request is refused by the SDK (>10-min worst-case guard).
  * adaptive thinking (`thinking={"type": "adaptive"}`) + per-role effort
    (`output_config={"effort": ...}`) on models that support it. Haiku rejects
    the `effort` param, so on Haiku thinking falls back to an explicit
    `budget_tokens` (see `_thinking_kwargs` / `config.THINKING_BUDGET_TOKENS`).
  * the orchestrator streams (`client.messages.stream()`), per the PDF
  * the ensemble judge runs at high `temperature` for self-consistency; thinking
    is disabled on those calls so temperature is honored
  * the stable system prompt is prompt-cached to cut cost across many calls

This module is import-guarded behind `has_api_key()` so the package imports and
the offline path runs without `anthropic` configured.
"""

from __future__ import annotations

from typing import Callable, TypeVar

from pydantic import BaseModel

from ..config import ROLE_EFFORT, THINKING_BUDGET_TOKENS
from ..logging_setup import get_logger
from .base import LLMBackend, LLMResult, TruncatedGenerationError

T = TypeVar("T", bound=BaseModel)

# Parse cap is generous: adaptive thinking spends from the same budget as the
# output, and truncation (stop_reason=max_tokens) means an unparsable artifact.
# Judges/small artifacts stop early, so a high cap costs nothing for them
# (max_tokens is a ceiling, not a target). We can set it this high only because
# parse() streams: a *non*-streaming request this large is refused by the SDK
# (>10-min worst case ⇒ max_tokens ≲ 21k). The implementer no longer emits full
# file bodies through this structured call — it produces a small manifest, then
# fills each file via raw stream() calls (see pipeline.implement_build) — so this
# cap comfortably covers every structured artifact the harness asks for.
_MAX_TOKENS = 32000
_STREAM_MAX_TOKENS = 16000
_SEARCH_MAX_TOKENS = 16000

# Anthropic server-side web tools. The 20260209 versions add dynamic filtering
# (Claude filters results before they hit the context window) and are supported
# on the models this harness targets (Haiku 4.5 default, Sonnet 4.6+/Fable 5).
# These run on Anthropic infra, so research needs no raw Docker egress — only the
# api.anthropic.com connection the SDK already uses.
_WEB_SEARCH_TOOL = {"type": "web_search_20260209", "name": "web_search"}
# A server-side tool loop caps at 10 turns and then returns stop_reason
# "pause_turn"; we resume a bounded number of times before giving up.
_MAX_PAUSE_CONTINUATIONS = 5


class AnthropicBackend(LLMBackend):
    name = "anthropic"

    def __init__(self, model: str, *, base_url: str | None = None, api_key: str | None = None) -> None:
        import anthropic  # imported lazily; only needed in live mode

        self.model = model
        # Pass base_url/api_key only when set, so the SDK's default env-based
        # resolution still applies for a plain direct-to-Anthropic run.
        client_kwargs: dict = {}
        if base_url:
            client_kwargs["base_url"] = base_url
        if api_key:
            client_kwargs["api_key"] = api_key
        self._client = anthropic.Anthropic(**client_kwargs)
        self._log = get_logger("anthropic")

    def _effort(self, role: str) -> str:
        return ROLE_EFFORT.get(role, "medium")

    def _supports_effort(self) -> bool:
        # Haiku rejects the `effort` output_config knob (see module docstring).
        return "haiku" not in self.model.lower()

    def _thinking_kwargs(self, role: str) -> dict:
        """Thinking config for a role: adaptive+effort where supported, else an
        explicit token budget sized off the same low/medium/high level."""

        effort = self._effort(role)
        if self._supports_effort():
            return {"thinking": {"type": "adaptive"}, "output_config": {"effort": effort}}
        return {"thinking": {"type": "enabled", "budget_tokens": THINKING_BUDGET_TOKENS[effort]}}

    def _system_blocks(self, system: str) -> list[dict]:
        # Cache the stable system prompt prefix (PLAN §5 build notes).
        return [{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}]

    def _stream_parse(self, kwargs: dict) -> tuple[object | None, str | None]:
        """Run one streaming structured call; return (parsed_output, stop_reason).

        Streaming rather than messages.parse(): streaming has no 10-minute server
        cap, so a high max_tokens is accepted (a large non-streaming request is
        refused). get_final_message() drains the stream and returns a
        ParsedMessage with .parsed_output.
        """

        with self._client.messages.stream(**kwargs) as stream:
            response = stream.get_final_message()
        usage = getattr(response, "usage", None)
        self.last_input_tokens = getattr(usage, "input_tokens", 0) or 0
        self.last_output_tokens = getattr(usage, "output_tokens", 0) or 0
        return getattr(response, "parsed_output", None), getattr(response, "stop_reason", None)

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
        base_kwargs: dict = dict(
            model=self.model,
            max_tokens=_MAX_TOKENS,
            system=self._system_blocks(system),
            messages=[{"role": "user", "content": user}],
            output_format=schema,
        )
        kwargs = dict(base_kwargs)
        thinking_enabled = False
        if temperature is not None:
            # Judge self-consistency: honor temperature, so disable thinking.
            kwargs["temperature"] = temperature
            kwargs["thinking"] = {"type": "disabled"}
        elif think:
            kwargs.update(self._thinking_kwargs(role))
            thinking_enabled = True

        parsed, stop = self._stream_parse(kwargs)

        # Truncation recovery: adaptive thinking spends from the *same* token
        # budget as the structured output, so a max_tokens stop usually means
        # thinking ate the budget before the JSON closed. Retry once with
        # thinking disabled so the whole budget goes to the artifact.
        if parsed is None and stop == "max_tokens" and thinking_enabled:
            self._log.warning(
                "parse truncated for role=%s (stop_reason=max_tokens); "
                "retrying once with thinking disabled",
                role,
            )
            retry = dict(base_kwargs)
            retry["thinking"] = {"type": "disabled"}
            parsed, stop = self._stream_parse(retry)

        if parsed is None:
            # No silent fixture fallback: substituting offline stubs here masked a
            # hard failure as a green build. Surface it so the orchestrator fails
            # the step honestly. Log the stop_reason so truncation isn't silent.
            self._log.warning(
                "parse returned no output for role=%s (stop_reason=%s)", role, stop
            )
            raise TruncatedGenerationError(role=role, stop_reason=stop)
        return parsed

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
        chunks: list[str] = []
        kwargs: dict = dict(
            model=self.model,
            max_tokens=_STREAM_MAX_TOKENS,
            system=self._system_blocks(system),
            messages=[{"role": "user", "content": user}],
        )
        if think:
            kwargs.update(self._thinking_kwargs(role))
        with self._client.messages.stream(**kwargs) as stream:
            for text in stream.text_stream:
                chunks.append(text)
                if on_text:
                    on_text(text)
            final = stream.get_final_message()
        usage = getattr(final, "usage", None)
        return LLMResult(
            text="".join(chunks),
            input_tokens=getattr(usage, "input_tokens", 0) or 0,
            output_tokens=getattr(usage, "output_tokens", 0) or 0,
        )

    def web_search(self, *, query: str, max_uses: int = 5) -> str | None:
        """Run the Anthropic server-side web_search tool and distill the answer.

        Issues a single Messages call with the web_search tool enabled and lets
        the server run its search loop; on `pause_turn` (the server hit its
        per-request tool-iteration cap) we resume by re-sending the accumulated
        turn, bounded by _MAX_PAUSE_CONTINUATIONS. The returned string is the
        concatenation of the model's text blocks — a distilled summary with
        inline citations, not a raw page dump.
        """

        system = (
            "You are a research assistant. Use web_search to find current, "
            "relevant information for the query, then reply with a concise, "
            "well-organized summary of what you found. Prefer primary sources "
            "and cite them inline."
        )
        tool = dict(_WEB_SEARCH_TOOL)
        if max_uses:
            tool["max_uses"] = max_uses
        messages: list[dict] = [{"role": "user", "content": query}]

        response = None
        for _ in range(_MAX_PAUSE_CONTINUATIONS):
            response = self._client.messages.create(
                model=self.model,
                max_tokens=_SEARCH_MAX_TOKENS,
                system=self._system_blocks(system),
                messages=messages,
                tools=[tool],
            )
            if getattr(response, "stop_reason", None) != "pause_turn":
                break
            # Server paused mid-loop; re-send the turn so it resumes (no extra
            # user message — the trailing server_tool_use signals continuation).
            messages.append({"role": "assistant", "content": response.content})

        if response is None:
            return None
        usage = getattr(response, "usage", None)
        self.last_input_tokens = getattr(usage, "input_tokens", 0) or 0
        self.last_output_tokens = getattr(usage, "output_tokens", 0) or 0
        parts = [
            block.text
            for block in getattr(response, "content", [])
            if getattr(block, "type", None) == "text" and getattr(block, "text", "")
        ]
        text = "\n".join(p.strip() for p in parts if p.strip())
        return text or None
