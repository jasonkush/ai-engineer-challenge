"""Deterministic offline backend.

Produces results by calling the agent-supplied `fixture` — a deterministic
implementation of that agent's task over the gathered context. This means the
offline pipeline exercises the *real* harness (delegation, state machine, audit,
re-run, resume, hooks, sandbox) with genuine, schema-valid artifacts; only the
artifact *contents* are deterministic rather than model-generated. Since the
challenge grades the harness and explicitly not model quality, that is exactly
the right verification substrate.

A `fixture` is required in this mode: a backend with no model cannot invent a
typed artifact out of nothing. Agents always pass one.
"""

from __future__ import annotations

from typing import Callable, TypeVar

from pydantic import BaseModel

from .base import LLMBackend, LLMResult

T = TypeVar("T", bound=BaseModel)


class FakeBackend(LLMBackend):
    name = "fake"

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
        # Offline = no spend; keep the usage counters honest for the benchmark.
        self.last_input_tokens = 0
        self.last_output_tokens = 0
        if fixture is None:
            raise RuntimeError(
                f"FakeBackend.parse for role={role!r} needs a fixture: the offline "
                "backend has no model to synthesize a typed artifact."
            )
        result = fixture()
        # Re-validate so the offline path enforces the same type boundary the
        # real backend's structured-output parse would.
        return schema.model_validate(result.model_dump())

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
        text = fixture() if fixture is not None else ""
        # Emit in word chunks so the CLI's streaming render path is exercised
        # identically to the live backend.
        if on_text:
            for token in text.split(" "):
                on_text(token + " ")
        return LLMResult(text=text)
