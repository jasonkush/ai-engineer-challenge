"""Summarizer — a tiny, cheap narrator for the user-facing stream.

Two jobs, both backed by the smallest model (Haiku by default):
  * `progress()` — a one-line, present-tense status for each phase, tailored to
    the actual goal ("Designing the calculator's operations"), shown as the step
    starts.
  * `plan_summary()` — a couple of plain sentences summarizing the plan, shown at
    the approval gate instead of dumping the raw plan.

It runs on its own backend (separate model from the experts), calls with a
temperature set so thinking is disabled and the `effort` param is skipped — Haiku
rejects `effort` — and never raises: any failure falls back to the static text
the caller already has, so narration can never break a run. Offline it resolves
to the fallback via the fake backend's fixture, so behaviour matches the old
static lines with no key and no cost.
"""

from __future__ import annotations

from pydantic import BaseModel

from ..llm.base import LLMBackend
from ..logging_setup import get_logger


class Blurb(BaseModel):
    """A single short line of narration (also holds the few-sentence plan)."""

    line: str


class Summarizer:
    role = "summarizer"

    def __init__(self, backend: LLMBackend) -> None:
        self.backend = backend
        self.log = get_logger("summarizer")

    def _ask(self, *, system: str, user: str, fallback: str) -> str:
        try:
            blurb = self.backend.parse(
                role=self.role,
                system=system,
                user=user,
                schema=Blurb,
                fixture=lambda: Blurb(line=fallback),
                temperature=0.4,  # disables thinking + skips effort (Haiku-safe)
            )
            text = (blurb.line or "").strip()
            return text or fallback
        except Exception as e:  # narration must never break the run
            self.log.warning("summarizer failed (%s); using fallback", e)
            return fallback

    def progress(self, goal: str, step_description: str, fallback: str) -> str:
        """One present-tense status line for the current step, tailored to `goal`."""

        system = (
            "You narrate a multi-agent build to the user. Given the overall goal "
            "and the current step, reply with ONE short present-tense status line "
            "of at most 8 words, tailored to the goal (e.g. \"Designing the "
            "calculator's operations\"). No quotes, no trailing punctuation, no "
            "preamble — just the line."
        )
        user = f"Goal: {goal}\nCurrent step: {step_description}\nStatus line:"
        return self._ask(system=system, user=user, fallback=fallback)

    def plan_summary(self, goal: str, plan_json: str, fallback: str) -> str:
        """A couple of plain sentences summarizing the plan for the approval gate."""

        system = (
            "Summarize a build plan for the user in 2-3 short, plain-language "
            "sentences. Be concrete about what will be built; no preamble, no "
            "bullet list, no restating the goal verbatim."
        )
        user = f"Goal: {goal}\nPlan (JSON):\n{plan_json}\n\nSummary:"
        return self._ask(system=system, user=user, fallback=fallback)
