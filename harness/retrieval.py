"""Search past runs from a free-text reference (the orchestrator's run search).

When the user says something like *"let's pick up on the obsidian vault"*, the
orchestrator needs to find which past run they mean. Given the user's phrase and
the run registry, `RunRetriever.search` picks the best-matching past run — or
none. It follows the same live/offline duality as the rest of the harness:

  * **live** — one structured model call ranks the candidates by their goal,
    summary, and exposed tools (the orchestrator "searching" its history);
  * **offline** — a deterministic token-overlap (Jaccard) scorer, passed as the
    fixture, so the behaviour is exercised with no key and no spend.

The retriever never resumes the *wrong* run: a null/zero-confidence result tells
the caller to start fresh instead.
"""

from __future__ import annotations

import re

from .llm.base import LLMBackend
from .logging_setup import get_logger
from .models import RunMatch
from .runs import RunMeta

# Words that carry no signal about *which* run is meant — the resume phrasing
# itself ("let's pick up on the ...") plus generic build verbs.
_STOPWORDS = {
    "a", "an", "the", "to", "on", "of", "for", "and", "with", "lets", "let",
    "pick", "back", "up", "continue", "resume", "go", "that", "this", "run",
    "build", "make", "create", "again", "previous", "last", "earlier", "my",
    "please", "can", "you", "we", "i", "it", "from", "where", "left", "off",
}

# Minimum lexical overlap (offline) or model confidence (live) to actually
# resume rather than start fresh. Low, because any real overlap is meaningful.
_MIN_CONFIDENCE = 0.1


def _tokens(text: str) -> set[str]:
    raw = re.split(r"[^0-9a-zA-Z]+", text.lower())
    return {t for t in raw if len(t) > 2 and t not in _STOPWORDS}


class RunRetriever:
    role = "orchestrator"

    def __init__(self, backend: LLMBackend) -> None:
        self.backend = backend
        self.log = get_logger("retrieval")

    def search(self, query: str, runs: list[RunMeta]) -> RunMatch | None:
        """Best-matching run for `query`, or None if nothing clears the bar."""

        if not runs:
            return None

        system = (
            "You search the user's past build runs. Given what the user just said "
            "and a list of past runs (id, goal, summary, exposed tools), pick the "
            "single run_id the user most likely wants to resume, with a confidence "
            "in [0,1] and a one-line reason. If nothing is a clear match, set "
            "run_id to null."
        )
        catalog = "\n".join(
            f"- {m.id}: goal={m.goal!r}; summary={m.summary!r}; tools={m.tools}"
            for m in runs
        )
        user = (
            f"The user said: {query!r}\n\nPast runs:\n{catalog}\n\n"
            "Which run_id should I resume?"
        )

        try:
            match = self.backend.parse(
                role=self.role, system=system, user=user,
                schema=RunMatch, fixture=lambda: self._lexical(query, runs),
            )
        except Exception as e:  # search must never crash the session
            self.log.warning("run search failed (%s); using lexical fallback", e)
            match = self._lexical(query, runs)

        # Guard the model: a hallucinated id, low confidence, or null => no match.
        valid_ids = {m.id for m in runs}
        if not match.run_id or match.run_id not in valid_ids:
            return None
        if match.confidence < _MIN_CONFIDENCE:
            return None
        return match

    def _lexical(self, query: str, runs: list[RunMeta]) -> RunMatch:
        """Deterministic Jaccard overlap of the query against each run's text."""

        q = _tokens(query)
        best: RunMeta | None = None
        best_score = 0.0
        for m in runs:
            toks = _tokens(" ".join([m.goal, m.summary, *m.tools]))
            if not q or not toks:
                continue
            score = len(q & toks) / len(q | toks)
            if score > best_score:
                best_score, best = score, m
        if best is None or best_score <= 0.0:
            return RunMatch(run_id=None, confidence=0.0, reason="no lexical overlap")
        return RunMatch(
            run_id=best.id,
            confidence=round(best_score, 3),
            reason=f"token overlap with {best.goal!r} ({best_score:.2f})",
        )
