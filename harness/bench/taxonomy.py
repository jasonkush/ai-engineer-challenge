"""Failure taxonomy — categorical failure modes for the benchmark.

The paper recommends reporting a *failure taxonomy* alongside aggregate accuracy
so a regression is analysable ("coverage gaps in spec") and not just a number
that moved. We classify two failure sources into a small fixed vocabulary:

  * structural        — the artifact is malformed in isolation (empty, duplicate
                        ids, missing entrypoint/boot/test command).
  * coverage_gap      — the artifact fails to cover an upstream item it must
                        (unaddressed intent, uncovered requirement, unexposed tool).
  * invalid_reference — the artifact points at an id/path that does not exist
                        upstream (stray coverage ids, entrypoint not among files).
  * quality_low       — a rubric criterion the judge scored below threshold.
  * generation_error  — the model produced no valid artifact (parse/timeout).

`CHECK_CATEGORY` maps each deterministic check name (`scorers.py`) to its bucket,
so adding a check there means adding one line here.
"""

from __future__ import annotations

from typing import Literal

FailureTag = Literal[
    "structural", "coverage_gap", "invalid_reference", "quality_low", "generation_error",
]

# Rubric criterion mean at or below this is flagged as a `quality_low` failure.
QUALITY_THRESHOLD = 0.7

CHECK_CATEGORY: dict[str, FailureTag] = {
    # structural integrity of the artifact itself
    "has_items": "structural",
    "item_ids_unique": "structural",
    "has_output_spec": "structural",
    "has_steps": "structural",
    "step_ids_unique": "structural",
    "has_requirements": "structural",
    "requirement_ids_unique": "structural",
    "has_tools": "structural",
    "tool_names_unique": "structural",
    "has_files": "structural",
    "has_boot_check": "structural",
    "has_test_command": "structural",
    # coverage of the upstream artifact
    "covers_all_intent": "coverage_gap",
    "covers_all_reqs": "coverage_gap",
    "exposes_spec_tools": "coverage_gap",
    # references to ids/paths that do not exist upstream
    "addresses_valid_ids": "invalid_reference",
    "covers_valid_intent": "invalid_reference",
    "covers_valid_reqs": "invalid_reference",
    "entrypoint_present": "invalid_reference",
}


def classify(
    *, error: str | None, failing_checks: list[str], weak_criteria: list[str]
) -> list[FailureTag]:
    """Reduce a case's raw failures to a de-duplicated, order-stable tag list."""

    tags: list[FailureTag] = []
    if error:
        tags.append("generation_error")
    for name in failing_checks:
        tags.append(CHECK_CATEGORY.get(name, "structural"))
    if weak_criteria:
        tags.append("quality_low")

    seen: set[str] = set()
    out: list[FailureTag] = []
    for t in tags:
        if t not in seen:
            seen.add(t)
            out.append(t)
    return out
