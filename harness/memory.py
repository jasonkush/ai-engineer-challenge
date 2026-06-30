"""Filesystem-as-memory (PLAN §3 + auto-memory bonus).

Each agent gets a workspace directory; artifacts are written to disk and indexed
in a MANIFEST map file. Agents read prior artifacts from disk on demand rather
than carrying everything in-context — small context windows, shared memory any
later agent can read, and a durable record that survives a crash (the substrate
for resume).

Layout:
    workspace/
      MANIFEST.md            # human/agent-readable index of what exists where
      artifacts/<step>.json  # typed artifact per completed step
      audit/<step>/<n>/...   # auditor's verbatim verdicts (written by Auditor)
      memory/                # free-form notes agents leave for each other
      research/              # web-research distilled notes
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from .logging_setup import get_logger


class Memory:
    """The shared filesystem memory + MANIFEST index."""

    def __init__(self, workspace: Path) -> None:
        self.root = workspace
        self.artifacts = workspace / "artifacts"
        self.audit = workspace / "audit"
        self.notes = workspace / "memory"
        self.research = workspace / "research"
        for d in (self.artifacts, self.audit, self.notes, self.research):
            d.mkdir(parents=True, exist_ok=True)
        self.manifest = workspace / "MANIFEST.md"
        self._log = get_logger("memory")
        if not self.manifest.exists():
            self.manifest.write_text(
                "# Workspace MANIFEST\n\n"
                "Map of artifacts produced by the harness. Each agent reads the\n"
                "prior artifacts it needs from `artifacts/` on demand.\n\n",
                encoding="utf-8",
            )

    # -- artifacts --------------------------------------------------------- #
    def write_artifact(self, step_id: str, artifact: BaseModel) -> Path:
        path = self.artifacts / f"{step_id}.json"
        path.write_text(artifact.model_dump_json(indent=2), encoding="utf-8")
        self.index(f"artifacts/{step_id}.json", f"{type(artifact).__name__} for step `{step_id}`")
        self._log.debug("wrote artifact %s", path)
        return path

    def read_artifact(self, step_id: str, model: type[BaseModel]) -> Any | None:
        path = self.artifacts / f"{step_id}.json"
        if not path.exists():
            return None
        return model.model_validate_json(path.read_text(encoding="utf-8"))

    def artifact_path(self, step_id: str) -> Path:
        return self.artifacts / f"{step_id}.json"

    # -- free-form notes --------------------------------------------------- #
    def write_note(self, name: str, content: str) -> Path:
        path = self.notes / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
        self.index(f"memory/{name}", "agent note")
        return path

    def append_note(self, name: str, content: str) -> Path:
        path = self.notes / name
        with path.open("a", encoding="utf-8") as f:
            f.write(content.rstrip() + "\n")
        return path

    def read_note(self, name: str) -> str | None:
        path = self.notes / name
        return path.read_text(encoding="utf-8") if path.exists() else None

    # -- MANIFEST ---------------------------------------------------------- #
    def index(self, rel_path: str, description: str) -> None:
        """Record a file in the MANIFEST map. Public so any caller writing into
        the shared workspace (e.g. the web-research tool) can register what it
        wrote for later agents to discover."""

        line = f"- `{rel_path}` — {description}\n"
        existing = self.manifest.read_text(encoding="utf-8")
        if f"`{rel_path}`" in existing:
            return
        with self.manifest.open("a", encoding="utf-8") as f:
            f.write(line)

    def snapshot(self) -> dict[str, Any]:
        """A small map of what's on disk — handed to agents so they know what to read."""

        return {
            "artifacts": sorted(p.name for p in self.artifacts.glob("*.json")),
            "research": sorted(p.name for p in self.research.glob("*")),
            "notes": sorted(p.name for p in self.notes.glob("*")),
        }
