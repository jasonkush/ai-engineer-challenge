"""Minimal, dependency-free `.env` loading for the CLI entry point.

Loaded only from `cli.main()` — never at import time and never from the library
or tests — so importing the package or running the test suite never picks up a
developer's local `.env` (the offline backend stays the default under test).

Semantics:
  * KEY=VALUE per line; `#` comments and blank lines ignored; optional `export`.
  * surrounding single/double quotes stripped.
  * existing environment variables are NOT overridden — a real exported
    ANTHROPIC_API_KEY always wins over the file.
"""

from __future__ import annotations

import os
from pathlib import Path


def load_dotenv(start: Path | None = None) -> Path | None:
    """Find the nearest `.env` (cwd upward to filesystem root) and load it.

    Returns the path loaded, or None if no `.env` was found.
    """

    here = (start or Path.cwd()).resolve()
    for directory in [here, *here.parents]:
        candidate = directory / ".env"
        if candidate.is_file():
            _apply(candidate)
            return candidate
    return None


def _apply(path: Path) -> None:
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export ") :].strip()
        if "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:  # never override the real environment
            os.environ[key] = value
