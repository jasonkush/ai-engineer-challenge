"""Structured logging + traceback capture (PDF requirement 2a).

Two sinks:
  * a human-readable console/file logger (stdlib `logging`), and
  * verbatim, unsummarized per-call JSONL on disk written by the hook layer.

This module owns the stdlib logger; `hooks.py` owns the on-disk verbatim trail.
Keeping both satisfies the required log-trail + exception/traceback handling and
the meta-harness "full I/O logs to disk" finding with one mechanism.
"""

from __future__ import annotations

import logging
from pathlib import Path

_CONFIGURED = False


def setup_logging(workspace: Path, level: int = logging.INFO) -> logging.Logger:
    """Configure the root harness logger. Idempotent."""

    global _CONFIGURED
    logger = logging.getLogger("harness")
    if _CONFIGURED:
        return logger

    logger.setLevel(level)
    logger.propagate = False

    workspace.mkdir(parents=True, exist_ok=True)
    log_file = workspace / "harness.log"

    fmt = logging.Formatter(
        "%(asctime)s %(levelname)-7s %(name)s | %(message)s", "%H:%M:%S"
    )

    fh = logging.FileHandler(log_file, encoding="utf-8")
    fh.setFormatter(fmt)
    fh.setLevel(logging.DEBUG)
    logger.addHandler(fh)

    _CONFIGURED = True
    return logger


def get_logger(name: str = "harness") -> logging.Logger:
    return logging.getLogger(name if name.startswith("harness") else f"harness.{name}")
