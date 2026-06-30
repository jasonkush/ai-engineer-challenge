"""`python -m harness` entry point (also the `harness` console script target)."""

from __future__ import annotations

import sys

from .cli import main

if __name__ == "__main__":
    sys.exit(main())
