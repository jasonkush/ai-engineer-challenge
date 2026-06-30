"""Per-run filesystem framework + a lightweight run registry.

A *run* is a self-contained workspace subdir under ``<root>/runs/``. Everything
the harness writes for a build — the SQLite state machine, typed artifacts, the
verbatim I/O trail, audit verdicts, agent memory, the built code, the MANIFEST —
lives inside one run dir, so runs are isolated, listable, resumable, searchable,
and clearable as a unit. Because every consumer (`Memory`, `WorkflowEngine`,
`setup_logging`, the hook trail, the exec dir) already takes a single directory,
"a run is a workspace subdir" is the only indirection needed.

Layout::

    <root>/                         # the --workspace dir
      runs/
        run-0001-build-a-csv-cli/   # one run (the old flat workspace, relocated)
          state.sqlite  artifacts/  trace/  audit/  memory/  build/  MANIFEST.md
          run.json                  # this run's metadata (goal/status/summary/...)
        run-0002-.../
      active.txt                    # id of the run a bare command targets

The active run is the one `harness status` / `view` / `revise` operate on and the
one a bare `harness run --resume` continues. A fresh `harness run "<goal>"`
allocates the next run and makes it active.
"""

from __future__ import annotations

import json
import re
import shutil
import sqlite3
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

from .logging_setup import get_logger

RUN_JSON = "run.json"

# Files/dirs the old flat workspace layout wrote at the workspace root; moved
# wholesale into runs/run-0001-legacy on first run so existing state isn't lost.
_LEGACY_ENTRIES = [
    "state.sqlite", "state.sqlite-wal", "state.sqlite-shm",
    "MANIFEST.md", "harness.log",
    "artifacts", "audit", "memory", "research", "build", "trace",
]

_log = get_logger("runs")


def slugify(text: str, maxlen: int = 40) -> str:
    """A filesystem-safe slug from arbitrary goal text (e.g. 'build-a-csv-cli')."""

    s = re.sub(r"[^0-9a-zA-Z]+", "-", text.lower()).strip("-")
    return s[:maxlen].rstrip("-") or "run"


@dataclass
class RunMeta:
    """One run's metadata, persisted as ``run.json`` inside the run dir."""

    id: str           # the run dir name, e.g. "run-0001-build-a-csv-cli"
    num: int          # the monotonic run number, e.g. 1
    slug: str
    goal: str
    status: str       # running | done | blocked | failed | migrated
    created_at: float
    updated_at: float
    summary: str = ""
    tools: list[str] = field(default_factory=list)
    # The resolved directory; not serialized to run.json (it *is* the location).
    path: Path | None = None

    def to_json(self) -> str:
        d = asdict(self)
        d.pop("path", None)
        return json.dumps(d, indent=2)

    @classmethod
    def from_json(cls, text: str, path: Path) -> "RunMeta":
        d = json.loads(text)
        d.pop("path", None)
        return cls(path=path, **d)


class RunStore:
    """Allocate, list, select, and clear runs under ``<root>/runs``."""

    def __init__(self, root: Path) -> None:
        self.root = Path(root)
        self.runs_dir = self.root / "runs"
        self.active_file = self.root / "active.txt"

    # -- listing ----------------------------------------------------------- #
    def list(self) -> list[RunMeta]:
        """All runs, newest first. Skips dirs without a readable run.json."""

        if not self.runs_dir.exists():
            return []
        metas: list[RunMeta] = []
        for d in self.runs_dir.iterdir():
            if not d.is_dir():
                continue
            mp = d / RUN_JSON
            if not mp.exists():
                continue
            try:
                metas.append(RunMeta.from_json(mp.read_text(encoding="utf-8"), d))
            except Exception as e:  # a corrupt run.json shouldn't hide the rest
                _log.warning("skipping unreadable run metadata %s (%s)", mp, e)
        # Newest first; run number breaks ties when timestamps are equal.
        metas.sort(key=lambda m: (m.created_at, m.num), reverse=True)
        return metas

    def get(self, key: str) -> RunMeta | None:
        """Resolve a run by exact id, bare number ('1'), or id prefix ('run-0001')."""

        key = key.strip()
        runs = self.list()
        for m in runs:
            if m.id == key:
                return m
        if key.isdigit():
            n = int(key)
            for m in runs:
                if m.num == n:
                    return m
        for m in runs:
            if m.id.startswith(key):
                return m
        return None

    # -- active pointer ---------------------------------------------------- #
    def active(self) -> RunMeta | None:
        if not self.active_file.exists():
            return None
        return self.get(self.active_file.read_text(encoding="utf-8").strip())

    def set_active(self, run_id: str) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        self.active_file.write_text(run_id, encoding="utf-8")

    # -- allocation -------------------------------------------------------- #
    def _next_num(self) -> int:
        nums = [m.num for m in self.list()]
        return (max(nums) + 1) if nums else 1

    def allocate(self, goal: str) -> RunMeta:
        """Create the next run dir for `goal`, write run.json, make it active."""

        self.runs_dir.mkdir(parents=True, exist_ok=True)
        num = self._next_num()
        run_id = f"run-{num:04d}-{slugify(goal)}"
        path = self.runs_dir / run_id
        path.mkdir(parents=True, exist_ok=True)
        now = time.time()
        meta = RunMeta(
            id=run_id, num=num, slug=slugify(goal), goal=goal,
            status="running", created_at=now, updated_at=now, path=path,
        )
        self._write_meta(meta)
        self.set_active(run_id)
        _log.info("allocated run %s for goal %r", run_id, goal)
        return meta

    def _write_meta(self, meta: RunMeta) -> None:
        assert meta.path is not None
        (meta.path / RUN_JSON).write_text(meta.to_json(), encoding="utf-8")

    def update_meta(self, run_id: str, **fields) -> RunMeta | None:
        """Patch a run's metadata (e.g. status/summary/tools) and bump updated_at."""

        meta = self.get(run_id)
        if meta is None:
            return None
        for k, v in fields.items():
            if hasattr(meta, k):
                setattr(meta, k, v)
        meta.updated_at = time.time()
        self._write_meta(meta)
        return meta

    # -- clearing ---------------------------------------------------------- #
    def clear(self) -> int:
        """Delete all runs and the active pointer. Returns the count removed."""

        n = len(self.list())
        if self.runs_dir.exists():
            shutil.rmtree(self.runs_dir)
        if self.active_file.exists():
            self.active_file.unlink()
        _log.info("cleared %d run(s)", n)
        return n

    # -- legacy migration -------------------------------------------------- #
    def migrate_legacy(self) -> RunMeta | None:
        """Relocate a pre-runs flat workspace into ``runs/run-0001-legacy``.

        Older versions wrote state.sqlite/artifacts/... straight under the
        workspace root. If that flat layout is present and no runs exist yet,
        move it wholesale into the first run dir so existing state survives the
        upgrade. Idempotent: a no-op once runs/ has anything in it.
        """

        flat_db = self.root / "state.sqlite"
        if not flat_db.exists():
            return None
        if self.runs_dir.exists() and any(self.runs_dir.iterdir()):
            return None

        goal = self._goal_from_db(flat_db) or "legacy run"
        self.runs_dir.mkdir(parents=True, exist_ok=True)
        run_id = "run-0001-legacy"
        dest = self.runs_dir / run_id
        dest.mkdir(parents=True, exist_ok=True)
        for name in _LEGACY_ENTRIES:
            src = self.root / name
            if src.exists():
                shutil.move(str(src), str(dest / name))
        now = time.time()
        meta = RunMeta(
            id=run_id, num=1, slug="legacy", goal=goal,
            status="migrated", created_at=now, updated_at=now, path=dest,
        )
        self._write_meta(meta)
        self.set_active(run_id)
        _log.info("migrated flat workspace into %s", run_id)
        return meta

    @staticmethod
    def _goal_from_db(db_path: Path) -> str | None:
        try:
            conn = sqlite3.connect(db_path)
            try:
                row = conn.execute("SELECT task FROM run WHERE id = 1").fetchone()
            finally:
                conn.close()
            return row[0] if row else None
        except Exception:
            return None
