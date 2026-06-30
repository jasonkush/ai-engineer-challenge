"""Rich streaming CLI — the prompt-request entry point (PDF req 3a).

Flow:
  enter a free-text instruction → the orchestrator may ask clarifying questions
  → it summarizes a plan for your approval → it implements → it reports the end
  state with file paths.

Subcommands:
  chat                interactive session: prompt → run → answer questions →
                      revise → exit (the default when run on a terminal with no
                      goal). A Claude-Code-style REPL.
  run "<goal>"        run (or resume) the pipeline for a free-text goal once.
  status              print the live task graph (status / attempts per step)
  view                show what was implemented (for review)
  revise "<text>"     ask for a change; folds it into intent and re-runs
  trace               show where the verbatim I/O trail lives
  bench               score each agent against the hand-authored datasets and
                      diff vs the committed baseline (offline by default; --live
                      uses the real models; --update-baseline promotes the run)

Flags:
  --workspace PATH    where state + artifacts live (default ./workspace)
  --fault NAME        inject a fault to demo the re-run loop (e.g. missing_tool)
  --reset             wipe the workspace before running
  --yes               auto-approve the plan and skip clarifying questions
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path
from typing import Callable

from rich.console import Console
from rich.table import Table

from .agents.context import RunContext
from .agents.orchestrator import Orchestrator
from .agents.summarizer import Summarizer
from .config import Settings
from .models import Implementation
from .pipeline import build_pipeline
from .hooks import build_default_registry
from .llm import make_backend
from .logging_setup import setup_logging
from .memory import Memory
from .retrieval import RunRetriever
from .runs import RunStore
from .state import WorkflowEngine

# Used when a run is started without an explicit goal (e.g. the offline test
# suite). Any free-text goal works; this just keeps headless runs deterministic.
DEFAULT_GOAL = "Build a small self-contained Python utility module."


class Harness:
    """Assembles the run context and the orchestrator."""

    def __init__(
        self,
        settings: Settings,
        goal: str | None = None,
        fault: str | None = None,
        console: Console | None = None,
        ask_user: "Callable[[str], str] | None" = None,
        confirm: "Callable[[str], bool] | None" = None,
        run_dir: "Path | None" = None,
    ) -> None:
        self.settings = settings
        self.console = console or Console()
        settings.workspace.mkdir(parents=True, exist_ok=True)

        # Resolve which run this Harness operates on. A run is a self-contained
        # subdir under <workspace>/runs (see harness/runs.py); everything below
        # is rooted at it. The CLI passes an explicit run_dir (a fresh run for
        # `run "<goal>"`, the selected run for `--resume`); with none we migrate
        # any legacy flat workspace, then resume the active run or allocate one.
        self.store = RunStore(settings.workspace)
        self.store.migrate_legacy()
        if run_dir is not None:
            self.run_dir = Path(run_dir)
            self.run_meta = self.store.get(self.run_dir.name)
        else:
            self.run_meta = self.store.active() or self.store.allocate(goal or DEFAULT_GOAL)
            self.run_dir = self.run_meta.path
        self.run_dir.mkdir(parents=True, exist_ok=True)
        setup_logging(self.run_dir)

        self.memory = Memory(self.run_dir)
        self.registry, self.metrics = build_default_registry(self.run_dir)
        self.engine = WorkflowEngine(self.run_dir / "state.sqlite")
        self.backend = make_backend(
            settings.model, base_url=settings.base_url, api_key=settings.llm_api_key
        )
        exec_dir = self.run_dir / "build"
        exec_dir.mkdir(parents=True, exist_ok=True)

        self.ctx = RunContext(
            settings=settings,
            backend=self.backend,
            memory=self.memory,
            registry=self.registry,
            metrics=self.metrics,
            engine=self.engine,
            exec_dir=exec_dir,
            fault=fault,
        )
        # A resumed run keeps its original goal; a fresh run uses the one given.
        self.goal = self.engine.run_task() or goal or DEFAULT_GOAL
        self.pack = build_pipeline(self.goal)
        # Cheap, separate-model narrator for per-step + plan summaries.
        summarizer_backend = make_backend(
            settings.summarizer_model, base_url=settings.base_url, api_key=settings.llm_api_key
        )
        self.summarizer = Summarizer(summarizer_backend)
        self.orchestrator = Orchestrator(
            self.ctx, self.pack, on_text=self._emit,
            ask_user=ask_user, confirm=confirm, summarizer=self.summarizer,
        )

    def _emit(self, text: str) -> None:
        # Streamed tokens from the orchestrator; print without extra newlines.
        self.console.file.write(text)
        self.console.file.flush()

    def close(self) -> None:
        self.engine.close()

    def _persist_meta(self, status: str) -> None:
        """Reflect the run's outcome into run.json so search/listing stay useful."""

        if self.run_meta is None:
            return
        impl = self.memory.read_artifact("implement", Implementation)
        self.store.update_meta(
            self.run_meta.id,
            status=status,
            summary=impl.summary if impl else self.run_meta.summary,
            tools=impl.tools_exposed if impl else self.run_meta.tools,
        )

    # -- commands ---------------------------------------------------------- #
    def run(self, max_steps: int | None = None) -> str:
        if self.backend.name == "anthropic":
            mode = (
                f"LIVE via gateway → {self.settings.base_url} (model alias: {self.settings.model})"
                if self.settings.base_url
                else "LIVE (Anthropic)"
            )
        else:
            mode = "OFFLINE (deterministic fake backend)"
        self.console.print(f"[bold]Backend:[/bold] {self.backend.name} — {mode}")
        if max_steps is not None:
            # Simulate a crash: run only `max_steps` steps, then stop abruptly.
            done = 0
            while done < max_steps:
                sid = self.orchestrator.step_once()
                if sid is None:
                    break
                done += 1
            self.console.print(
                f"[magenta]✂ Simulated crash after {done} step(s). "
                "Re-run `harness run --resume` to continue from the persisted state.[/magenta]"
            )
            self._persist_meta("running")
            self._metrics_line()
            return "partial"
        status = self.orchestrator.run()
        self._persist_meta(status)
        self._metrics_line()
        return status

    def status_table(self) -> None:
        table = Table(title="Task graph", show_lines=False)
        table.add_column("#", justify="right")
        table.add_column("step")
        table.add_column("role")
        table.add_column("status")
        table.add_column("attempts", justify="right")
        colors = {
            "passed": "green", "failed": "red", "needs_revision": "yellow",
            "running": "cyan", "pending": "white", "blocked": "magenta",
        }
        for s in self.engine.all_steps():
            c = colors.get(s.status, "white")
            table.add_row(str(s.order_idx), s.step_id, s.role, f"[{c}]{s.status}[/{c}]", str(s.attempts))
        self.console.print(table)

    def view(self) -> None:
        self.console.print(self.orchestrator.view())

    def revise(self, text: str) -> str:
        status = self.orchestrator.apply_revision(text)
        self._persist_meta(status)
        return status

    def trace(self) -> None:
        self.console.print(f"Run: {self.run_dir}")
        self.console.print(f"Verbatim I/O trail: {self.run_dir / 'trace'}")
        self.console.print(f"Audit verdicts:     {self.run_dir / 'audit'}")
        self.console.print(f"Logs:               {self.run_dir / 'harness.log'}")

    def _metrics_line(self) -> None:
        m = self.metrics
        self.console.print(
            f"[dim]calls={m.invocations} errors={m.errors} tool_calls={m.tool_calls} "
            f"by_role={dict(m.by_role)}[/dim]"
        )


# --------------------------------------------------------------------------- #
# Interactive terminal UI (a small Claude-Code-style REPL)
# --------------------------------------------------------------------------- #
def _make_interaction(console: Console) -> "tuple[Callable[[str], str], Callable[[str], bool]]":
    """Stdin-backed ask/confirm that render through the Rich console.

    These are what let the orchestrator stop and ask the user a question at any
    point in the run (clarifying questions, audit-split resolution, plan
    approval). They block on `input()`, so the streaming output pauses, the
    question shows, the user types inline, and the run continues.
    """

    from rich.markup import escape

    def ask(q: str) -> str:
        console.print(f"[bold cyan]?[/bold cyan] {escape(q)}", end=" ")
        try:
            return input()
        except (EOFError, KeyboardInterrupt):
            return ""

    def confirm(q: str) -> bool:
        console.print(f"[bold cyan]?[/bold cyan] {escape(q)} [dim](Y/n)[/dim]", end=" ")
        try:
            return input().strip().lower() in ("", "y", "yes")
        except (EOFError, KeyboardInterrupt):
            return True

    return ask, confirm


def _runs_table(console: Console, store: RunStore) -> None:
    """List past runs (newest first), marking the active one."""

    import time as _time

    runs = store.list()
    if not runs:
        console.print("[dim]No runs yet. Start one: harness run \"<goal>\"[/dim]")
        return
    active = store.active()
    active_id = active.id if active else None
    table = Table(title="Runs", show_lines=False)
    table.add_column("", width=1)
    table.add_column("id")
    table.add_column("goal")
    table.add_column("status")
    table.add_column("age", justify="right")
    colors = {"done": "green", "running": "cyan", "blocked": "magenta",
              "failed": "red", "migrated": "yellow"}
    now = _time.time()
    for m in runs:
        c = colors.get(m.status, "white")
        age_min = max(0, int((now - m.updated_at) / 60))
        age = f"{age_min}m" if age_min < 120 else f"{age_min // 60}h"
        goal = (m.goal[:60] + "…") if len(m.goal) > 61 else m.goal
        table.add_row(
            "►" if m.id == active_id else "",
            m.id, goal, f"[{c}]{m.status}[/{c}]", age,
        )
    console.print(table)


def _clear_runs(store: RunStore, console: Console, interactive: bool) -> int:
    """Clear all past-run history (the `harness clear` command)."""

    runs = store.list()
    if not runs:
        console.print("[dim]No runs to clear.[/dim]")
        return 0
    if interactive:
        console.print(
            f"[bold yellow]This permanently deletes all {len(runs)} run(s) "
            "and their artifacts.[/bold yellow]"
        )
        try:
            answer = console.input("Type 'yes' to confirm: ").strip().lower()
        except (EOFError, KeyboardInterrupt):
            answer = ""
        if answer not in ("y", "yes"):
            console.print("[dim]Cancelled — nothing deleted.[/dim]")
            return 0
    n = store.clear()
    console.print(f"[green]✓ Cleared {n} run(s).[/green]")
    return 0


def _banner(console: Console) -> None:
    from rich.panel import Panel

    console.print(
        Panel.fit(
            "[bold]harness[/bold] — multi-agent build harness\n"
            "Type what you want built. It plans, asks if unsure, gets your OK, then builds.\n"
            "[dim]Or pick up a past run: \"let's continue the obsidian vault\".[/dim]\n"
            "[dim]/new  /runs  /resume  /view  /status  /trace  /clear  /help  /exit[/dim]",
            border_style="cyan",
        )
    )


def _repl_help(console: Console) -> None:
    console.print(
        "[bold]Commands[/bold]\n"
        "  /new <goal>  start a fresh run without losing past ones\n"
        "  /runs        list past runs\n"
        "  /resume <id> switch to and continue a past run (omit id for the active one)\n"
        "  /view        show what was built\n"
        "  /status      live task graph\n"
        "  /trace       where the I/O trail + audit verdicts live\n"
        "  /clear       permanently delete ALL runs (asks to confirm)\n"
        "  /help        this help\n"
        "  /exit        quit\n"
        "[dim]Anything else is treated as a change request and re-runs the build.\n"
        "Phrases like \"let's pick up on …\" search past runs and resume the best match.[/dim]"
    )


# Phrasings that signal "continue an earlier run" rather than "build this".
_RESUME_HINTS = (
    "pick up", "pick back up", "pick this back up", "go back to", "back to the",
    "continue the", "continue with", "continue our", "resume", "let's continue",
    "lets continue", "earlier run", "previous run", "last run", "that run",
    "where we left", "carry on",
)


def _looks_like_resume(text: str) -> bool:
    low = text.lower()
    return any(h in low for h in _RESUME_HINTS)


def _resolve_first_goal(
    settings: Settings, store: RunStore, console: Console, goal: str
) -> "Path | None":
    """For the REPL's first line, decide whether to resume a past run.

    If the phrasing looks like "continue an earlier run" and one matches (via the
    run retriever — the model live, lexical offline), return that run's dir to
    resume. Otherwise return None so the caller starts a fresh run.
    """

    runs = store.list()
    if not runs or not _looks_like_resume(goal):
        return None
    backend = make_backend(
        settings.model, base_url=settings.base_url, api_key=settings.llm_api_key
    )
    match = RunRetriever(backend).search(goal, runs)
    if match is None or not match.run_id:
        console.print("[dim]No matching past run — starting fresh.[/dim]")
        return None
    meta = store.get(match.run_id)
    if meta is None:
        return None
    store.set_active(meta.id)
    console.print(f"[cyan]↩ Resuming {meta.id} — {meta.goal!r} ({match.reason}).[/cyan]")
    return meta.path


def run_repl(
    settings: Settings, fault: str | None, console: Console, store: RunStore | None = None
) -> int:
    """Interactive session: prompt → run → answer questions → revise → exit.

    A single input loop drives the whole session, so slash commands work at
    *every* prompt — including the very first, where `/runs`, `/resume`, and
    `/help` are all valid before any build has started. The first plain (non-
    slash) line starts a build; if it reads like "let's pick up on …" the run
    retriever resumes the best-matching past run instead. Later plain lines are
    change requests that re-run the build.
    """

    store = store or RunStore(settings.workspace)
    store.migrate_legacy()
    ask, confirm = _make_interaction(console)
    _banner(console)

    harness: "Harness | None" = None

    def _open(run_dir: Path, goal: str | None) -> None:
        """(Re)open the harness on a run and execute it, keeping the session alive."""

        nonlocal harness
        if harness is not None:
            harness.close()
        harness = Harness(
            settings, goal=goal, fault=fault, console=console,
            ask_user=ask, confirm=confirm, run_dir=run_dir,
        )
        try:
            harness.run()
        except Exception as e:  # a failed build must not kill the session
            console.print(f"[red]✗ {type(e).__name__}: {e}[/red]")
        console.print(
            "\n[dim]Type a follow-up to change the build, or /exit to quit "
            "(/help for commands).[/dim]"
        )

    def _start(goal: str) -> None:
        """Start a fresh build, or resume a past run if the phrasing asks for it."""

        resume_dir = _resolve_first_goal(settings, store, console, goal)
        run_dir = resume_dir if resume_dir is not None else store.allocate(goal).path
        _open(run_dir, goal)

    def _switch(meta) -> None:
        """Switch to and resume an explicitly chosen past run."""

        store.set_active(meta.id)
        console.print(f"[cyan]↩ Switched to {meta.id} — {meta.goal!r}.[/cyan]")
        _open(meta.path, None)

    def _handle_command(line: str) -> bool:
        """Dispatch a /slash command. Returns False to exit, True to keep looping.

        Commands that act on a build (/view, /status, /trace) report cleanly when
        no run has started yet rather than dereferencing a missing harness.
        """

        nonlocal harness
        if line in ("/exit", "/quit", "/q"):
            return False
        if line == "/help":
            _repl_help(console)
        elif line.startswith("/new"):
            goal = line[len("/new"):].strip()
            if not goal:
                console.print("[yellow]Usage: /new <goal>, e.g. /new build a csv cli[/yellow]")
            else:
                _start(goal)
        elif line == "/clear":
            if harness is not None:
                harness.close()
                harness = None
            _clear_runs(store, console, interactive=True)
        elif line == "/runs":
            _runs_table(console, store)
        elif line.startswith("/resume"):
            key = line[len("/resume"):].strip()
            meta = store.get(key) if key else store.active()
            if meta is None:
                console.print("[yellow]No such run. Try /runs.[/yellow]")
            else:
                _switch(meta)
        elif line == "/view":
            if harness is None:
                console.print("[yellow]Nothing built yet — type what you want built first.[/yellow]")
            else:
                harness.view()
        elif line == "/status":
            if harness is None:
                console.print("[yellow]No active run yet.[/yellow]")
            else:
                harness.status_table()
        elif line == "/trace":
            if harness is None:
                console.print("[yellow]No active run yet.[/yellow]")
            else:
                harness.trace()
        else:
            console.print(f"[yellow]Unknown command {line!r}. /help for options.[/yellow]")
        return True

    try:
        while True:
            try:
                line = console.input("\n[bold green]›[/bold green] ").strip()
            except (EOFError, KeyboardInterrupt):
                break
            if not line:
                continue
            if line.startswith("/"):
                if not _handle_command(line):
                    break
                continue
            # Plain text: the first line starts a build; later ones revise it.
            if harness is None:
                _start(line)
            else:
                try:
                    harness.revise(line)
                except Exception as e:
                    console.print(f"[red]✗ {type(e).__name__}: {e}[/red]")
        console.print("[dim]bye 👋[/dim]")
    finally:
        if harness is not None:
            harness.close()
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="harness", description=__doc__)
    p.add_argument("command", nargs="?", default="run",
                   choices=["run", "chat", "status", "view", "revise", "trace",
                            "bench", "runs", "clear"])
    p.add_argument("text", nargs="?", default="",
                   help="free-text goal for `run`, or the change request for `revise`")
    p.add_argument("--workspace", default="workspace", type=Path)
    p.add_argument("--fault", default=None, help="inject a fault, e.g. missing_tool")
    p.add_argument("--max-steps", type=int, default=None,
                   help="run only N steps then stop (simulate a crash for the resume demo)")
    p.add_argument("--resume", nargs="?", const="", default=None,
                   help="resume a run instead of starting fresh: `--resume` continues the "
                        "active run, `--resume <id>` a specific one (e.g. run-0002 or 2)")
    p.add_argument("--reset", action="store_true", help="wipe the whole workspace first")
    p.add_argument("--yes", "-y", action="store_true",
                   help="auto-approve the plan and skip clarifying questions")
    # bench-only flags
    p.add_argument("--live", action="store_true",
                   help="bench: hit the real models (default is the free offline backend)")
    p.add_argument("--agent", action="append", default=None,
                   help="bench: limit to an agent (repeatable), e.g. --agent plan --agent spec")
    p.add_argument("--model", default=None, help="bench: override the agent model")
    p.add_argument("--judge-model", default=None, help="bench: override the judge model")
    p.add_argument("--update-baseline", action="store_true",
                   help="bench: promote this run to benchmarks/results/baseline.json")
    p.add_argument("--trials", type=int, default=None,
                   help="bench: generate+score each case N times for variance/CI (default 1)")
    return p


def run_bench(args, console: Console) -> int:
    """Run the agent benchmark and print the report + baseline diff."""

    from .bench import load_baseline, render_markdown, run_benchmark

    settings = Settings(workspace=args.workspace)
    try:
        report, json_path, md_path = run_benchmark(
            settings,
            live=args.live,
            model=args.model,
            judge_model=args.judge_model,
            agents=args.agent,
            update_baseline=args.update_baseline,
            trials=args.trials,
        )
    except Exception as e:
        console.print(f"[red]✗ benchmark failed: {type(e).__name__}: {e}[/red]")
        return 2

    if report.mode == "offline" and args.live:
        console.print("[yellow]No API key resolved — ran offline (rubric is a fixture).[/yellow]")
    from rich.markdown import Markdown
    console.print(Markdown(render_markdown(report, load_baseline())))
    console.print(f"[dim]detail: {json_path}\nreport: {md_path}[/dim]")
    if args.update_baseline:
        console.print("[green]✓ baseline updated.[/green]")
    return 0


def main(argv: list[str] | None = None) -> int:
    # Load .env (if any) into the environment before backend selection. A real
    # exported ANTHROPIC_API_KEY always takes precedence over the file.
    from .env import load_dotenv

    load_dotenv()

    args = build_parser().parse_args(argv)
    if args.reset and args.workspace.exists():
        shutil.rmtree(args.workspace)

    console = Console()

    # Benchmark is self-contained: no workflow/orchestrator, its own backends.
    if args.command == "bench":
        return run_bench(args, console)

    settings = Settings(workspace=args.workspace)

    # Interaction: real stdin prompts on a TTY; auto-proceed when piped or --yes.
    interactive = sys.stdin.isatty() and not args.yes

    # The run registry lives at the workspace root; migrate any legacy flat
    # workspace into runs/run-0001 on first use so existing state isn't lost.
    store = RunStore(settings.workspace)
    store.migrate_legacy()

    # Run-history commands need no orchestrator.
    if args.command == "runs":
        _runs_table(console, store)
        return 0
    if args.command == "clear":
        return _clear_runs(store, console, interactive)

    # Interactive terminal UI: explicit `chat`, or `run`/bare invocation with no
    # goal on a TTY. Scripted/piped runs and `run "<goal>"` stay one-shot.
    if args.command == "chat" or (
        args.command == "run" and not args.text.strip() and interactive
    ):
        return run_repl(settings, args.fault, console, store)

    ask_user, confirm = _make_interaction(console) if interactive else (None, None)
    goal = args.text.strip() or None

    # Resolve which run this command targets. `run` starts fresh by default
    # (every invocation is its own run) unless --resume is given; the review
    # commands operate on the active run.
    if args.command == "run":
        if args.resume is not None:
            meta = store.get(args.resume) if args.resume else store.active()
            if meta is None:
                console.print(
                    "[red]No run to resume.[/red] List runs with `harness runs`."
                )
                return 2
            store.set_active(meta.id)
            run_dir = meta.path
        else:
            run_dir = store.allocate(goal or DEFAULT_GOAL).path
    else:
        meta = store.active()
        if meta is None:
            console.print(
                "[yellow]No runs yet. Start one: harness run \"<goal>\"[/yellow]"
            )
            return 1
        run_dir = meta.path

    harness = Harness(
        settings, goal=goal, fault=args.fault, console=console,
        ask_user=ask_user, confirm=confirm, run_dir=run_dir,
    )
    try:
        if args.command == "run":
            status = harness.run(max_steps=args.max_steps)
            harness.status_table()
            return 0 if status in ("done", "partial") else 2
        if args.command == "status":
            harness.status_table()
            return 0
        if args.command == "view":
            harness.view()
            return 0
        if args.command == "revise":
            if not args.text:
                harness.console.print("[red]revise needs a change request, e.g. revise \"add delete_note\"[/red]")
                return 1
            status = harness.revise(args.text)
            harness.status_table()
            return 0 if status == "done" else 2
        if args.command == "trace":
            harness.trace()
            return 0
        return 1
    except Exception as e:  # surface live-backend/config failures cleanly
        harness.console.print(f"[red]✗ {type(e).__name__}: {e}[/red]")
        harness.console.print(
            f"[dim]Full traceback captured in {settings.workspace / 'trace'} "
            f"and {settings.workspace / 'harness.log'}.[/dim]"
        )
        if settings.base_url:
            harness.console.print(
                f"[dim]Tip: is the gateway at {settings.base_url} running? "
                "(see docs/litellm.config.yaml)[/dim]"
            )
        return 2
    finally:
        harness.close()


if __name__ == "__main__":
    sys.exit(main())
