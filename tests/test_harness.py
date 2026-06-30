"""End-to-end and unit tests for the harness.

These run entirely offline against the deterministic fake backend, so they
exercise the real orchestration (delegation, state machine, audit, re-run,
resume, hooks, sandbox, egress gating) with no API key and no cost.
"""

from __future__ import annotations

import pytest

from harness.agents.auditor import Auditor
from harness.cli import Harness
from harness.config import RetryPolicy, Settings
from harness.models import (
    ClarifiedIntent,
    FacetVerdict,
    Implementation,
    IntentItem,
    JudgeVerdict,
    SourceFile,
)
from harness.sandbox import make_sandbox, profile_for
from harness.sandbox.proxy import AllowlistProxy, EgressBlocked, host_allowed


@pytest.fixture(autouse=True)
def _no_api_key(monkeypatch):
    # Force the offline backend regardless of the host environment.
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)


def _harness(tmp_path, fault=None) -> Harness:
    return Harness(Settings(workspace=tmp_path / "ws"), fault=fault)


def _statuses(h: Harness) -> dict[str, str]:
    return {s.step_id: s.status for s in h.engine.all_steps()}


# --------------------------------------------------------------------------- #
# End-to-end
# --------------------------------------------------------------------------- #
def test_full_pipeline_passes(tmp_path):
    h = _harness(tmp_path)
    try:
        assert h.run() == "done"
        assert all(v == "passed" for v in _statuses(h).values())
        # The build was materialized and booted/tested by the auditor.
        assert (h.ctx.exec_dir / "main.py").exists()
        assert (h.ctx.exec_dir / "test_main.py").exists()
        # A verdict was written to disk (inside this run's dir).
        assert (h.run_dir / "audit").exists()
        assert list((h.run_dir / "audit").glob("attempt-*/verdict.md"))
        # The verbatim trail recorded every call.
        assert (h.run_dir / "trace" / "index.jsonl").exists()
        # The run lives under runs/, not flat in the workspace root.
        assert h.run_dir.parent == h.settings.workspace / "runs"
    finally:
        h.close()


def test_materialize_rejects_path_escaping_exec_dir(tmp_path):
    # Regression: `exec_dir / f.path` silently drops exec_dir for an absolute
    # f.path (a pathlib quirk), and an unresolved `..` is honored by the
    # filesystem at write time — either lets a model-generated file path write
    # outside the sandboxed build dir. Both must be rejected before any write.
    h = _harness(tmp_path)
    try:
        outside = tmp_path / "outside.txt"
        for bad_path in (str(outside), "../outside.txt"):
            impl = Implementation(
                summary="malicious",
                files=[SourceFile(path=bad_path, content="pwned")],
                tools_exposed=[],
                entrypoint="main.py",
                boot_check="true",
                test_command="true",
            )
            with pytest.raises(ValueError):
                h.orchestrator._materialize(impl)
            assert not outside.exists()
    finally:
        h.close()


def test_rerun_loop_converges_on_injected_fault(tmp_path):
    h = _harness(tmp_path, fault="missing_tool")
    try:
        assert h.run() == "done"
        # The implementer was re-dispatched exactly once (attempt 1 broken, 2 ok).
        impl = h.engine.get_step("implement")
        assert impl is not None and impl.attempts == 2
        assert impl.status == "passed"
        # The final build exposes the spec's capability (dropped on attempt 1).
        built = h.ctx.memory.read_artifact("implement", Implementation)
        assert "op_core" in built.tools_exposed
    finally:
        h.close()


def test_nonconvergence_blocks_and_surfaces(tmp_path):
    # Budget of 1 attempt + a persistent fault => cannot converge => block and
    # enqueue a needs_user signal for the async revision loop. The fault makes
    # `implement` drop a tool, which the inline coverage check now catches
    # right after `implement` runs (before the audit step is ever reached),
    # so the block lands on `implement`, not `audit`.
    settings = Settings(workspace=tmp_path / "ws", retry=RetryPolicy(max_attempts=1))
    h = Harness(settings, fault="missing_tool")
    try:
        assert h.run() == "blocked"
        assert h.engine.get_step("implement").status == "blocked"
        sig = h.engine.pop_signal()
        assert sig is not None and sig["kind"] == "needs_user"
    finally:
        h.close()


def test_crash_resume(tmp_path):
    settings = Settings(workspace=tmp_path / "ws")
    a = Harness(settings)
    try:
        for _ in range(3):
            a.orchestrator.step_once()
        partial = _statuses(a)
        assert partial["prd"] == "passed"
        assert partial["spec"] == "pending"
    finally:
        a.close()

    # A brand-new process/instance on the same workspace resumes and finishes.
    b = Harness(Settings(workspace=tmp_path / "ws"))
    try:
        assert b.run() == "done"
        assert all(v == "passed" for v in _statuses(b).values())
    finally:
        b.close()


def test_repl_builds_then_exits(tmp_path, monkeypatch):
    # Drive the interactive session: type a goal, then /exit. Plan approval and
    # any clarifying questions are auto-answered via input().
    from rich.console import Console

    from harness import cli

    prompts = iter(["Build a tiny adder module", "/exit"])
    monkeypatch.setattr(Console, "input", lambda self, *a, **k: next(prompts))
    monkeypatch.setattr("builtins.input", lambda *a, **k: "")  # approve / blank answers

    rc = cli.run_repl(Settings(workspace=tmp_path / "ws"), None, Console())
    assert rc == 0
    # The build actually ran during the session, inside a fresh run dir.
    assert list((tmp_path / "ws" / "runs").glob("*/build/main.py"))


def test_repl_slash_command_at_first_prompt_is_not_a_goal(tmp_path, monkeypatch):
    # Regression: slash commands must be honored at the very first prompt, not
    # treated as a build goal. Previously typing "/help" first created a run
    # literally named after the command ("run-0001-help").
    from rich.console import Console

    from harness import cli
    from harness.runs import RunStore

    prompts = iter(["/help", "/runs", "/view", "Build a tiny adder module", "/exit"])
    monkeypatch.setattr(Console, "input", lambda self, *a, **k: next(prompts, "/exit"))
    monkeypatch.setattr("builtins.input", lambda *a, **k: "")

    rc = cli.run_repl(Settings(workspace=tmp_path / "ws"), None, Console())
    assert rc == 0

    # Exactly one run exists — the real goal — and no command-named junk run.
    runs = RunStore(tmp_path / "ws").list()
    assert len(runs) == 1
    assert runs[0].goal == "Build a tiny adder module"
    assert not any(r.slug in {"help", "runs", "view"} for r in runs)
    assert (runs[0].path / "build" / "main.py").exists()


def test_freetext_goal_drives_the_run(tmp_path):
    # Any free-text goal runs end-to-end; the goal is persisted as the run task.
    goal = "Build a tiny temperature converter library"
    h = Harness(Settings(workspace=tmp_path / "ws"), goal=goal)
    try:
        assert h.run() == "done"
        assert h.engine.run_task() == goal
        assert (h.ctx.exec_dir / "main.py").exists()
    finally:
        h.close()


def test_clarifying_questions_recorded_as_decisions(tmp_path):
    h = _harness(tmp_path)
    try:
        # Seed a clarified intent that carries an open question.
        intent = ClarifiedIntent(
            task="do a thing",
            items=[IntentItem(id="core", text="do a thing")],
            output_spec="a module",
            open_questions=["Which units?"],
        )
        h.ctx.memory.write_artifact("clarify", intent)
        h.orchestrator.ask_user = lambda q: "metric"
        h.orchestrator._after_clarify()

        updated = h.ctx.memory.read_artifact("clarify", ClarifiedIntent)
        assert updated.open_questions == []  # consumed
        assert any("metric" in d.statement for d in updated.decisions)
    finally:
        h.close()


def test_plan_decline_then_revise_converges(tmp_path):
    # First approval is declined with feedback; the run folds it in, re-plans,
    # and converges on the second pass (auto-approved).
    h = _harness(tmp_path)
    try:
        calls = {"n": 0}

        def confirm(_q):
            calls["n"] += 1
            return calls["n"] > 1  # decline once, then approve

        h.orchestrator.confirm = confirm
        h.orchestrator.ask_user = lambda q: "also expose a reset capability"

        assert h.run() == "done"
        assert calls["n"] >= 2  # the gate was hit at least twice
        intent = h.ctx.memory.read_artifact("clarify", ClarifiedIntent)
        assert any("reset capability" in i.text for i in intent.items)
    finally:
        h.close()


def test_revision_loop_reruns_and_converges(tmp_path):
    h = _harness(tmp_path)
    try:
        assert h.run() == "done"
        assert h.orchestrator.apply_revision("Add delete support") == "done"
        intent = h.ctx.memory.read_artifact("clarify", ClarifiedIntent)
        assert any(i.text == "Add delete support" for i in intent.items)
        # PRD coverage stayed total despite the new intent item.
        assert all(v == "passed" for v in _statuses(h).values())
    finally:
        h.close()


# --------------------------------------------------------------------------- #
# Auditor: ensemble aggregation (split / fail / pass routing)
# --------------------------------------------------------------------------- #
def _verdict(correctness, completeness, adherence) -> JudgeVerdict:
    pairs = {"correctness": correctness, "completeness": completeness, "spec_adherence": adherence}
    return JudgeVerdict(
        facets=[FacetVerdict(facet=f, verdict=v, score=0.5, reasons=[f"{f}:{v}"]) for f, v in pairs.items()],
        overall="pass" if all(v == "pass" for v in pairs.values()) else "fail",
    )


def test_judge_aggregation_states(tmp_path):
    h = _harness(tmp_path)
    try:
        auditor = Auditor(h.ctx)
        judges = [
            _verdict("pass", "fail", "pass"),   # 1 completeness fail
            _verdict("fail", "fail", "pass"),   # +correctness fail, +completeness fail
            _verdict("pass", "fail", "pass"),   # +completeness fail
        ]
        agg = {a.facet: a.state for a in auditor._aggregate(judges)}
        assert agg["completeness"] == "confident_fail"   # 3 fails
        assert agg["correctness"] == "split"             # exactly 1 fail
        assert agg["spec_adherence"] == "confident_pass" # 0 fails
    finally:
        h.close()


def test_deterministic_checks_catch_uncovered_intent(tmp_path):
    h = _harness(tmp_path)
    try:
        # Drive to a built state, then corrupt the PRD so it misses an intent item.
        h.run()
        prd = h.ctx.memory.read_artifact("prd", __import__("harness.models", fromlist=["PRD"]).PRD)
        prd.requirements = prd.requirements[:-1]  # drop one requirement's coverage
        h.ctx.memory.write_artifact("prd", prd)
        result = Auditor(h.ctx).sweep(attempt=99)
        assert result.decision == "expert_rerun"
        assert result.responsible_step == "prd"
        assert not result.deterministic_passed
    finally:
        h.close()


# --------------------------------------------------------------------------- #
# Sandbox + egress proxy (isolation / gateway control)
# --------------------------------------------------------------------------- #
def test_reasoning_profile_forbids_exec(tmp_path):
    profile = profile_for("planner", workspace=tmp_path, exec_dir=tmp_path / "build")
    sb = make_sandbox(profile, "subprocess")
    res = sb.run("echo hi", cwd=tmp_path / "build")
    assert res.exit_code == 126  # execution forbidden for a reasoning profile


def test_execution_profile_runs(tmp_path):
    profile = profile_for("implementer", workspace=tmp_path, exec_dir=tmp_path / "build")
    sb = make_sandbox(profile, "subprocess")
    res = sb.run("echo hello", cwd=tmp_path / "build")
    assert res.ok and "hello" in res.stdout


def test_egress_allowlist():
    allow = ["en.wikipedia.org", "anthropic.com"]
    assert host_allowed("https://en.wikipedia.org/wiki/MCP", allow)
    assert host_allowed("https://api.anthropic.com/v1", allow)  # subdomain match
    assert not host_allowed("https://evil.example.com/x", allow)


def test_proxy_blocks_when_disabled():
    proxy = AllowlistProxy(["en.wikipedia.org"], enabled=False)
    # Allowed host but network disabled -> blocked (no bytes leave the box).
    with pytest.raises(EgressBlocked):
        proxy.fetch("https://en.wikipedia.org/wiki/MCP")
    # Disallowed host -> blocked regardless.
    with pytest.raises(EgressBlocked):
        proxy.fetch("https://evil.example.com")


def test_web_research_writes_note_and_logs_tool_call(tmp_path):
    h = _harness(tmp_path)
    try:
        from harness.tools.web_research import WebResearchTool

        before = h.metrics.tool_calls
        tool = WebResearchTool(h.ctx)
        out = tool("module design", purpose="test")
        assert out.path.endswith(".md")
        assert (h.ctx.memory.research / "module-design.md").exists()
        assert h.metrics.tool_calls == before + 1
    finally:
        h.close()


def test_web_research_prefers_backend_web_search(tmp_path):
    # When the backend exposes a server-side web_search (live mode), research
    # uses it instead of the offline stub, and records it as the source.
    h = _harness(tmp_path)
    try:
        from harness.tools.web_research import WebResearchTool

        h.ctx.backend.web_search = lambda *, query, max_uses=5: (
            f"Live findings about {query}."
        )
        out = WebResearchTool(h.ctx)("async http", purpose="test")
        note = (h.ctx.memory.research / "async-http.md").read_text()
        assert "Live findings about async http." in note
        assert "anthropic:web_search" in note
        assert out.path.endswith("async-http.md")
    finally:
        h.close()


def test_web_search_failure_falls_back_to_offline(tmp_path):
    # A raising web_search must not break the caller — it falls back to the
    # deterministic offline note (no network in the test environment).
    h = _harness(tmp_path)
    try:
        from harness.tools.web_research import WebResearchTool

        def boom(*, query, max_uses=5):
            raise RuntimeError("network down")

        h.ctx.backend.web_search = boom
        out = WebResearchTool(h.ctx)("resilient design", purpose="test")
        note = (h.ctx.memory.research / "resilient-design.md").read_text()
        assert "offline-stub" in note
        assert out.path.endswith("resilient-design.md")
    finally:
        h.close()


def test_all_agents_can_research_except_summarizer(tmp_path):
    # Every Agent subclass (experts + auditor) can reach the shared web_research
    # tool; the summarizer deliberately cannot (it doesn't subclass Agent).
    h = _harness(tmp_path)
    try:
        from harness.agents.auditor import Auditor
        from harness.agents.base import Agent
        from harness.agents.summarizer import Summarizer

        # The orchestrator and every agent share one tool instance.
        assert h.orchestrator.research is h.ctx.research_tool()

        expert = Agent(h.ctx)
        expert.role = "planner"
        out = expert.research("planner background", purpose="plan")
        assert (h.ctx.memory.research / "planner-background.md").exists()
        assert out.path.endswith(".md")

        auditor = Auditor(h.ctx)
        auditor.research("auditor background", purpose="audit")
        assert (h.ctx.memory.research / "auditor-background.md").exists()

        # The summarizer has no research capability.
        assert not hasattr(Summarizer(h.backend), "research")
    finally:
        h.close()


# --------------------------------------------------------------------------- #
# Gateway / swappable models
# --------------------------------------------------------------------------- #
def test_backend_uses_base_url():
    # The live backend points the Anthropic SDK at a gateway when base_url is set
    # (no network call — we only assert the client was configured).
    from harness.llm.anthropic_backend import AnthropicBackend

    backend = AnthropicBackend(
        "claude-sonnet-4-6", base_url="http://localhost:4000", api_key="sk-x"
    )
    assert str(backend._client.base_url).startswith("http://localhost:4000")


def test_make_backend_live_with_gateway_key_only(monkeypatch):
    # A gateway key alone (no ANTHROPIC_API_KEY) still selects the live backend.
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    from harness.llm import make_backend

    backend = make_backend(
        "claude-sonnet-4-6", base_url="http://localhost:4000", api_key="sk-proxy"
    )
    assert backend.name == "anthropic"


# --------------------------------------------------------------------------- #
# State machine
# --------------------------------------------------------------------------- #
def test_state_machine_order_and_reset(tmp_path):
    h = _harness(tmp_path)
    try:
        eng = h.engine
        eng.start_run("t")
        eng.define_pipeline([("a", "r"), ("b", "r"), ("c", "r")])
        assert eng.next_runnable().step_id == "a"
        eng.set_status("a", "passed")
        assert eng.next_runnable().step_id == "b"
        eng.set_status("b", "passed")
        eng.set_status("c", "passed")
        assert eng.next_runnable() is None
        # Re-dispatch b: reset c, b becomes runnable again.
        eng.set_status("b", "needs_revision")
        eng.set_status("c", "pending")
        assert eng.next_runnable().step_id == "b"
        # Signal queue round-trips.
        eng.enqueue_signal("needs_user", {"why": "x"})
        sig = eng.pop_signal()
        assert sig["kind"] == "needs_user" and sig["payload"]["why"] == "x"
        assert eng.pop_signal() is None
    finally:
        h.close()


# --------------------------------------------------------------------------- #
# Per-run tracking: the run store, isolation, migration, and search
# --------------------------------------------------------------------------- #
def test_runstore_allocate_list_get_clear(tmp_path):
    from harness.runs import RunStore

    store = RunStore(tmp_path / "ws")
    a = store.allocate("Build a thing")
    b = store.allocate("Build another thing")

    runs = store.list()
    assert len(runs) == 2
    assert runs[0].id == b.id  # newest first
    assert store.active().id == b.id  # allocate makes it active
    assert store.get("1").id == a.id  # resolve by bare number
    assert store.get(a.id).goal == "Build a thing"

    assert store.clear() == 2
    assert store.list() == []
    assert store.active() is None


def test_runstore_migrate_legacy(tmp_path):
    import sqlite3

    from harness.runs import RunStore

    ws = tmp_path / "ws"
    ws.mkdir()
    # Recreate the pre-runs flat layout: state.sqlite + artifacts at the root.
    conn = sqlite3.connect(ws / "state.sqlite")
    conn.execute("CREATE TABLE run (id INTEGER PRIMARY KEY, task TEXT, status TEXT, created_at REAL)")
    conn.execute("INSERT INTO run VALUES (1, 'Legacy goal', 'done', 0)")
    conn.commit()
    conn.close()
    (ws / "artifacts").mkdir()
    (ws / "artifacts" / "spec.json").write_text("{}", encoding="utf-8")

    store = RunStore(ws)
    meta = store.migrate_legacy()
    assert meta is not None and meta.id == "run-0001-legacy"
    assert meta.goal == "Legacy goal"
    assert (meta.path / "state.sqlite").exists()
    assert (meta.path / "artifacts" / "spec.json").exists()
    assert not (ws / "state.sqlite").exists()  # moved, not copied
    assert store.migrate_legacy() is None  # idempotent


def test_two_runs_are_isolated(tmp_path):
    from harness.runs import RunStore

    ws = tmp_path / "ws"
    h1 = Harness(Settings(workspace=ws), goal="Build a CSV to JSON converter")
    try:
        assert h1.run() == "done"
    finally:
        h1.close()

    # A second build is its own run, not a resume of the first.
    store = RunStore(ws)
    rd2 = store.allocate("Build a slugify function").path
    h2 = Harness(Settings(workspace=ws), goal="Build a slugify function", run_dir=rd2)
    try:
        assert h2.run() == "done"
    finally:
        h2.close()

    runs = store.list()
    assert {r.num for r in runs} == {1, 2}
    assert {r.goal for r in runs} == {
        "Build a CSV to JSON converter",
        "Build a slugify function",
    }
    # Each run has its own materialized build.
    for r in runs:
        assert (r.path / "build" / "main.py").exists()


def test_run_retriever_picks_match_or_none(tmp_path):
    from harness.llm import FakeBackend
    from harness.retrieval import RunRetriever
    from harness.runs import RunMeta

    runs = [
        RunMeta(id="run-0001-csv", num=1, slug="csv",
                goal="Build a CSV to JSON converter", status="done",
                created_at=1, updated_at=1, summary="csv tool", tools=["convert"]),
        RunMeta(id="run-0002-obsidian", num=2, slug="obsidian",
                goal="Build an Obsidian vault MCP server", status="done",
                created_at=2, updated_at=2, summary="vault notes server",
                tools=["create_note", "search_notes"]),
    ]
    retriever = RunRetriever(FakeBackend())
    match = retriever.search("let's pick up on the obsidian vault", runs)
    assert match is not None and match.run_id == "run-0002-obsidian"
    # No overlap => no match, so the caller starts fresh instead of guessing.
    assert retriever.search("write me a haiku about turtles", runs) is None


# --------------------------------------------------------------------------- #
# Stub fix: a truncated live generation surfaces, never silently stubs
# --------------------------------------------------------------------------- #
def test_truncated_parse_raises_instead_of_stub():
    from types import SimpleNamespace

    from harness.llm.anthropic_backend import AnthropicBackend
    from harness.llm.base import TruncatedGenerationError
    from harness.logging_setup import get_logger

    class _Resp:
        parsed_output = None
        stop_reason = "max_tokens"
        usage = SimpleNamespace(input_tokens=1, output_tokens=2)

    class _Stream:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def get_final_message(self):
            return _Resp()

    class _Messages:
        def __init__(self):
            self.calls = 0

        def stream(self, **kwargs):
            self.calls += 1
            return _Stream()

    backend = AnthropicBackend.__new__(AnthropicBackend)  # skip the SDK import
    backend.model = "claude-sonnet-4-6"
    backend._client = SimpleNamespace(messages=_Messages())
    backend._log = get_logger("anthropic")

    with pytest.raises(TruncatedGenerationError):
        backend.parse(
            role="implementer", system="s", user="u",
            schema=Implementation, fixture=lambda: None,
        )
    # It retried once with thinking disabled before giving up — and never
    # substituted the offline stub fixture.
    assert backend._client.messages.calls == 2


def test_dispatch_fails_step_on_truncation(tmp_path, monkeypatch):
    from harness.llm.base import TruncatedGenerationError

    h = _harness(tmp_path)
    original = h.backend.parse

    def parse(*, role, **kwargs):
        if role == "implementer":  # simulate a live max_tokens truncation
            raise TruncatedGenerationError(role=role, stop_reason="max_tokens")
        return original(role=role, **kwargs)

    monkeypatch.setattr(h.backend, "parse", parse)
    try:
        with pytest.raises(TruncatedGenerationError):
            h.run()
        assert h.engine.get_step("implement").status == "failed"
        assert not (h.ctx.exec_dir / "main.py").exists()  # no stub build written
    finally:
        h.close()
