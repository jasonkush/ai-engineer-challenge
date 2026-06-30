"""Orchestrator — the streaming, sole user interface.

The top-level agent: owns the user dialogue, the workflow state machine, the
delegation decisions, and the re-run loop. It owns intake/clarification directly
(interface work) but delegates all expert/domain reasoning to the experts — it
is a coordinator, not a doer.

Responsibilities:
  * stream narration to the user (PDF: streaming response agent)
  * drive the persisted state machine; on restart, resume from the exact step
  * dispatch each phase to its expert; materialize the build to disk
  * run the auditor gate and route its decision:
      proceed          -> advance
      expert_rerun     -> mark the responsible step needs_revision, reset stale
                          downstream, bounded retry; on non-convergence surface
                          to the user via the async revision loop
      workflow_resolve -> pin an assumption onto ClarifiedIntent and re-dispatch
                          (one orchestrator reasoning step; no extra judges)
  * expose the revision loop: view what was built, then ask for changes
"""

from __future__ import annotations

import threading
from typing import Callable

from ..hooks import HookContext
from ..llm.base import TruncatedGenerationError
from ..models import (
    AuditResult,
    ClarifiedIntent,
    Decision,
    DeterministicCheck,
    Implementation,
)
from .auditor import Auditor
from .base import Agent
from .context import RunContext


class _Expert(Agent):
    """A generic expert: identity (role) + the hooked parse from Agent.

    What each expert *does* is supplied by its phase's prompt + fixture; the
    class gives it a role (so effort, hooks, and the trail attribute it
    correctly) and keeps the delegation boundary explicit.
    """

    def __init__(self, ctx: RunContext, role: str) -> None:
        self.role = role
        super().__init__(ctx)


class Orchestrator:
    def __init__(
        self,
        ctx: RunContext,
        pipeline,
        on_text: Callable[[str], None] | None = None,
        ask_user: Callable[[str], str] | None = None,
        confirm: Callable[[str], bool] | None = None,
        summarizer=None,
    ) -> None:
        self.ctx = ctx
        self.pack = pipeline
        self.on_text = on_text
        self.summarizer = summarizer
        # Interaction callbacks. Defaults are non-interactive (auto-proceed) so
        # tests and piped/headless runs work unchanged; the CLI injects
        # stdin-backed versions when attached to a TTY.
        self.ask_user = ask_user or (lambda _q: "")
        self.confirm = confirm or (lambda _q: True)
        self.phases = {p.step_id: p for p in pipeline.phases}
        self.auditor = Auditor(ctx)
        # Shared web_research tool — the same instance every agent reaches via
        # Agent.research, so egress is gated once and notes are shared.
        self.research = ctx.research_tool()
        # One expert per distinct expert role in the pipeline.
        self.experts: dict[str, _Expert] = {}
        for p in pipeline.phases:
            self.experts.setdefault(p.role, _Expert(ctx, p.role))
        self._setup_done = False
        self._plan_approved = False

    # -- narration (the orchestrator is the sole user-facing interface) ----- #
    def say(self, text: str) -> None:
        """Stream a line to the user.

        Narration is echoed straight to the stream rather than round-tripped
        through the model: status lines are the orchestrator's own words, so an
        LLM call to re-emit them would only add latency and cost. The genuine
        model work lives in the experts and the ensemble judge.
        """

        if self.on_text:
            self.on_text(text + "\n")

    def _with_heartbeat(self, fn: Callable[[], object], interval: float = 4.0) -> object:
        """Run a blocking call while emitting a periodic heartbeat dot.

        Long live calls (notably the implementer) stream internally but only
        return when complete; without this the terminal looks frozen. The beat
        thread is the *only* writer while `fn` runs, so it can't interleave with
        `say()`. Fast offline calls finish before the first tick, so they emit
        nothing.
        """

        if not self.on_text:
            return fn()
        stop = threading.Event()
        emitted = {"any": False}

        def beat() -> None:
            while not stop.wait(interval):
                self.on_text("·")
                emitted["any"] = True

        t = threading.Thread(target=beat, daemon=True)
        t.start()
        try:
            return fn()
        finally:
            stop.set()
            t.join(timeout=1.0)
            if emitted["any"]:
                self.on_text("\n")

    # -- the run loop ------------------------------------------------------ #
    def _ensure_setup(self) -> None:
        """Define the pipeline (idempotent) and announce fresh vs resume.

        Idempotent on the persisted state: `start_run` / `define_pipeline` are
        no-ops on an existing workspace, which is exactly what makes resume work
        — a second process on the same workspace picks up the saved statuses.
        """

        if self._setup_done:
            return
        engine = self.ctx.engine
        fresh = engine.start_run(self.pack.task)
        pipeline = [(p.step_id, p.role) for p in self.pack.phases] + [("audit", "auditor")]
        engine.define_pipeline(pipeline)

        if fresh:
            self.say(f"▶ New run. Goal: {self.pack.task}")
            # Demonstrate the shared web-research agent-as-tool (writes to memory).
            self.research(
                f"background for: {self.pack.task}",
                purpose="inform planning",
                step_id="clarify",
            )
        else:
            done = [s.step_id for s in engine.all_steps() if s.status == "passed"]
            self.say(f"⟳ Resuming run. Already complete: {done or '(none)'}")
        self._setup_done = True

    def _advance(self) -> tuple[str, str | None]:
        """Run exactly one step.

        Returns (outcome, step_id) where outcome is 'continue' | 'done' |
        'blocked'. `step_id` is the step that just ran (on 'continue').
        """

        engine = self.ctx.engine
        step = engine.next_runnable()
        if step is None:
            return "done", None
        if step.status == "blocked":
            return "blocked", None
        if step.step_id == "audit":
            self._audit_gate()
        else:
            self._dispatch(step.step_id)
        return "continue", step.step_id

    def step_once(self) -> str | None:
        """Advance one step and return its id (None if the pipeline is complete).

        Useful for the crash-resume demo: drive a few steps, kill the process,
        then `run()` from a fresh process continues from the persisted state.
        """

        self._ensure_setup()
        step = self.ctx.engine.next_runnable()
        if step is None or step.status == "blocked":
            return None
        _, sid = self._advance()
        return sid

    def run(self) -> str:
        self._ensure_setup()
        while True:
            outcome, sid = self._advance()
            if outcome == "done":
                self.ctx.engine.set_run_status("done")
                self._final_summary()
                return "done"
            if outcome == "blocked":
                self.say("⏸ Blocked — awaiting changes (revision loop).")
                self.ctx.engine.set_run_status("blocked")
                return "blocked"
            # Interaction points, fired right after a phase first completes.
            # On resume these phases are already `passed`, so they don't re-run
            # and these hooks don't re-fire.
            if sid == "clarify":
                self._after_clarify()
            elif sid == "plan":
                if not self._approve_plan():
                    # Declined: feedback was folded in and the pipeline reset
                    # back to plan; loop around to re-plan and re-confirm.
                    continue

    # -- interaction: clarifying questions + plan approval ----------------- #
    def _after_clarify(self) -> None:
        """If intake surfaced open questions, ask the user and record answers.

        Answers are pinned onto the intent as Decisions so they flow into every
        downstream prompt (and the audit context) without an extra clarify call.
        """

        intent = self.ctx.memory.read_artifact("clarify", ClarifiedIntent)
        if intent is None or not intent.open_questions:
            return
        self.say("❓ A few questions before I plan:")
        changed = False
        for q in intent.open_questions:
            answer = self.ask_user(f"   • {q}").strip()
            if not answer:
                continue
            decision = Decision(
                id=f"answer-{len(intent.decisions) + 1}",
                statement=f"Q: {q} → A: {answer}",
                rationale="User-provided clarification at intake.",
            )
            intent.decisions.append(decision)
            self.ctx.memory.append_note("decisions.md", f"- {decision.statement}")
            changed = True
        intent.open_questions = []  # consumed
        if changed:
            self.ctx.memory.write_artifact("clarify", intent)
            self.say("   ✓ Noted — folding your answers into the plan.")

    def _approve_plan(self) -> bool:
        """Summarize the plan for the user and ask for approval before building.

        Returns True to proceed; False means feedback was folded in and the
        pipeline was reset to re-plan (the run loop will retry).
        """

        if self._plan_approved:
            return True
        from ..models import Plan  # local import to avoid a cycle at module load

        plan = self.ctx.memory.read_artifact("plan", Plan)
        self.say("\n📋 Here's the plan:")
        if plan is not None:
            fallback = plan.summary
            summary = (
                self.summarizer.plan_summary(
                    self.pack.task, plan.model_dump_json(), fallback
                )
                if self.summarizer
                else fallback
            )
            for para in summary.split("\n"):
                self.say(f"   {para}")
        if not self.confirm("Proceed with this plan?"):
            feedback = self.ask_user("What should change? ").strip()
            if feedback:
                self._fold_revision(feedback)
                self.say(f"   ↻ Re-planning with: {feedback}")
            else:
                # No feedback given — treat as approval to avoid a stall.
                self._plan_approved = True
                return True
            return False
        self._plan_approved = True
        self.say("   ✓ Approved — implementing.")
        return True

    # -- phase dispatch ---------------------------------------------------- #
    def _dispatch(self, step_id: str) -> None:
        engine = self.ctx.engine
        phase = self.phases[step_id]
        attempt = engine.increment_attempt(step_id)
        engine.set_status(step_id, "running")
        suffix = f" (re-run, attempt {attempt})" if attempt > 1 else ""
        fallback = phase.summary or f"Running `{step_id}`."
        line = (
            self.summarizer.progress(self.pack.task, fallback, fallback)
            if self.summarizer
            else fallback
        )
        self.say(f"→ {line}{suffix}")

        deps = self._load_deps(phase)
        user, fixture = phase.build(self.ctx, deps, attempt)
        expert = self.experts[phase.role]
        try:
            artifact = self._with_heartbeat(
                lambda: expert.parse(
                    step_id=step_id,
                    attempt=attempt,
                    system=phase.system,
                    user=user,
                    schema=phase.schema,
                    fixture=fixture,
                    think=phase.think,
                )
            )
        except TruncatedGenerationError as e:
            # The model's output was truncated (token budget). We deliberately do
            # NOT fall back to the offline stub fixture — that would report a
            # green build of `*-ok` stubs. Mark the step failed and surface it.
            engine.set_status(
                step_id, "failed",
                f"generation exceeded token budget (stop_reason={e.stop_reason})",
            )
            self.say(
                f"   ✗ `{step_id}` failed: the model's output was truncated "
                "(exceeded the token budget). No stub was substituted — see the trail."
            )
            raise

        # Optional second pass (the implementer fills each file body from the
        # manifest via its own per-file stream call). No-op offline / when unset.
        if phase.refine is not None:
            artifact = self._with_heartbeat(
                lambda a=artifact: phase.refine(self.ctx, a, attempt)
            )

        path = self.ctx.memory.write_artifact(step_id, artifact)
        engine.set_artifact(step_id, str(path))

        if step_id == "implement":
            self._materialize(artifact)  # type: ignore[arg-type]

        # Cheap coverage check inline, right after this step — catches e.g. a
        # spec that drops a PRD requirement before the expensive `implement`
        # step ever runs off it, instead of only at the final audit sweep.
        check = self.auditor.coverage_check(step_id)
        if check is not None and not check.passed:
            self._handle_coverage_failure(step_id, check, attempt)
            return

        engine.set_status(step_id, "passed")

    def _handle_coverage_failure(
        self, step_id: str, check: DeterministicCheck, attempt: int
    ) -> None:
        engine = self.ctx.engine
        self.say(f"   ❌ {check.name} — {check.detail}")
        self.auditor.persist_coverage_failure(step_id, check, attempt)
        budget = self.ctx.settings.retry.attempts_for(step_id)
        if attempt >= budget:
            engine.set_status(step_id, "blocked", "retries exhausted")
            engine.enqueue_signal(
                "needs_user", {"step": step_id, "reason": check.detail, "attempts": attempt}
            )
            self.say(
                f"   ⏸ `{step_id}` did not converge after {attempt} attempts. "
                "Surfacing to the revision loop."
            )
            return
        self.say(f"   ↩ Re-dispatching `{step_id}` (coverage check failed; reason recorded to disk).")
        engine.set_status(step_id, "needs_revision", check.detail)

    def _load_deps(self, phase) -> dict:
        deps: dict = {}
        for dep_id, model in phase.deps:
            art = self.ctx.memory.read_artifact(dep_id, model)
            if art is not None:
                deps[dep_id] = art
        return deps

    def _materialize(self, impl: Implementation) -> None:
        """Write the built source to the execution dir (separate from memory).

        The dir is cleared first so a re-dispatched/revised build can't inherit
        orphaned files from a previous attempt. Each file's path is confined to
        exec_dir: `exec_dir / f.path` silently drops exec_dir if f.path is
        absolute (a pathlib quirk), and an unresolved `..` is honored by the
        filesystem at write time — either lets model-generated output escape the
        sandbox and write anywhere on disk the process can reach. We resolve and
        re-check containment before any write.
        """

        import shutil

        if self.ctx.exec_dir.exists():
            shutil.rmtree(self.ctx.exec_dir)
        self.ctx.exec_dir.mkdir(parents=True, exist_ok=True)
        root = self.ctx.exec_dir.resolve()
        for f in impl.files:
            dest = (self.ctx.exec_dir / f.path).resolve()
            if dest != root and root not in dest.parents:
                raise ValueError(
                    f"implementation file path escapes the build dir: {f.path!r}"
                )
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_text(f.content, encoding="utf-8")
        self.say(f"  built {len(impl.files)} files into {self.ctx.exec_dir}")

    # -- auditor gate + decision routing ---------------------------------- #
    def _audit_gate(self) -> None:
        engine = self.ctx.engine
        attempt = engine.increment_attempt("audit")
        engine.set_status("audit", "running")
        suffix = f" (re-run, attempt {attempt})" if attempt > 1 else ""
        self.say(f"⚖ Reviewing the build — coverage, then boot/tests, then a judge panel{suffix}.")

        result = self._with_heartbeat(lambda: self.auditor.sweep(attempt))
        engine.set_status("audit", "running", result.decision)
        self.ctx.registry.emit(
            "post_audit",
            HookContext(role="auditor", step_id="audit", attempt=attempt, output=result.model_dump()),
        )
        self._announce_audit(result)

        if result.decision == "proceed":
            engine.set_status("audit", "passed", "all gates cleared")
        elif result.decision == "expert_rerun":
            self._handle_rerun(result)
        elif result.decision == "workflow_resolve":
            self._handle_split(result)

    def _announce_audit(self, result: AuditResult) -> None:
        for c in result.deterministic:
            mark = "✅" if c.passed else "❌"
            self.say(f"   {mark} {c.name}" + (f" — {c.detail}" if c.detail and not c.passed else ""))
        if result.judged:
            for a in result.facet_aggregates:
                self.say(f"   judge[{a.facet}]: {a.state} (fail {a.fail_votes}/pass {a.pass_votes})")
        self.say(f"   decision: {result.decision} — {result.decision_reason}")

    def _handle_rerun(self, result: AuditResult) -> None:
        engine = self.ctx.engine
        target = result.responsible_step or "implement"
        target_step = engine.get_step(target)
        assert target_step is not None
        budget = self.ctx.settings.retry.attempts_for(target)

        if target_step.attempts >= budget:
            # Non-convergence — surface to the user via the async revision loop.
            engine.set_status("audit", "blocked", "retries exhausted")
            engine.enqueue_signal(
                "needs_user",
                {"step": target, "reason": result.decision_reason, "attempts": target_step.attempts},
            )
            self.say(
                f"   ⏸ `{target}` did not converge after {target_step.attempts} attempts. "
                "Surfacing to the revision loop."
            )
            return

        self.say(f"   ↩ Re-dispatching `{target}` (audit reasons recorded to disk).")
        engine.set_status(target, "needs_revision", result.decision_reason)
        self._reset_after(target_step.order_idx)

    def _handle_split(self, result: AuditResult) -> None:
        """Workflow-level resolution of an ambiguous audit split.

        A split means the judges disagree — ambiguity, not a clear failure. The
        orchestrator stops and *asks the user* how to resolve it; with no answer
        (headless/`--yes`) it falls back to pinning the spec as written. Either
        way it records an explicit Decision onto the intent and re-dispatches the
        implementation, which re-enters the bounded re-run loop.
        """

        engine = self.ctx.engine
        intent = self.ctx.memory.read_artifact("clarify", ClarifiedIntent)
        assert intent is not None
        facets = ", ".join(a.facet for a in result.split_facets())

        self.say(f"   ⚠ Reviewers split on [{facets}] — that's ambiguity, not a clear failure.")
        answer = self.ask_user(
            f"How should I resolve the split on [{facets}]? "
            "(press enter to follow the spec as written)"
        ).strip()
        if answer:
            statement = f"Resolved split on [{facets}] per user direction: {answer}"
            rationale = "User-directed resolution of an ambiguous audit split."
        else:
            statement = f"Resolved split on [{facets}] by pinning the spec's stated behavior."
            rationale = "Split indicates ambiguity, not wrongness; pin the explicit spec to disambiguate."

        decision = Decision(
            id=f"resolve-{len(intent.decisions) + 1}", statement=statement, rationale=rationale
        )
        intent.decisions.append(decision)
        self.ctx.memory.write_artifact("clarify", intent)
        self.ctx.memory.append_note("decisions.md", f"- {decision.statement} — {decision.rationale}")
        self.say(f"   🧭 {decision.statement}")

        # Re-dispatch implementation against the disambiguated intent.
        impl_step = engine.get_step("implement")
        assert impl_step is not None
        engine.set_status("implement", "needs_revision", "re-dispatched after split resolution")
        self._reset_after(impl_step.order_idx)

    def _reset_after(self, order_idx: int) -> None:
        """Reset every step strictly after `order_idx` to pending (stale artifacts)."""

        for s in self.ctx.engine.all_steps():
            if s.order_idx > order_idx and s.status != "pending":
                self.ctx.engine.set_status(s.step_id, "pending", "reset: upstream re-dispatched")

    # -- revision loop (view what was built + ask for changes) ------------- #
    def view(self) -> str:
        """Render what was implemented (for the user to review)."""

        impl = self.ctx.memory.read_artifact("implement", Implementation)
        if impl is None:
            return "(nothing built yet)"
        lines = [f"Built artifact: {impl.summary}", "Files:"]
        for f in impl.files:
            lines.append(f"  - {f.path}")
        lines.append(f"Tools exposed: {', '.join(impl.tools_exposed)}")
        verdict = self.ctx.engine.get_step("audit")
        if verdict and verdict.last_audit_path:
            lines.append(f"Audit verdict: {verdict.last_audit_path}")
        return "\n".join(lines)

    def _fold_revision(self, request: str) -> str:
        """Add `request` as a new intent item and reset the pipeline after clarify.

        Shared by the plan-approval decline path and the post-build revision
        loop: the change ripples through plan → coverage → spec → build → audit,
        the same machinery re-entered.
        """

        from ..models import IntentItem

        intent = self.ctx.memory.read_artifact("clarify", ClarifiedIntent)
        assert intent is not None
        new_id = f"revision-{len([i for i in intent.items if i.id.startswith('revision-')]) + 1}"
        intent.items.append(IntentItem(id=new_id, text=request, category="functional"))
        self.ctx.memory.write_artifact("clarify", intent)

        clarify_step = self.ctx.engine.get_step("clarify")
        assert clarify_step is not None
        self._reset_after(clarify_step.order_idx)
        self._plan_approved = False  # a changed plan must be re-approved
        return new_id

    def apply_revision(self, request: str) -> str:
        """User asks for a change after the build. Fold it in and re-run."""

        new_id = self._fold_revision(request)
        self.say(f"✎ Revision accepted: '{request}' (intent item `{new_id}`).")
        self.ctx.engine.set_run_status("running")
        return self.run()

    def _final_summary(self) -> None:
        """Report the finished build with concrete file paths the user can open."""

        impl = self.ctx.memory.read_artifact("implement", Implementation)
        self.say("\n✓ Done — all phases passed and the build was audited.")
        if impl is not None:
            self.say(f"  {impl.summary}")
            self.say(f"  Files (in {self.ctx.exec_dir}):")
            for f in impl.files:
                self.say(f"    - {self.ctx.exec_dir / f.path}")
            if impl.tools_exposed:
                self.say(f"  Exposes: {', '.join(impl.tools_exposed)}")
            self.say(f"  Boot:  {impl.boot_check}")
            self.say(f"  Tests: {impl.test_command}")
        audit = self.ctx.engine.get_step("audit")
        if audit and audit.last_audit_path:
            self.say(f"  Audit verdict: {audit.last_audit_path}")
        self.say("  Review with `harness view`; request changes with `harness revise \"…\"`.")
