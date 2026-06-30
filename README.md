# Arkham AI Engineer Challenge — a resilient multi-agent build harness

A hand-rolled multi-agent harness that takes **any free-text request** and drives it through a **Planning → PRD → Spec → Implementation** flow, gated by a separate **auditor**, with a **re-run loop**, **crash-resume**, and a **streaming orchestrator** as the sole user interface.

> PRD = Product Requirements Document. PDF = the assignment brief. MCP = Model Context Protocol (the example task the assignment suggested building).

---

## What problem does this solve?

The assignment is graded as a test of **how well an AI agent system is orchestrated**, not how good the underlying language model is. The brief says it plainly:

> "subagent delegation, task tracking, auditing and re-running logic … will have the most importance." "We won't evaluate the quality of the model responses nor the LLM selection."

In plain terms: the user wants a system where they can type **any build request** in a sentence — "build me a CSV-to-JSON converter," "build an Obsidian-vault MCP server" — and have it:

1. **Ask clarifying questions** if the request is ambiguous, instead of guessing.
2. **Show a plan and wait for approval** before writing any code.
3. **Delegate** the actual work to specialist sub-agents (a planner, a requirements writer, a spec writer, an implementer) rather than one model doing everything.
4. **Check its own work** — an independent auditor verifies the build actually satisfies the request, and automatically retries the responsible step if it doesn't.
5. **Survive being killed.** If the process crashes or is stopped mid-build, restarting it picks up exactly where it left off instead of starting over.
6. **Let the user review and revise** the result afterward in plain English.

This repo is that system. The model behind it is an interchangeable detail — swappable via one environment variable — because the thing being graded (and the thing this README explains) is the **harness**: the state machine, the delegation graph, the audit gate, and the safety boundaries around all of it. See [PLAN.md](PLAN.md) for the full design rationale.

---

## Quickstart

The project is managed with [uv](https://docs.astral.sh/uv/), a fast Python package manager:

```bash
uv sync                     # create the env + install from the lockfile

# Interactive session: prompt → run → answer questions → revise → exit
uv run harness               # or: uv run harness chat

# Or one-shot with a goal (offline, deterministic — no API key, no cost):
uv run harness run "Build a CLI that converts CSV to JSON" --reset
```

Type what you want built. The orchestrator plans it, **stops to ask if anything is ambiguous**, gets your approval, builds, and reports the files — then you can type follow-ups to revise, or `/exit`. Slash commands: `/runs`, `/resume`, `/view`, `/status`, `/trace`, `/help`, `/exit`.

The harness picks its backend automatically — no setup required to try it:

| Backend | When | What runs |
|---|---|---|
| **Offline** (default here) | no `ANTHROPIC_API_KEY` set | a deterministic "fake" oracle synthesizes a small, valid build for any goal — every behavior (state machine, audit, re-run, resume, hooks, sandboxing) is exercised with no key and no spend |
| **Live** | `export ANTHROPIC_API_KEY=…` | the real Anthropic software development kit (SDK) generates real artifacts from your request, using streaming + structured outputs |

```bash
cp .env.example .env          # then put your key in it
uv run harness run "Build a Markdown table formatter"   # now runs LIVE
```

`.env` is **gitignored** and never read by the test suite (tests stay offline regardless of your local file); a real exported `ANTHROPIC_API_KEY` always wins over it. See the [secrets callout](#key-design-choices) below for the full handling.

---

## The solution at a glance

The changed/added surface isn't one feature — it's six cooperating layers. Rather than listing every file in build order, here they are grouped by what each layer is responsible for:

```
harness/
│
├── ORCHESTRATION SPINE — the state machine + delegation graph
│   ├── state.py              SQLite WorkflowEngine: status, attempts, artifacts, resume, signals
│   ├── pipeline.py            the 5 phases (Clarify→Plan→PRD→Spec→Implement) defined as data
│   ├── agents/orchestrator.py the sole user-facing agent: dialogue, dispatch, re-run, revision
│   ├── agents/phase.py        PhaseDef — the data-driven phase contract
│   ├── agents/context.py      RunContext — shared services every agent acts through
│   ├── agents/base.py         Agent base — wraps every call in the hook lifecycle
│   └── agents/summarizer.py   cheap one-line narration for the live CLI
│
├── VALIDATION LAYER — the auditor (the centerpiece gate)
│   ├── agents/auditor.py      two-layer gate: deterministic coverage checks + 3x ensemble judge
│   └── models.py              typed artifacts (Pydantic) = the validation-rules layer itself
│
├── SAFETY LAYER — sandboxing + egress control
│   ├── sandbox/profile.py     per-role profiles: what each agent may mount/execute/reach
│   ├── sandbox/proxy.py       deny-by-default egress allowlist (the one network choke point)
│   ├── sandbox/docker_backend.py     real `--network none`, read-only-rootfs isolation
│   ├── sandbox/subprocess_backend.py always-available fallback (so a missing Docker never blocks the demo)
│   ├── sandbox/factory.py     picks Docker when present, else subprocess
│   └── sandbox/base.py        the Sandbox / ExecResult interface both backends implement
│
├── MEMORY & RUN HISTORY — everything persisted to disk
│   ├── memory.py               filesystem-as-memory + a MANIFEST index per run
│   ├── runs.py                 per-run directories, registry, resume, clear
│   └── retrieval.py            find a past run from free text ("let's continue the obsidian vault")
│
├── LLM BACKEND — swappable model layer
│   ├── llm/base.py             the LLMBackend interface
│   ├── llm/anthropic_backend.py live: streaming, structured parse, adaptive thinking
│   └── llm/fake_backend.py     offline: deterministic oracle, same interface
│
├── OBSERVABILITY — the required log trail, formalized as hooks
│   ├── hooks.py                 lifecycle hook registry + VerbatimTrailHook + MetricsHook
│   └── logging_setup.py         stdlib logging + traceback wiring
│
├── TOOLS
│   └── tools/web_research.py    web_research(query) — shared agent-as-tool, the only egress path
│
└── INTERFACE & CONFIG
    ├── cli.py                   Rich-rendered streaming command-line interface; run/chat/resume/runs/clear
    ├── config.py                 Settings, retry-policy-as-data, per-role model effort
    ├── env.py                    loads .env (never auto-loaded by the library or tests)
    ├── .env.example               committed placeholder — the real key never is
    └── docs/litellm.config.yaml  model/provider routing for the optional gateway

benchmarks/    a repeatable per-agent quality baseline (separate from the auditor — see Benchmarking)
tests/         offline tests covering every layer above (see Test coverage below)
```

---

## How it works

### 1 — Build lifecycle: what runs in what order

Every run is the same state machine, whether you're testing offline or building for real. Decision diamonds are where the auditor or the user can send a step backward; the two terminal states are the only ways out.

```mermaid
flowchart TD
    Start(["User types a free-text goal"]):::entry --> Clarify["Clarify<br/>(orchestrator drafts ClarifiedIntent)"]:::process
    Clarify --> HasQ{"Open questions?"}:::decision
    HasQ -- yes --> Ask["Ask user, pin answers as Decisions"]:::boundary
    Ask --> Plan
    HasQ -- no --> Plan["Planner<br/>(ordered Plan)"]:::process
    Plan --> Approve{"User approves plan?"}:::decision
    Approve -- "no, + feedback" --> Fold["Fold feedback into intent"]:::boundary
    Fold --> Plan
    Approve -- yes --> PRD["PRD agent<br/>(requirements)"]:::process
    PRD --> Cov1{"Coverage check:<br/>PRD covers intent?"}:::decision
    Cov1 -- "fail, retries left" --> PRD
    Cov1 -- "fail, exhausted" --> Blocked
    Cov1 -- pass --> Spec["Spec agent<br/>(capability surface)"]:::process
    Spec --> Cov2{"Coverage check:<br/>Spec covers PRD?"}:::decision
    Cov2 -- "fail, retries left" --> Spec
    Cov2 -- "fail, exhausted" --> Blocked
    Cov2 -- pass --> Impl["Implementer<br/>(manifest + per-file build)"]:::process
    Impl --> Cov3{"Coverage check:<br/>build exposes Spec tools?"}:::decision
    Cov3 -- "fail, retries left" --> Impl
    Cov3 -- "fail, exhausted" --> Blocked
    Cov3 -- pass --> Audit["Auditor: boots + tests run<br/>(hermetic sandbox)"]:::process
    Audit --> Det{"Boots & tests pass?"}:::decision
    Det -- no --> Rerun1["expert_rerun:<br/>re-dispatch Implementer w/ reasons"]:::boundary
    Rerun1 --> Impl
    Det -- yes --> Judges["3x ensemble judge<br/>(identical prompt, temp 0.8)"]:::process
    Judges --> Agg{"Per-facet rollup"}:::decision
    Agg -- "≥2 judges fail a facet" --> Rerun2["expert_rerun:<br/>re-dispatch Implementer"]:::boundary
    Rerun2 --> Impl
    Agg -- "exactly 1 fails (split)" --> Resolve["workflow_resolve:<br/>orchestrator pins an assumption"]:::boundary
    Resolve --> Impl
    Agg -- "0 fail" --> Done(["Done — summary reported"]):::success
    Blocked(["Blocked — surfaced to the revision loop"]):::failure

    classDef entry fill:#1f6feb,color:#ffffff,stroke:#0d47a1,stroke-width:2px;
    classDef success fill:#2da44e,color:#ffffff,stroke:#1a7431,stroke-width:2px;
    classDef failure fill:#cf222e,color:#ffffff,stroke:#82071e,stroke-width:2px;
    classDef decision fill:#fff8c5,color:#7d4e00,stroke:#9a6700,stroke-width:2px;
    classDef process fill:#ddf4ff,color:#0c2d6b,stroke:#0969da,stroke-width:1px;
    classDef boundary fill:#fbe9eb,color:#7d1a2b,stroke:#cf222e,stroke-width:1.5px,stroke-dasharray: 3 3;
```

**Key design choices:**
- **Bounded retries, not infinite loops.** Each step gets a retry budget (`RetryPolicy.max_attempts`, default 3, per-step overridable — e.g. `implement: 4`) in [`config.py`](harness/config.py). Exhausting it doesn't crash the run; it marks the step `blocked` and queues a `needs_user` signal that the revision loop picks up.
- **Failures and ambiguity route to different owners.** A confident failure (≥2 of 3 judges fail a facet) goes back to the **expert** that produced the bad artifact, with the audit reasons. A 1-of-3 split goes to the **orchestrator**, which pins an explicit assumption onto the intent rather than spinning up a tie-break judge — cheaper and it keeps the coverage chain consistent.
- **The judge panel is gated behind the cheap checks.** Three large-language-model (LLM) calls only happen after deterministic coverage checks and the boot/test run already pass — see [`agents/auditor.py`](harness/agents/auditor.py:57). No tokens spent auditing a build that's already structurally broken.
- **Fail loud on truncation, never silently degrade.** If a live generation call gets cut off by its token budget, the step is marked `failed` and the error surfaces — the harness deliberately does **not** fall back to the offline stub fixture, which would report a fake green build.

### 2 — Trust boundaries: who can reach the network, and where secrets go

This is the part that matters if you're reviewing for safety rather than features. Every agent acts through the same sandbox interface; only one role (web-research) ever gets a path to the outside world, and it's a deny-by-default allowlist, not raw access.

```mermaid
flowchart TD
    User(["You, in a terminal"]):::entry --> CLI["CLI process<br/>(harness run / chat)"]:::process

    subgraph Machine["Your machine — process boundary"]
        CLI
        Secrets[(".env — gitignored<br/>ANTHROPIC_API_KEY")]:::secret
        CLI -. "reads at startup<br/>(real env var always wins)" .-> Secrets

        subgraph Reasoning["Reasoning sandbox — network: none"]
            direction TB
            Planner["Planner / PRD / Spec /<br/>Orchestrator"]:::process
        end

        subgraph ExecBox["Execution sandbox — network: none, allow_exec"]
            direction TB
            Implementer["Implementer-built<br/>code + tests"]:::process
        end

        subgraph AuditBox["Auditor sandbox — hermetic (boot/test exec only)"]
            direction TB
            AuditorNode["Auditor:<br/>boot_check + test_command"]:::process
        end

        subgraph ResearchBox["Web-research sandbox — network: proxy"]
            direction TB
            Research["web_research(query)<br/>tool"]:::process
            Proxy["AllowlistProxy<br/>(deny-by-default)"]:::boundary
            Research --> Proxy
        end

        CLI --> Planner
        CLI --> Implementer
        CLI --> AuditorNode
        Planner -- "web_research(query)" --> Research
        Implementer -- "web_research(query)" --> Research
        Secrets -. "scrubbed — never passed" .-> ExecBox
    end

    subgraph External["External services — outside your machine"]
        Anthropic["api.anthropic.com<br/>(Messages API + judge calls)"]:::ext
        Allowed["duckduckgo.com, en.wikipedia.org,<br/>raw.githubusercontent.com"]:::ext
    end

    Planner -- "API call over TLS" --> Anthropic
    Implementer -- "API call over TLS" --> Anthropic
    AuditorNode -- "3x judge calls" --> Anthropic
    Proxy -- "host on allowlist +<br/>HARNESS_ALLOW_NETWORK=1" --> Allowed
    Proxy -. "blocked: not on allowlist<br/>or network disabled" .-> Denied(["EgressBlocked"]):::failure

    classDef entry fill:#1f6feb,color:#ffffff,stroke:#0d47a1,stroke-width:2px;
    classDef process fill:#ddf4ff,color:#0c2d6b,stroke:#0969da,stroke-width:1px;
    classDef boundary fill:#fff3cd,color:#7a5b00,stroke:#9a6700,stroke-width:1.5px;
    classDef secret fill:#2b2440,color:#f3e8ff,stroke:#6f42c1,stroke-width:2px;
    classDef ext fill:#f0f0f0,color:#24292f,stroke:#57606a,stroke-width:1px;
    classDef failure fill:#cf222e,color:#ffffff,stroke:#82071e,stroke-width:2px;
```

**Key design choices** (see the full [secrets policy](#key-design-choices) below):
- **Network is `none` by default for every role except web-research.** That includes the implementer's execution sandbox and the auditor — a built artifact can't phone home, and audit checks can't depend on the network being up. See [`sandbox/profile.py`](harness/sandbox/profile.py).
- **The allowlist proxy is the single egress choke point.** Every research fetch — live API call or otherwise — flows through [`sandbox/proxy.py`](harness/sandbox/proxy.py)'s `host_allowed()`, so the trail records every attempted egress, allowed or denied.
- **The execution sandbox runs with a scrubbed environment.** Generated/built code cannot read `ANTHROPIC_API_KEY` even if it tried — the key is omitted from the environment the sandbox passes to subprocess/Docker exec.
- **Docker isolation with an honest fallback.** The real isolation backend (`--network none`, ephemeral container off a prebuilt image) is implemented in [`sandbox/docker_backend.py`](harness/sandbox/docker_backend.py); when Docker isn't present, [`sandbox/factory.py`](harness/sandbox/factory.py) falls back to the subprocess backend so the demo never breaks on a missing dependency.

### 3 — Module dependency graph

How the new modules actually import each other — useful for finding where to make a change without reading every file.

```mermaid
graph TD
    CLI["cli.py<br/>(streaming entry point)"]:::entry --> Orchestrator["agents/orchestrator.py"]:::core
    CLI --> Retrieval["retrieval.py"]:::support
    Retrieval --> Runs["runs.py"]:::support

    Orchestrator --> Pipeline["pipeline.py<br/>(phase definitions)"]:::core
    Orchestrator --> Auditor["agents/auditor.py"]:::core
    Orchestrator --> Phase["agents/phase.py"]:::support
    Orchestrator --> Summarizer["agents/summarizer.py"]:::support
    Orchestrator --> State["state.py<br/>(SQLite WorkflowEngine)"]:::core
    Orchestrator --> Memory["memory.py"]:::support
    Orchestrator --> Hooks["hooks.py"]:::support

    Pipeline --> Models["models.py<br/>(typed Pydantic artifacts)"]:::core
    Pipeline --> Context["agents/context.py<br/>(RunContext)"]:::support
    Auditor --> Models
    Auditor --> SandboxPkg["sandbox/"]:::safety

    Context --> LLM["llm/<br/>(pluggable backend)"]:::support
    Context --> SandboxPkg
    Context --> Tools["tools/web_research.py"]:::safety
    Tools --> SandboxPkg
    LLM --> Config["config.py"]:::support
    SandboxPkg --> Proxy["sandbox/proxy.py<br/>(allowlist egress)"]:::safety
    Hooks --> Memory
    Memory --> Runs

    classDef entry fill:#1f6feb,color:#ffffff,stroke:#0d47a1,stroke-width:2px;
    classDef core fill:#ddf4ff,color:#0c2d6b,stroke:#0969da,stroke-width:1.5px;
    classDef support fill:#eef0f2,color:#24292f,stroke:#57606a,stroke-width:1px;
    classDef safety fill:#fff3cd,color:#7a5b00,stroke:#9a6700,stroke-width:1.5px;
```

**Key design choices:**
- **The pipeline is data, not control flow.** [`pipeline.py`](harness/pipeline.py) builds a `list[PhaseDef]` — each phase declares its step id, role, schema, dependencies, and a `build()` closure. The orchestrator just iterates the list, so adding a new phase doesn't touch dispatch logic.
- **The LLM backend is chosen by one boolean.** [`llm/__init__.py`](harness/llm/__init__.py)`.make_backend()` returns `AnthropicBackend` if a key is available, else `FakeBackend` — same interface either way, so the entire harness (state machine, audit, re-run, resume, sandbox) is exercised offline with zero behavioral difference except where the artifact content comes from.
- **`RunContext` is the one object every agent depends on.** [`agents/context.py`](harness/agents/context.py) bundles settings, the backend, memory, the hook registry, the state engine, and the exec dir — new agents take one constructor argument, not eight.

---

## Scope & test coverage

### What's in v0 vs. deliberately deferred

| In scope (v0) | Deferred (see [Future work](#future-work)) |
|---|---|
| One model for every role, set via `HARNESS_MODEL` | Per-role model tiering (cheap model for trivial roles, stronger model for the implementer) |
| In-process SQLite state machine | Temporal-backed durability (the schema is already shaped for it) |
| Registry-ranked run retrieval (model live, lexical offline) | A real tool-use loop letting the orchestrator `grep` across past runs on demand |
| Subprocess sandbox by default; Docker when present | Docker enforced as the only backend |
| 3-judge ensemble with per-facet rollup | Configurable facet weights (the model already supports it; not wired to a knob) |

### Test coverage (`tests/`, all offline, ~9s)

| Area | Representative tests | What's verified |
|---|---|---|
| Core pipeline | `test_full_pipeline_passes`, `test_freetext_goal_drives_the_run` | Any free-text goal flows Clarify→Plan→PRD→Spec→Implement→Audit and converges, with no API key |
| Re-run & resilience | `test_rerun_loop_converges_on_injected_fault`, `test_nonconvergence_blocks_and_surfaces`, `test_crash_resume` | An injected fault is caught and retried to convergence; exhausted retries block and surface; a killed process resumes from its last persisted step |
| Human-in-the-loop | `test_clarifying_questions_recorded_as_decisions`, `test_plan_decline_then_revise_converges`, `test_revision_loop_reruns_and_converges` | Clarifying questions, plan decline/approve, and post-build revision all fold feedback back into the pipeline correctly |
| Auditor logic | `test_judge_aggregation_states`, `test_deterministic_checks_catch_uncovered_intent` | Per-facet pass/split/fail rollup is correct; a coverage gap is caught before the expensive implement step ever runs off it |
| Sandbox & egress | `test_reasoning_profile_forbids_exec`, `test_execution_profile_runs`, `test_egress_allowlist`, `test_proxy_blocks_when_disabled` | Reasoning roles cannot execute code; the implementer/auditor can; network egress is deny-by-default and fails closed when disabled |
| Web-research tool | `test_web_research_writes_note_and_logs_tool_call`, `test_web_research_prefers_backend_web_search`, `test_web_search_failure_falls_back_to_offline`, `test_all_agents_can_research_except_summarizer` | Research notes land on shared memory and the trail; server-side search is preferred; failures degrade gracefully instead of crashing the step |
| Pluggable backend | `test_backend_uses_base_url`, `test_make_backend_live_with_gateway_key_only` | Pointing at a gateway (e.g. LiteLLM) routes through the same Anthropic Messages contract unchanged |
| State & run history | `test_state_machine_order_and_reset`, `test_runstore_allocate_list_get_clear`, `test_runstore_migrate_legacy`, `test_two_runs_are_isolated`, `test_run_retriever_picks_match_or_none` | Step ordering/reset semantics; per-run filesystem isolation; legacy-run migration; finding a past run from free text |
| Failure visibility | `test_truncated_parse_raises_instead_of_stub`, `test_dispatch_fails_step_on_truncation` | A truncated generation fails loudly and is never silently swapped for a fake-passing stub |
| Benchmark | `tests/test_bench.py` (6 tests) | Dataset loading, deterministic + rubric scoring, and report generation against the committed baseline |

```bash
uv run pytest
```

---

## Key design choices

A few non-obvious decisions, gathered in one place:

- **`.env` is gitignored; only `.env.example` is committed.** The command-line interface loads `.env` into the environment at startup, but **a real exported `ANTHROPIC_API_KEY` always wins** over the file, and the library/test suite **never** auto-load `.env` — so tests stay offline regardless of your local config. See [`env.py`](harness/env.py).
- **The key is never written to disk artifacts.** Not the input/output trail, not audit verdicts, not logs — only the Anthropic SDK and `has_api_key()` read it. The execution sandbox also runs built code/tests with that key scrubbed from its environment.
- **Bounded retries everywhere, no infinite loops.** `RetryPolicy.max_attempts` (default 3) in [`config.py`](harness/config.py:71) bounds every re-run path — coverage-check failures, audit `expert_rerun`, and `workflow_resolve`. Exhaustion surfaces to the human via the revision loop rather than looping forever.
- **Cost-aware auditing.** The 3-call judge ensemble only runs after the free, zero-variance deterministic checks (coverage set-diffs + boot/test) already pass — see [`agents/auditor.py`](harness/agents/auditor.py:57).
- **No tiebreak judge for ambiguity.** A 1-of-3 judge split routes to the orchestrator, which pins one explicit assumption onto the `ClarifiedIntent` and re-dispatches — simpler than a 4th judge call, and it keeps the deterministic coverage chain self-consistent.
- **The implementer writes one file per call, not one giant JSON blob.** Early iterations tried generating a whole multi-file build as one structured response and it truncated on anything past a handful of files; the build manifest is now generated first (file list + one-line purpose each), then each file's full body is streamed in its own call — see [`fill_file_bodies`](harness/pipeline.py:188).
- **Generated file paths are re-validated before any write.** `Implementation.files[].path` comes from a model and could in principle contain `..` or an absolute path; [`_materialize`](harness/agents/orchestrator.py:376) resolves and re-checks containment inside the exec dir before writing, regardless of what the model produced.

---

## How the assignment requirements map to the code

| PDF requirement | Where |
|---|---|
| Streaming response agent is the sole interface | [`agents/orchestrator.py`](harness/agents/orchestrator.py) (`say()` streams; intake, questions, approval, and summary all go through it) |
| ≥3 expert agents under the orchestrator | Planner, PRD, Spec, Implementer — [`pipeline.py`](harness/pipeline.py) phases, run via [`agents/orchestrator.py`](harness/agents/orchestrator.py) |
| Planning → PRD → Spec → Implementation flow | the pipeline phases in [`pipeline.py`](harness/pipeline.py) |
| Each expert: log trail + exception handling + traceback | the hook layer wraps every call — [`hooks.py`](harness/hooks.py) (`VerbatimTrailHook`), applied in [`agents/base.py`](harness/agents/base.py) |
| Validation rules + auditor agent that sweeps the steps | [`agents/auditor.py`](harness/agents/auditor.py) (deterministic checks over the typed artifacts in [`models.py`](harness/models.py) + ensemble judge) |
| Prompt-request entry point (terminal) | [`cli.py`](harness/cli.py) — `harness run "<goal>"` / `harness revise "…"` |
| View what was implemented + ask for changes | `harness view` + `harness revise` → `Orchestrator.view()` / `apply_revision()` |
| Subagent delegation, **task tracking**, **auditing**, **re-running** | [`state.py`](harness/state.py) (SQLite state machine) + the auditor + the orchestrator's re-run loop |

### Bonus points (treated as core, all implemented)

| Bonus | Where |
|---|---|
| Auto-memory (filesystem-as-memory + MANIFEST) | [`memory.py`](harness/memory.py) |
| Agent-hooks during execution | [`hooks.py`](harness/hooks.py) — lifecycle registry (`pre_invoke`/`post_invoke`/`on_error`/`post_audit`/`on_tool_call`) |
| Isolated execution / black-boxed environments | [`sandbox/`](harness/sandbox) — per-role profiles + Docker backend (`--network none`, read-only rootfs) with subprocess fallback |
| Gateway control | [`sandbox/proxy.py`](harness/sandbox/proxy.py) — deny-by-default allowlist egress proxy, gated by the `on_tool_call` hook |
| Self-improvement workflow | the audit → re-dispatch-with-reasons → converge loop ([`agents/orchestrator.py`](harness/agents/orchestrator.py)) |
| Human-in-the-loop | clarifying questions at intake + plan approval before building ([`agents/orchestrator.py`](harness/agents/orchestrator.py)) |

---

## The behaviours that matter (each is a one-liner)

```bash
# 1. Free-text run: instruction → plan → approval → build → audited summary.
harness run "Build a rate limiter with a token-bucket algorithm"

# 2. Skip the prompts (auto-approve the plan), e.g. for scripts/CI (continuous integration):
harness run "Build a tiny templating engine" --yes

# 3. Re-run loop: inject a fault; the auditor catches it and re-dispatches
#    the implementer until it converges.
harness run "Build a calculator" --reset --fault missing_tool

# 4. Crash-resume: stop after 3 steps, then resume from the persisted state
#    in a fresh process (the goal is remembered).
harness run "Build a slugify function" --reset --max-steps 3
harness run --resume

# 5. Revision loop: view what was built, then ask for a change — it ripples
#    through coverage → spec → build → audit.
harness view
harness revise "Also support kebab-case output"

# 6. Per-run history: every run is its own dir under workspace/runs/. List them,
#    resume one by id, or wipe the history.
harness runs
harness run --resume run-0002          # or: --resume 2
harness clear
```

Each invocation of `harness run "<goal>"` starts its **own run** under `workspace/runs/run-NNNN-<slug>/` (state, artifacts, trace, audit, build — all isolated and crash-resumable); `--resume [<id>]` continues an existing one instead of starting fresh.

Other commands: `harness status` (live task graph), `harness trace` (where the verbatim input/output trail, audit verdicts, and logs live), `harness runs` (list past runs), `harness clear` (delete all run history, after a confirm).

---

## Swappable models via a gateway (LiteLLM)

The harness keeps the **Anthropic Messages API as its internal contract** (so thinking/effort/structured-outputs stay first-class), and makes models swappable at the *edge* by pointing the SDK at any Anthropic-compatible endpoint:

```bash
pip install 'litellm[proxy]'
litellm --config docs/litellm.config.yaml        # gateway on :4000

ANTHROPIC_BASE_URL=http://localhost:4000 \
HARNESS_LLM_API_KEY=sk-anything \
HARNESS_MODEL=sonnet \
uv run harness run "Build a URL shortener library" --reset
```

Model/provider routing lives in [`docs/litellm.config.yaml`](docs/litellm.config.yaml) (`model_list` maps aliases → providers). Swapping models = change `HARNESS_MODEL` to another alias — **no code change**. Caveat: structured-thinking fidelity is full only on Anthropic targets; for other providers the gateway translates the Messages request and drops params they don't support (`drop_params: true`).

Other knobs (all optional): `HARNESS_MODEL`, `HARNESS_SANDBOX` (`subprocess`|`docker`), `HARNESS_ALLOW_NETWORK` (`0`|`1`) — see `.env.example`.

---

## Benchmarking

A repeatable quality baseline per agent, so any change to the harness or a model swap can be judged "better or worse?" rather than guessed at. This is separate from the auditor: the auditor gates a single build in flight; the benchmark scores the agents themselves against hand-authored cases.

```bash
# Offline (free): exercises the framework; deterministic scores are real,
# the rubric judge is a fixture. Good for CI and iterating on the benchmark.
uv run -m harness bench

# Live: scores against the real models. The agents run on the configured model;
# a cheap ensemble judges each output against the case's rubric.
uv run -m harness bench --live

# After a change, re-run live and read the Δ-vs-baseline column:
uv run -m harness bench --live --agent plan       # one agent
uv run -m harness bench --live --model claude-opus-4-8   # try a different model
uv run -m harness bench --live --update-baseline  # promote this run as the baseline
```

Each agent is scored on hand-authored cases in `benchmarks/datasets/<agent>.jsonl` (a goal, any upstream artifacts, a **rubric**, and an optional gold **reference**). The runner drives each agent through its *real production prompt*, then scores two ways:

| Scoring method | Cost | What it checks |
|---|---|---|
| **Deterministic** | free, zero-variance | the same coverage invariants the auditor gates on: plan steps trace to intent ids, the PRD covers every item, the spec covers every requirement, the build exposes every spec tool |
| **Rubric** | cheap LLM calls, low temperature | an ensemble of judges scoring each rubric criterion 0–1 |

The composite (50/50 by default) and a diff against the committed `benchmarks/results/baseline.json` are written to `benchmarks/results/latest.md`. Adding a case is just a line of JSON; references are optional and can be added incrementally to tighten the regression signal.

---

## Future work

- **Deeper run search.** Today the orchestrator finds a past run by ranking the run registry (each run's goal/summary/tools) — the model live, lexical overlap offline. A fuller version would give the coordinator a real tool-use loop so it can `grep` across past runs' artifacts and traces on demand.
- **Temporal for production durability.** The state machine is intentionally Temporal-shaped (idempotent transitions, retry-policy-as-data, a signal queue), so it maps cleanly onto workflows / activities / signals. In-process for now to keep the streaming demo simple.
- **Per-role model tiering.** v1 runs one model everywhere for simplicity. Because each sub-agent dispatches separately, routing trivial roles to a cheaper model and the implementer to a stronger one later is a config change with no architectural impact.
- **Docker by default.** The Docker sandbox backend is implemented (real `--network none` isolation); it falls back to subprocess when Docker is absent, which is why the demo runs anywhere.
