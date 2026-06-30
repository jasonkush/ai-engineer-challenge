# Arkham AI Engineer Challenge — a resilient multi-agent build harness

A hand-rolled multi-agent harness that takes **any free-text request** and drives
it through a **Planning → PRD → Spec → Implementation** flow, with a separate
**auditor** that sweeps the steps against validation rules, a **re-run loop**,
**crash-resume**, and a **streaming orchestrator** as the sole user interface.

The user-facing flow:

```
enter an instruction → the orchestrator may ask clarifying questions
   → it summarizes a plan for your approval → it implements
   → it reports the end state with file paths
```

> The challenge grades the *harness* — "subagent delegation, task tracking,
> auditing and re-running logic … will have the most importance" — and explicitly
> *not* model quality or LLM selection. So the orchestration is all our own code;
> the LLM is used only for servicing, and the built artifact is a thin, swappable
> target. The assignment's Obsidian-vault MCP server was just one example request —
> the harness is task-agnostic and builds whatever you type. See [PLAN.md](PLAN.md)
> for the design rationale.

---

## Quickstart

The project is managed with [uv](https://docs.astral.sh/uv/):

```bash
uv sync                     # create the env + install from the lockfile

# Interactive session (Claude-Code-style): prompt → run → answer questions → revise → exit
uv run harness            # or: uv run harness chat

# Or one-shot with a goal (offline, deterministic — no API key, no cost):
uv run harness run "Build a CLI that converts CSV to JSON" --reset
```

The interactive session is the default on a terminal: type what you want built,
the orchestrator plans it, **stops to ask if anything is ambiguous**, gets your
approval, builds, and reports the files — then you can type follow-ups to revise
or `/exit`. Each session starts a **fresh run**; to pick up an earlier one just
say so in plain English ("let's continue the obsidian vault") and the
orchestrator searches your past runs and resumes the best match. Slash commands:
`/runs`, `/resume`, `/view`, `/status`, `/trace`, `/help`, `/exit`. `uv run <cmd>` runs inside the project env, so you can drop the `uv run`
prefix after `source .venv/bin/activate`. (No uv? `pip install -e .` against any
Python ≥3.11 also works — see `requirements.txt`.)

The harness picks its backend automatically:

| | Backend | When |
|---|---|---|
| **Offline** | deterministic "fake" oracle | no `ANTHROPIC_API_KEY` — the default here |
| **Live** | Anthropic SDK (`claude-haiku-4-5`) | `export ANTHROPIC_API_KEY=…` |

Offline, the whole harness (state machine, audit, re-run, resume, hooks, sandbox,
egress gating) runs against a deterministic oracle that synthesizes a small, valid
build for any goal — so every behaviour is verifiable with no key and no spend.
Live, the same flow generates real artifacts from your request. The live path
targets the documented Anthropic SDK surface — streaming, structured outputs via
`messages.stream(..., output_format=…)`, adaptive thinking + effort.

### Configuration & secrets

Settings come from environment variables, optionally via a `.env` file:

```bash
cp .env.example .env          # then put your key in it
# .env: ANTHROPIC_API_KEY=sk-ant-...
uv run harness run "Build a Markdown table formatter"   # now runs LIVE
```

How it's kept safe:

- **`.env` is gitignored** (only the placeholder `.env.example` is committed), so
  the key is never checked in.
- The CLI loads `.env` into the environment at startup; **a real exported
  `ANTHROPIC_API_KEY` always wins** over the file. The library and the test
  suite never auto-load `.env`, so tests stay offline regardless of your local
  file.
- The key is read only by the Anthropic SDK (sent to the API over TLS) and by
  `has_api_key()`. It is **never written to the I/O trail, audit verdicts, or
  logs**, and the execution sandbox runs built code/tests with a **scrubbed
  environment that omits the key**, so generated code can't read it.
- `.env` is still plaintext on disk: fine for local dev (`chmod 600 .env` if you
  like), but for anything shared/production use real environment variables or a
  secret manager rather than a file.

Other knobs (all optional): `HARNESS_MODEL`, `HARNESS_SANDBOX` (`subprocess`|`docker`),
`HARNESS_ALLOW_NETWORK` (`0`|`1`) — see `.env.example`.

### Swappable models via a gateway (LiteLLM)

The harness keeps the **Anthropic Messages API as its internal contract** (so
thinking/effort/structured-outputs stay first-class), and makes models swappable
at the *edge* by pointing the SDK at any Anthropic-compatible endpoint:

```bash
pip install 'litellm[proxy]'
litellm --config docs/litellm.config.yaml        # gateway on :4000

ANTHROPIC_BASE_URL=http://localhost:4000 \
HARNESS_LLM_API_KEY=sk-anything \
HARNESS_MODEL=sonnet \
uv run harness run "Build a URL shortener library" --reset
```

Model/provider routing lives in [`docs/litellm.config.yaml`](docs/litellm.config.yaml)
(`model_list` maps aliases → providers). Swapping models = change `HARNESS_MODEL`
to another alias — **no code change**. Caveat: structured-thinking fidelity is
full only on Anthropic targets; for other providers the gateway translates the
Messages request and drops params they don't support (`drop_params: true`). Keep
a json-schema-capable model as the default alias, since the typed-artifact layer
relies on structured outputs.

---

## The behaviours that matter (each is a one-liner)

```bash
# 1. Free-text run: instruction → plan → approval → build → audited summary.
harness run "Build a rate limiter with a token-bucket algorithm"

# 2. Skip the prompts (auto-approve the plan), e.g. for scripts/CI:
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

Each invocation of `harness run "<goal>"` starts its **own run** under
`workspace/runs/run-NNNN-<slug>/` (state, artifacts, trace, audit, build — all
isolated and crash-resumable); `--resume [<id>]` continues an existing one
instead of starting fresh.

Other commands: `harness status` (live task graph), `harness trace` (where the
verbatim I/O trail, audit verdicts, and logs live), `harness runs` (list past
runs), `harness clear` (delete all run history, after a confirm).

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

## Architecture (one diagram)

```
                         ┌──────────────────────────────────────────────┐
   user ⇄ streaming ⇄    │            ORCHESTRATOR (sole interface)      │
   (instruction,         │  owns: dialogue · intake/clarification ·      │
    questions, approval) │        state machine · delegation · re-run    │
                         └───────┬───────────────────────────────┬───────┘
                                 │ delegates expert work          │ gates
              ┌──────────────────┼───────────────┐               │
              ▼                  ▼               ▼                ▼
          Planner ─▶ Plan    PRD ─▶ PRD     Spec ─▶ Spec     ┌─────────┐
                                          Implementer ─▶     │ AUDITOR │
                                          Implementation ───▶│ det. +  │
              (typed Pydantic artifacts as handoffs)         │ 3×judge │
                                                             └────┬────┘
   web_research(query)  ── shared agent-as-tool, egress proxy     │ decision
       │ (only egress profile, writes notes to memory)            ▼
       ▼                                              proceed │ expert_rerun │
   research/ notes                                            │ workflow_resolve
                                                              ▼
   ┌─────────────────────── SQLite state machine (the spine) ──────────────────┐
   │  every step: status · attempts · artifact · audit pointer · signal queue  │
   │  ⇒ task tracking · crash-resume · re-runs   (deliberately Temporal-shaped) │
   └────────────────────────────────────────────────────────────────────────────┘
```

- **Typed artifacts are the validation layer.** Each phase hands the next a
  Pydantic artifact ([`models.py`](harness/models.py)); the auditor's
  deterministic checks are set-containment over ids: *PRD covers intent → Spec
  covers PRD → Implementation exposes Spec capabilities → it boots → tests pass*.
- **The auditor is two layers, cheap gate first.** Deterministic checks run first;
  only if they pass do the **3 identical-prompt judges at high temperature** run
  (self-consistency). Agreement is measured per facet, then rolled up
  (`≥2 fail → confident_fail`, `==1 fail → split`, else `confident_pass`). All
  verdicts are written verbatim to `workspace/audit/`.
- **Failures and ambiguities route to different levels.** A `confident_fail`
  re-dispatches the responsible **expert** with the audit reasons; a `split`
  hands to the **orchestrator**, which pins an explicit assumption onto the
  intent and re-dispatches (no tiebreak judge). Both re-enter the bounded re-run
  loop; non-convergence surfaces to the user via the revision loop.
- **Humans steer at two points.** The orchestrator surfaces clarifying questions
  at intake and asks for plan approval before building; declining folds your
  feedback back into the intent and re-plans.
- **Everything is on disk.** Artifacts, the MANIFEST map, verbatim per-call I/O,
  and audit verdicts — small agent context windows, shared memory, and the
  substrate that makes crash-resume work.

### Where things live

```
harness/
  config.py         settings (model, paths, retry-policy-as-data, per-role effort)
  models.py         typed Pydantic artifacts == the validation-rules layer
  pipeline.py       the generic goal-driven phases (live prompts + offline oracle)
  logging_setup.py  stdlib logging + traceback
  hooks.py          lifecycle hook registry (logging / metrics / audit / egress)
  memory.py         filesystem-as-memory + MANIFEST
  state.py          SQLite WorkflowEngine (status/attempts/artifacts/resume/signals)
  runs.py           per-run filesystem framework + registry (allocate/list/clear/migrate)
  retrieval.py      search past runs from free text (model live, lexical offline)
  llm/              pluggable backend: base · anthropic_backend · fake_backend
  sandbox/          per-role profiles · subprocess · docker · allowlist proxy
  tools/            web_research agent-as-tool
  agents/           context · base · phase · orchestrator · auditor
  cli.py            Rich streaming CLI entry point
tests/              offline tests covering all of the above
```

---

## Test

```bash
uv run pytest
```

The suite (offline, ~9s) covers the full pipeline for a free-text goal, the
re-run loop, crash-resume, the revision loop, plan-approval decline/revise,
clarifying-question handling, non-convergence/blocking, the judge aggregation
states (pass/split/fail), deterministic coverage checks, the sandbox exec guard,
the egress allowlist, web-research, the state machine, and the benchmark.

---

## Benchmarking

A repeatable quality baseline per agent, so any change to the harness or a model
swap can be judged "better or worse?" rather than guessed at.

```bash
# Offline (free): exercises the framework; deterministic scores are real,
# the rubric judge is a fixture. Good for CI and iterating on the benchmark.
uv run -m harness bench

# Live: scores against the real models. The agents run on the configured model;
# a cheap Haiku ensemble judges each output against the case's rubric.
uv run -m harness bench --live

# After a change, re-run live and read the Δ-vs-baseline column:
uv run -m harness bench --live --agent plan       # one agent
uv run -m harness bench --live --model claude-opus-4-8   # try a different model
uv run -m harness bench --live --update-baseline  # promote this run as the baseline
```

Each agent is scored on hand-authored cases in `benchmarks/datasets/<agent>.jsonl`
(a goal, any upstream artifacts, a **rubric**, and an optional gold **reference**).
The runner drives each agent through its *real production prompt* (it reuses the
pipeline's phase `build` closures), then scores two ways:

- **deterministic** — free, zero-variance structural checks over the typed
  artifacts (the same coverage invariants the auditor gates on: plan steps trace
  to intent ids, the PRD covers every item, the spec covers every requirement,
  the build exposes every spec tool);
- **rubric** — an ensemble of cheap LLM judges (Haiku, low temperature) scoring
  each rubric criterion 0–1.

The composite (50/50 by default) and a diff against the committed
`benchmarks/results/baseline.json` are written to `benchmarks/results/latest.md`.
Adding a case is just a line of JSON; references are optional and can be added
incrementally to tighten the regression signal.

---

## Future work (deliberate, low-risk)

- **Deeper run search.** Today the orchestrator finds a past run by ranking the
  run registry (each run's goal/summary/tools) — the model live, lexical overlap
  offline. A fuller version would give the coordinator a real tool-use loop so it
  can `grep` across past runs' artifacts and traces on demand; the registry-rank
  retriever covers "let's pick up on the obsidian vault" without that machinery.
- **Temporal for production durability.** The state machine is intentionally
  Temporal-shaped (idempotent transitions, retry-policy-as-data, a signal queue),
  so it maps cleanly onto workflows / activities / signals. In-process for now to
  keep the streaming demo simple; the mapping is the onsite talking point.
- **Per-role model tiering.** v1 runs one model everywhere for simplicity. Because
  each sub-agent dispatches separately, routing trivial roles to Haiku and the
  implementer to Opus later is a config change with no architectural impact.
- **Docker by default.** The Docker sandbox backend is implemented (real
  `--network none` isolation); it falls back to subprocess when Docker is absent,
  which is why the demo runs anywhere.
