# Arkham AI Engineer Challenge — Implementation Plan

## 0. The framing that drives everything

This take-home is graded as an **orchestration / resilience** exercise, not a model-quality one. The rubric is explicit:

> "subagent delegation, task tracking, auditing and re-running logic needs to be implemented and will have the most importance."
> "We won't evaluate the quality of the model responses nor the LLM selection... we will evaluate how the harness system delegates, communicates and evaluates."
> "Focus on building a resilient workflow rather than tuning model prompts."

**Implication:** build the harness ourselves; let tools handle only LLM servicing + plumbing. The actual implemented artifact (the MCP server) is almost a throwaway — the *harness* is the deliverable.

Required flow: **Planning → PRD → Spec → Implementation**, plus an **auditor** that sweeps steps against validation rules, plus a streaming orchestrator as the sole interface, plus a revision loop (view what was built + ask for changes).

---

## 1. Architecture

### Streaming orchestrator (sole user interface)
- The **top-level agent**: the only thing the user interacts with. Streaming CLI (`client.messages.stream()`, required by the PDF).
- Owns the user dialogue, the workflow state machine, the delegation decisions, and the re-run loop.
- **Owns intake/clarification directly** (no separate Clarifier agent): clarification is *interface work* — gathering intent from the user — which the sole-interface orchestrator is the natural place for. It still emits a structured, persisted **`ClarifiedIntent`** artifact into the pipeline so the auditor can check downstream phases against it. Same surface also serves the "ask for changes" revision loop.
- **Delegates** all *expert/domain* reasoning to experts — it's a coordinator, not a doer. The one direct task it does is intake; name that boundary explicitly (interface work it owns vs. expert work it delegates).

### State machine over SQLite (the spine)
- Every step persisted: `status` (`pending | running | passed | failed | needs-revision`), `attempts`, `artifacts`, `audit_results`.
- Enables the three highest-scoring requirements: **task tracking**, **resume**, and **re-runs**.
- Designed with a clean interface — idempotent steps, retry-policy-as-data, a signal queue — so it is deliberately *Temporal-shaped*. In-process for now; Temporal documented as future work (see §6).

### Pipeline = phases as expert agents (typed Pydantic artifacts as handoffs)
| Phase / role | Output artifact | Notes |
|---|---|---|
| *Intake/clarification* | `ClarifiedIntent` | **Handled by the orchestrator, not a separate agent** — interactive output-spec dialogue (where the MCP server goes, DB interactions, etc.); still emits the typed artifact |
| **Planner** | `Plan` | |
| **PRD agent** | `PRD` | |
| **Spec agent** | `Spec` | |
| **Implementer** | `Implementation` | Runs code, boots the artifact, runs tests |
| **Web-research agent** | research notes (on disk) | Callable as a **tool from any agent** (see below); only agent with network egress |
| **Auditor** | `AuditResult` | Separate gate — required, heavily weighted |

That is ≥3 experts + auditor + orchestrator, mapped cleanly onto Planning → PRD → Spec → Implementation.

### Web-research as a shared tool (agent-as-tool)
Not a pipeline peer — exposed as a `web_research(query, purpose)` tool in **every** expert's tool surface. When any agent calls it:
- The harness dispatches to the **single web-research agent** (the only egress sandbox profile).
- It **writes distilled notes to the shared filesystem** and returns a *path + short summary*, not raw page dumps → keeps caller context small and makes research shared memory any later agent can read.
- **Fetching:** default to Anthropic's **server-side `web_search` / `web_fetch` tools** (search/fetch runs on Anthropic infra, returns cited + dynamically-filtered results — no raw Docker egress needed), wrapped by the harness so calls still flow through the hooks (log trail + audit). Add a self-hosted **allowlist-proxy** fetch path only as the *gateway-control* bonus stretch.
- **Dispatch:** ephemeral web-research sandbox per call (or small pool); results to disk so concurrent callers don't collide.

---

## 2. Auditor (the centerpiece)

Two-layer validation, cheap gate first:

1. **Deterministic checks (run first):**
   - PRD covers every item in clarified intent
   - Spec covers every PRD item
   - Implementation exposes the tools the Spec declared
   - Built artifact boots (e.g. MCP server starts)
   - Tests pass
2. **Ensemble LLM-judge (only if deterministic passes):**
   - **3 judge calls total**, *identical prompt*, **high temperature** (`temperature≈0.8`, supported on Sonnet 4.6) — repetition is the uncertainty mechanism (self-consistency).
   - Each call returns a **structured `JudgeVerdict`** (`messages.parse()` + Pydantic) covering **all facets** — *not* one facet per judge:
     ```python
     class FacetVerdict(BaseModel):
         facet: Literal["correctness", "completeness", "spec_adherence"]
         verdict: Literal["pass", "fail"]; score: float; reasons: list[str]
     class JudgeVerdict(BaseModel):
         facets: list[FacetVerdict]; overall: Literal["pass", "fail"]; notes: str
     ```
   - **Agreement is measured per facet**, then rolled up: `>=2 fail → confident_fail`, `==1 fail → split`, else `confident_pass`. (Facets localize *what* is wrong / *what* is ambiguous; optional facet weights make "weighted" literal.)
   - **All 3 verdicts written verbatim to disk** — the re-dispatched expert reads the full logs on demand (meta-harness pattern), it is never handed an inlined summary:
     ```
     workspace/audit/<step_id>/<attempt_n>/
       judge_1.json  judge_2.json  judge_3.json
       aggregate.json   # per-facet states + decision + rolled-up reasons
       verdict.md       # human-readable digest the expert reads
     ```

### Decision policy (precedence matters)
Failures and ambiguities route to **different levels** of the system:
- **Any facet `confident_fail`** → "the work is *wrong*" → **expert-level** → re-dispatch the expert with that facet's aggregated reasons (path to `verdict.md`).
- **Else any facet `split`** → "we can't *tell* if it's right" → **workflow-level** → hand to the **orchestrator** (it owns `ClarifiedIntent` + the plan). This adds **one** orchestrator reasoning call — no extra judge calls:
  1. **Resolve from context** — read the conflicting verdicts + `ClarifiedIntent` + upstream artifacts (most splits are underspecified intent).
  2. **Pin an explicit assumption + re-dispatch** — append a decision to `ClarifiedIntent` / `decisions.md` (e.g. *"DB conflict → upsert; rationale …"*) and re-dispatch the step against the now-disambiguated intent. Keeps the deterministic "PRD covers intent" check consistent. The re-dispatch **re-enters the normal bounded re-run loop** below — which already provides the terminus (on non-convergence it surfaces to the user via the async "ask for changes" loop). No tiebreak judge, no separate defer step.
- **Else** → proceed.

### Re-run loop
- Auditor `confident_fail` → mark step `needs-revision` → re-dispatch the failing expert with the audit reasons (path) → **bounded retries** → on non-convergence, surface to the user via the async revision loop.
- **Gate the 3 judge calls behind the deterministic checks** — only spend tokens once the artifact clears the hard gates.
- Resumable: because state is persisted, the process can be killed and restarted from the exact step.

---

## 3. Cross-cutting design (from the meta-harness paper)

- **Filesystem-as-memory:** each agent gets a workspace dir + a `MANIFEST`/index "map" file summarizing layout. Agents read on demand → small context windows. *(→ satisfies the auto-memory bonus.)*
- **Full, unsummarized I/O logs to disk:** one logging wrapper around every agent call writes verbatim inputs/outputs + captures exceptions with traceback. *(→ satisfies the required log trail + the paper's better-results finding. One mechanism, two requirements.)*
- **Agent-hooks (the logging wrapper, formalized):** instead of hardcoding the required log/exception wrapper around every agent call, expose it as a **hook registry** — callbacks subscribed to lifecycle events. Same code you must write anyway, reframed → claims the *agent-hooks* bonus for ~zero extra work. It's also the cleanest place to wire memory-writes, metrics, the audit sweep, and tool-call gating.
  ```
  pre_invoke   → log inputs, snapshot state, start trace span
  post_invoke  → log outputs, write artifact to filesystem (memory)
  on_error     → capture traceback, mark step failed
  post_audit   → record audit result, trigger re-run decision
  on_tool_call → log / gate tool use (e.g. web-research egress)
  ```

---

## 4. Sandboxing — uniform interface, per-role profiles

Every agent acts through the **same filesystem interface**; a per-role **sandbox profile** declares:
- **`mounts`** — read-only for shared/prior artifacts, read-write for the agent's own scratch/output dir
- **`network`** — `none` by default; web-research gets egress via an **allowlist proxy** *(→ gateway-control bonus)*; auditor is hermetic/no-network
- **`allowed tools`** — reasoning agents: filesystem read, no bash; implementer: code-exec

Other rules:
- Ephemeral containers off a prebuilt image (clean + reproducible).
- Separate **agent sandbox** (where an agent thinks/acts) from **execution sandbox** (where built code runs/tests).
- For the offline oracle, synthesize a deterministic build for any goal so audit checks are reproducible.

*(→ isolated execution / blackboxed environments bonus.)*

---

## 5. Scope, deployment, tools

### Scope
- **Task-agnostic harness, demo ONE task end-to-end** → the **MCP server** example (impressive live demo + great deterministic checks).
- Polish one path; keep the harness generic enough to *claim* "any medium task."

### Deployment
- Streaming CLI entry point.
- Revision loop: user views what was implemented and asks for changes.

### Models (LLM selection is explicitly NOT graded)
The PDF says it won't evaluate LLM selection, so model choice is free. **Use `claude-sonnet-4-6` for every agent** — one model, simplest to build and reason about; fast, cheap ($3/$15), 1M context, and supports everything we need (streaming, adaptive thinking, tool use, structured outputs). Per-role model tiering (Haiku for trivial agents, Opus as an implementer escape hatch) is a real lever but **deferred — see Future work (§6)**. The architecture already supports it for free: each sub-agent dispatches separately, so swapping a role's model later doesn't hurt the orchestrator's prompt cache.

Build notes (these bite on the 4.x family):
- Thinking is `thinking={"type":"adaptive"}` — **never** `budget_tokens` (400s on 4.x). Tune depth with `output_config={"effort": "low|medium|high|max"}` per call (e.g. `high` for auditor/planner, `low` for simple steps) — independent of model choice.
- Orchestrator must **stream** (`client.messages.stream()`).
- Use `client.messages.parse()` + **Pydantic** for the artifacts — that *is* the validation-rules layer.
- **Prompt-cache** each agent's stable system prompt to cut cost across many calls.

### Tools
- **Use:**
  - Anthropic SDK — LLM servicing + native streaming + tool use (the sanctioned "connection")
  - Pydantic — typed artifacts = the validation-rules layer for nearly free
  - SQLite (stdlib) — state store enabling tracking + resume + re-run
  - stdlib `logging` + `traceback` (or structlog) — log trail / traceback
  - Rich — streaming CLI; render the live task graph + audit results
  - Docker SDK / subprocess — sandboxed execution (pluggable; subprocess fallback so a missing Docker never breaks the demo)
  - FastMCP / `mcp` SDK — **demo task only**, not the harness
- **Avoid:** CrewAI, AutoGen, LangGraph-as-magic — they implement the *graded* delegation/tracking/agent-loop for you. Hand-roll a small graph (~100 lines) so the delegation logic is visibly ours.

---

## 6. Onsite presentation hooks

- **Crash-resume demo:** kill mid-run, restart, continue from the exact step (resilient workflow made visceral).
- **Temporal as future work:** the state machine is deliberately Temporal-shaped — explain the exact mapping (workflows / activities / signals) and why we'd adopt it for production durability. Full credit for understanding it, zero demo risk. (Streaming requirement conflicts with Temporal's deterministic workflow model, which is why it's not the spine.)
- **Cost-awareness:** deterministic checks gate the 3× LLM-judge so we only spend tokens when an artifact already passes hard gates.
- **Per-role model tiering as future work:** v1 runs Sonnet 4.6 everywhere for simplicity. Because agents dispatch independently, we can later route trivial agents to Haiku and the implementer to Opus with no architectural change — call this out as a deliberate, low-risk optimization step.

## 7. Bonus points captured nearly for free
- Auto-memory (filesystem-as-memory)
- Isolated execution (sandbox profiles)
- Gateway control (web-research egress proxy)
- Agent-hooks (logging/audit wrapper)
- Temporal as a documented future-work story

---

## 8. Open / next steps
- [ ] Repo skeleton: module layout
- [ ] Core Pydantic models: `ClarifiedIntent`, `Plan`, `PRD`, `Spec`, `Implementation`, `AuditResult`
- [ ] `WorkflowEngine` interface + SQLite implementation (state machine + re-run loop)
- [ ] Orchestrator streaming loop + CLI (Rich)
- [ ] Sandbox profile abstraction + Docker/subprocess backends
- [ ] Auditor: deterministic checks + 3× ensemble judge w/ agreement metric
- [ ] Generic goal-driven pipeline: any free-text request → build + audit
