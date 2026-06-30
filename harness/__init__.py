"""Arkham AI Engineer Challenge — a resilient multi-agent build harness.

The package is organized so the *harness* (delegation, task-tracking, auditing,
re-running, resume) is the deliverable. It takes any free-text request and drives
it through Planning → PRD → Spec → Implementation under an auditor gate; the built
artifact is whatever the request asks for, a swappable target.

Module map:
    config        — runtime settings (models, paths, retry policy, per-role effort)
    models        — typed Pydantic artifacts exchanged between phases (the spec)
    pipeline      — the generic, goal-driven phase pipeline (prompts + offline oracle)
    logging_setup — structured logging + traceback capture
    hooks         — lifecycle hook registry (logging / memory / audit / egress gating)
    memory        — filesystem-as-memory (per-agent workspaces + MANIFEST index)
    state         — SQLite-backed WorkflowEngine (status, attempts, artifacts, resume)
    llm/          — pluggable LLM backend (real Anthropic SDK + deterministic fake)
    sandbox/      — per-role sandbox profiles (subprocess + Docker) + egress proxy
    tools/        — agent-as-tool surface (web_research)
    agents/       — orchestrator + expert agents + auditor
    cli           — Rich streaming CLI entry point
"""

__version__ = "0.1.0"
