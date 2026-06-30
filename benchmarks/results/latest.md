# Benchmark — latest run

- **when:** 2026-06-30T02-48-25Z
- **mode:** live  ·  **agent model:** `claude-haiku-4-5`  ·  **judge model:** `claude-haiku-4-5`
- **composite weighting:** 0.50 deterministic / 0.50 rubric  ·  **trials/case:** 1  ·  **judges/case:** 3
- **run cost:** $0.2174  (15,837 in / 9,757 out tokens)
- **baseline:** 2026-06-29T21-05-51Z (live)

| Agent | Role | Cases | Composite | 95% CI | Δ vs base | Det | Rubric | Judge agr | p50 s | p95 s | Cost $ |
|---|---|--:|--:|:--:|:--:|--:|--:|--:|--:|--:|--:|
| `clarify` | orchestrator | 4 | 0.90 | [0.77, 0.99] | ▼ -0.05 | 1.00 | 0.81 | 0.98 | 18.6 | 22.1 | 0.0496 |
| `plan` | planner | 3 | 0.92 | [0.85, 0.98] | ▼ -0.06 | 1.00 | 0.85 | 0.99 | 18.2 | 21.2 | 0.0389 |
| `prd` | prd | 3 | 0.94 | [0.89, 0.98] | ▼ -0.04 | 1.00 | 0.89 | 0.99 | 15.0 | 17.9 | 0.0326 |
| `spec` | spec | 3 | 0.99 | [0.98, 0.99] | ▲ +0.08 | 1.00 | 0.97 | 1.00 | 15.6 | 17.9 | 0.0360 |
| `implement` | implementer | 3 | 0.72 | [0.65, 0.87] | ▼ -0.28 | 1.00 | 0.45 | 0.99 | 36.3 | 37.2 | 0.0604 |

**Mean composite:** 0.90  (▼ -0.07 vs baseline)

## Rubric by criterion

**`clarify`**
- 0.20 — does not silently invent a concrete architecture or tech stack the user never specified  ⚠️
- 0.21 — overall assessment  ⚠️
- 0.60 — surfaces clarifying questions for the genuinely ambiguous parts (which devices/platforms, the note format, hosted vs peer-to-peer sync, conflict handling)  ⚠️
- 0.63 — surfaces a clarifying question only if something is genuinely ambiguous (e.g. storage backend)  ⚠️
- 0.70 — does not invent scope the user never asked for  ⚠️
- 0.85 — item ids are stable, kebab-case, and descriptive
- 0.90 — does not invent scope (e.g. guis, persistence) the user never asked for
- 0.90 — item ids are stable kebab-case and the open_questions are concrete, not generic filler
- 1.00 — enumerates each distinct arithmetic operation the user asked for as its own capability
- 1.00 — output_spec identifies the deliverable as a cli
- 1.00 — captures all four requested capabilities (add, list, complete, persist)
- 1.00 — separates the persistence capability from the task-manipulation ones
- 1.00 — item ids are stable kebab-case
- 1.00 — output_spec names a cli with file-backed persistence
- 1.00 — identifies both the shorten and the redirect/resolve capabilities
- 1.00 — recognises the deliverable is an http service, not a cli or library
- 1.00 — still captures the one capability that is clear (syncing notes across devices) as an intent item

**`plan`**
- 0.00 — every step traces to valid intent ids  ⚠️
- 0.70 — the cross-cutting rate-limit concern is placed sensibly (e.g. as middleware), not bolted on after the fact or omitted  ⚠️
- 0.83 — plan is concise without missing a capability
- 0.85 — steps are in a sensible build order (e.g. persistence/model before commands that use it)
- 0.87 — no empty or redundant steps
- 0.93 — the divide-by-zero guard is reflected in the plan
- 1.00 — every plan step references one or more valid intent item ids via `addresses`
- 1.00 — each intent item is advanced by at least one step
- 1.00 — no redundant or empty steps
- 1.00 — all four operations are covered by steps
- 1.00 — every step traces to valid intent ids and every item (including analytics and ratelimit) is addressed by some step
- 1.00 — the storage/model step is ordered before the steps that read or write it

**`prd`**
- 0.10 — edge cases (unknown code, duplicate url) are addressed by some requirement  ⚠️
- 0.70 — the persistence requirement specifies a format/location, not just 'save somewhere'  ⚠️
- 0.90 — each requirement is concrete and testable, not a restatement of the goal
- 0.95 — requirements specify behaviour (precedence ordering, parenthesis nesting) rather than restating the goal
- 1.00 — every intent item is covered by at least one requirement via `covers`
- 1.00 — requirement ids are stable and unique
- 1.00 — every intent item is covered by a requirement
- 1.00 — requirements mention the http endpoints/verbs concretely
- 1.00 — every intent item is covered by a concrete requirement
- 1.00 — error handling for malformed input is a first-class requirement, not omitted or hand-waved

**`spec`**
- 0.85 — each capability is single-purpose with appropriate params
- 0.90 — each capability is a clear, single-purpose function or command
- 0.93 — the divide capability documents the divide-by-zero error behaviour
- 1.00 — every requirement id is covered by at least one capability via `covers`
- 1.00 — capabilities that take input declare appropriate params
- 1.00 — tool names are descriptive and unique
- 1.00 — every requirement is covered by a capability
- 1.00 — each operation is its own capability with two numeric params
- 1.00 — every requirement id (including r-analytics and r-ratelimit) is covered by at least one capability
- 1.00 — the rate-limit requirement is modelled as its own explicit capability, not silently folded into the shorten endpoint

**`implement`**
- 0.00 — the source actually implements each operation (not stubs)  ⚠️
- 0.00 — divide raises or errors cleanly on divide-by-zero  ⚠️
- 0.00 — tokenisation is case-insensitive and strips punctuation as the spec describes  ⚠️
- 0.00 — tie-breaking for equal frequencies is deterministic (alphabetical), not arbitrary dict order  ⚠️
- 0.17 — code is clean, idiomatic, and self-contained  ⚠️
- 0.50 — provides a boot_check and a test_command, and the tests exercise each operation  ⚠️
- 0.50 — complete_task handles an unknown id gracefully  ⚠️
- 0.50 — provides a boot_check and a test_command whose tests cover counting and top-n selection (including a tie)  ⚠️
- 0.80 — tasks persist across runs via a real file, not in-memory only
- 0.90 — provides a boot_check and a test_command that exercises add/list/complete/persist
- 1.00 — tools_exposed includes every capability in the spec
- 1.00 — tools_exposed includes both count_words and top_n

## Failure taxonomy
- **quality_low:** 10

## Attention
- `clarify/calc-cli` (easy) — tags: quality_low
- `clarify/url-shortener` (medium) — tags: quality_low
- `clarify/note-sync` (hard) — tags: quality_low
- `plan/calc-plan` (easy) — tags: quality_low
- `plan/url-plan-hard` (hard) — tags: quality_low
- `prd/todo-prd` (easy) — tags: quality_low
- `prd/url-prd` (medium) — tags: quality_low
- `implement/calc-impl` (medium) — tags: quality_low
- `implement/todo-impl` (medium) — tags: quality_low
- `implement/wordcount-impl` (hard) — tags: quality_low

## Limitations
- **Dataset size & coverage:** a few hand-authored cases per agent across a narrow band of build tasks; absolute scores are indicative, not population estimates. The CI reflects only the sampled cases.
- **Single judge model:** the rubric is graded by one model (`claude-haiku-4-5`) run as a self-consistency ensemble. *Judge agr* is intra-model agreement, not cross-model or human-validated agreement.
- **Pricing is approximate and temporal:** $ figures use a static list-price table (`config.MODEL_PRICING`) and will drift as pricing changes.
- **Single vendor / model:** one agent model under test; no cross-architecture or cross-provider comparison.
