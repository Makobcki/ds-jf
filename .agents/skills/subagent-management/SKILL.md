---
name: subagent-management
description: How to delegate coding work to subagents and manage their full lifecycle — dispatching a scoped task, tracking progress, listing what's in flight, retrieving a completed report, retrying a failed run, and cancelling one that's no longer needed. Consult this before calling dispatch_subagent, list_subagents, get_subagent_status, get_subagent_result, retry_subagent, or cancel_subagent. Use it any time a task is large enough to risk consuming your own context window, involves multiple independent pieces of work, or benefits from an isolated, focused attempt — not just for explicit "spin up a subagent" requests.
---

# Subagent Management

This skill covers how the orchestrator agent should use its subagent tools:
`dispatch_subagent`, `list_subagents`, `get_subagent_status`,
`get_subagent_result`, `retry_subagent`, `cancel_subagent`.

Subagents run **asynchronously**. `dispatch_subagent` returns a `subagent_id`
immediately — it does not block until the work is done. You are responsible
for checking status and pulling the result yourself.

For the exact input schema of each tool, see `references/tool-schemas.md`.
This file covers _how and when_ to use them, not the raw parameters.

## When to delegate to a subagent

Good fit:

- The task is self-contained and can be fully described without your entire
  conversation history (e.g. "fix the null-pointer bug in `auth/session.py`").
- The work would burn a lot of your own context if done inline — reading many
  files, broad codebase search, a long investigation.
- The task is independent of your other in-flight work, so it can run while
  you do something else.
- You want isolation for a speculative attempt you might discard or retry.

Poor fit — just do it yourself:

- Trivial, one- or two-tool-call changes.
- Anything that needs live back-and-forth with the user mid-task (subagents
  can't ask questions).
- Work tightly sequenced with your very next step, where the dispatch/track
  round-trip costs more than it saves.

## The lifecycle

```
dispatch_subagent  →  queued/running  →  completed | failed | cancelled
                          │                    │
                   get_subagent_status   get_subagent_result
                   list_subagents               │
                          │              ┌───────┴───────┐
                     cancel_subagent   retry_subagent   done
```

### 1. Scope the task before dispatching

Write `objective`, `context`, `file_scope`, and `success_criteria` as if
briefing someone with zero access to this conversation, because that's
exactly what a subagent is:

- **objective** — one task, stated concretely. If you're using "and" to
  describe unrelated things, split it into separate subagents instead.
- **context** — only what's actually needed (relevant prior findings,
  constraints, why this matters). Don't dump the whole conversation.
- **file_scope** — as narrow as you can make it. Never let two subagents you
  run concurrently have overlapping `file_scope` — that's a race condition
  waiting to happen.
- **success_criteria** — concrete and checkable, not "make it better."
- **verification_command** — include one whenever a build/lint/test command
  exists. A report with no verification is weaker evidence than one with a
  passing check attached.

### 2. Track progress

- Tracking **one** subagent → `get_subagent_status`.
- Tracking **several** at once → `list_subagents` with a `status_filter`
  instead of polling each one individually. Don't busy-loop either tool;
  check in only when you actually need to make a decision.

### 3. Retrieve and read the report

Once status is `completed` or `failed`, call `get_subagent_result`. Then:

- Don't treat `status: success` as final proof — check the `verification`
  field. No verification command means the claim is unverified, treat it
  with a bit more caution.
- Surface `issues`, `not_done`, and `recommendations` — these are signal, not
  boilerplate. Fold them into your own next steps or pass them on to the
  user; don't silently discard them because the top-level status looked fine.
- `assumptions` tells you where the subagent guessed instead of asking. Sanity
  check anything load-bearing.

### 4. Retry or escalate a failure

Use `retry_subagent` when the failure is something a better-scoped or
better-informed attempt could fix. Always pass the previous `issues` in as
`additional_context` so the retry doesn't repeat the same mistake blind.

Don't retry — escalate to the user instead — when the failure reason is
outside what a subagent can fix on its own (missing permissions, a genuinely
contradictory objective, a decision only the user can make).

### 5. Cancel when work is no longer needed

Call `cancel_subagent` as soon as you know a running task is obsolete
(superseded by new information, user changed direction, or it's clearly
stuck) rather than letting it finish and discarding the result — that just
wastes the run.

## Pitfalls to avoid

- **Overlapping file scopes.** Two concurrent subagents editing the same file
  is the single most common way this goes wrong. Check for overlap before
  dispatching in parallel.
- **False sequencing as parallelism.** If task B needs task A's output, don't
  dispatch both at once — dispatch A, wait for its result, then dispatch B
  with that result folded into its `context`.
- **Vague objectives.** "Improve error handling" invites scope creep and an
  unreviewable diff. "Add a try/except around the DB call in
  `orders/repository.py:save()` that logs and re-raises as `OrderSaveError`"
  gives you something you can actually verify.
- **Trusting an unverified success.** Always check whether `verification` was
  actually run before you rely on a `success` status for anything that
  matters.
- **Retrying blindly.** A retry with the exact same objective and context
  usually reproduces the exact same failure. Change something first.

## Example flow

```
dispatch_subagent(
  role: "implementer",
  objective: "Add input validation to the POST /users endpoint: reject
              missing email or password with a 400 and a JSON error body.",
  context: "Endpoint is in api/routes/users.py. Other routes in this file
            use the `validate_request` decorator pattern — follow it.",
  file_scope: ["api/routes/users.py", "api/tests/test_users.py"],
  success_criteria: "Missing email or password returns 400 with
                      {'error': '<field> is required'}; existing tests
                      still pass; a new test covers both missing fields.",
  verification_command: "pytest api/tests/test_users.py"
) → { subagent_id: "sub_1", status: "queued" }

get_subagent_status("sub_1") → { status: "running" }
...
get_subagent_status("sub_1") → { status: "completed" }

get_subagent_result("sub_1") →
  status: success
  verification: "pytest api/tests/test_users.py — 6 passed"
  files_changed: [api/routes/users.py, api/tests/test_users.py]
  issues: none
```

If instead `status` had come back `failed` with `issues: "validate_request
decorator doesn't support custom messages, had to bypass it"`, the right move
is `retry_subagent` with that issue passed in as `additional_context`, not a
blind retry.
