# Subagent Management — Tool Schemas

Exact input schemas for the six subagent-management tools. `dispatch_subagent`
is non-blocking: it returns a `subagent_id` immediately, and the remaining
tools are used to track, retrieve, retry, or cancel that run.

## dispatch_subagent

```json
{
  "name": "dispatch_subagent",
  "description": "Delegate a single, self-contained coding task to an isolated subagent with its own context window. Use this to offload investigation, implementation, debugging, or verification work — especially work that would consume a lot of the orchestrator's context. The subagent only has access to the file scope granted here and cannot see the rest of this conversation. Returns immediately with a subagent_id; use get_subagent_status or list_subagents to track progress, and get_subagent_result once it has finished.",
  "input_schema": {
    "type": "object",
    "properties": {
      "role": {
        "type": "string",
        "description": "The specialization of the subagent for this task, e.g. 'investigator', 'implementer', 'test-writer', 'reviewer', 'debugger', 'refactorer'."
      },
      "objective": {
        "type": "string",
        "description": "A clear, self-contained description of exactly what the subagent must accomplish. Must be understandable without any other context."
      },
      "context": {
        "type": "string",
        "description": "Relevant background the subagent needs: prior findings, constraints, why this task exists. The subagent has no access to the orchestrator's conversation beyond what is passed here."
      },
      "file_scope": {
        "type": "array",
        "items": { "type": "string" },
        "description": "File and/or directory paths the subagent is allowed to read and modify. The subagent must not touch anything outside this list."
      },
      "success_criteria": {
        "type": "string",
        "description": "Concrete, checkable definition of what 'done' means for this task."
      },
      "verification_command": {
        "type": "string",
        "description": "Optional build/lint/test command the subagent should run before reporting success."
      }
    },
    "required": ["role", "objective", "file_scope", "success_criteria"]
  }
}
```

Returns: `{ "subagent_id": "<id>", "status": "queued" }`

## list_subagents

```json
{
  "name": "list_subagents",
  "description": "List subagents launched in this session, optionally filtered by status. Use this to get an overview of everything in flight in one call instead of polling get_subagent_status individually for each one.",
  "input_schema": {
    "type": "object",
    "properties": {
      "status_filter": {
        "type": "string",
        "enum": [
          "all",
          "queued",
          "running",
          "completed",
          "failed",
          "cancelled"
        ],
        "description": "Restrict the list to subagents in this status. Defaults to 'all' if omitted."
      }
    },
    "required": []
  }
}
```

Returns: array of `{ subagent_id, role, objective, status, started_at, finished_at }`

## get_subagent_status

```json
{
  "name": "get_subagent_status",
  "description": "Check the current status of a single subagent by id. Use this to poll one specific in-flight task before attempting to retrieve its result.",
  "input_schema": {
    "type": "object",
    "properties": {
      "subagent_id": {
        "type": "string",
        "description": "The id returned by dispatch_subagent (or retry_subagent)."
      }
    },
    "required": ["subagent_id"]
  }
}
```

Returns: `{ subagent_id, status, progress_note }`

## get_subagent_result

```json
{
  "name": "get_subagent_result",
  "description": "Retrieve the full structured report for a subagent whose status is 'completed' or 'failed'. Calling this while the subagent is still 'queued' or 'running' returns an error — check get_subagent_status or list_subagents first.",
  "input_schema": {
    "type": "object",
    "properties": {
      "subagent_id": {
        "type": "string",
        "description": "The id returned by dispatch_subagent (or retry_subagent)."
      }
    },
    "required": ["subagent_id"]
  }
}
```

Returns: `{ status, summary, files_changed, diff_summary, verification, assumptions, issues, not_done, recommendations }`

## retry_subagent

```json
{
  "name": "retry_subagent",
  "description": "Re-dispatch a failed or cancelled subagent as a new run, optionally with an updated objective or extra context — typically explaining what went wrong last time so the same mistake isn't repeated. The original run's report remains separately retrievable. Do not retry a task that failed for reasons outside the subagent's control (e.g. missing permissions, a genuinely invalid objective) without first changing what's being asked.",
  "input_schema": {
    "type": "object",
    "properties": {
      "subagent_id": {
        "type": "string",
        "description": "The id of the failed or cancelled subagent to retry."
      },
      "updated_objective": {
        "type": "string",
        "description": "Optional replacement objective. If omitted, the original objective is reused as-is."
      },
      "additional_context": {
        "type": "string",
        "description": "Extra context to append — typically the reason the previous attempt failed, so the new run can avoid it."
      }
    },
    "required": ["subagent_id"]
  }
}
```

Returns: `{ "subagent_id": "<new-id>", "status": "queued" }`

## cancel_subagent

```json
{
  "name": "cancel_subagent",
  "description": "Stop a subagent that is currently queued or running. Use this when a task has been superseded, is no longer needed, or appears stuck. Has no effect on a subagent that has already completed or failed.",
  "input_schema": {
    "type": "object",
    "properties": {
      "subagent_id": {
        "type": "string",
        "description": "The id of the subagent to cancel."
      },
      "reason": {
        "type": "string",
        "description": "Why this subagent is being cancelled, for logging and for any report the subagent had already partially produced."
      }
    },
    "required": ["subagent_id"]
  }
}
```

Returns: `{ "subagent_id": "<id>", "status": "cancelled" }`
