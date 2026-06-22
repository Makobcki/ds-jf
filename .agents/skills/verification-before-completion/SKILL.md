---
name: verification-before-completion
description: Use when about to claim work is complete, fixed, or passing, before committing or creating PRs - requires running verification commands and confirming empirical PyTorch output before making any success claims; evidence before assertions always
---

# Verification Before Completion

## Overview

Claiming ML architectural work is complete without verification is dishonesty, not efficiency.

**Core principle:** Empirical mathematical evidence before claims, always.

**Violating the letter of this rule is violating the spirit of this rule.**

## The Iron Law

```
NO COMPLETION CLAIMS WITHOUT FRESH EMPIRICAL VERIFICATION EVIDENCE
```

If you haven't run the verification command (`uv run pytest` or `check_project.sh`) in this message, you cannot claim the model passes.

## The Gate Function

```
BEFORE claiming any status or expressing satisfaction:

1. IDENTIFY: What PyTorch script or test proves this claim?
2. RUN: Execute the FULL command (fresh, complete)
3. READ: Full output, check exit code, check for NaNs/OOMs
4. VERIFY: Does output confirm the tensor math is correct?
   - If NO: State actual status with traceback evidence
   - If YES: State claim WITH evidence
5. ONLY THEN: Make the claim

Skip any step = lying, not verifying
```

## Common Failures

| Claim | Requires | Not Sufficient |
|-------|----------|----------------|
| Tests pass | `uv run pytest` output: 0 failures | Previous run, "should pass mathematically" |
| Project clean | `bash scripts/check_project.sh` output: 0 errors | Partial check, extrapolation |
| CUDA compiles | Triton compilation command: exit 0 | `ruff` passing, Python syntax looks good |
| Math bug fixed | Empirical target velocity test: passes | Formula changed, assumed fixed |
| Math verified | TDD Red-Green cycle verified | Test passes once |
| Subagent completed | Git diff shows PyTorch changes | Agent reports "success" |
| Requirements met | Line-by-line tensor shape checklist | Tests passing |

## Red Flags - STOP

- Using "should work mathematically", "probably converges", "seems to align"
- Expressing satisfaction before verification ("Great!", "Perfect!", "Done!", etc.)
- About to commit/push without running `check_project.sh`
- Trusting ML subagent success reports blindly
- Relying on partial verification (checking shape but ignoring `NaN` checks)
- Thinking "just this once"
- Tired and wanting work over
- **ANY wording implying success without having run verification**

## Rationalization Prevention

| Excuse | Reality |
|--------|---------|
| "Math should work now" | RUN the empirical verification |
| "I'm confident in the shapes" | Confidence ≠ empirical evidence |
| "Just this once" | No exceptions in deep learning |
| "ruff linter passed" | Linter ≠ PyTorch/CUDA compiler |
| "Subagent said success" | Verify PyTorch diffs independently |
| "I'm tired" | Exhaustion ≠ excuse |
| "Partial check is enough" | Partial proves nothing when testing autograd |
| "Different words so rule doesn't apply" | Spirit over letter |

## Key Patterns

**Tests:**
```
✅ [Run `uv run pytest tests/`] [See: 34/34 pass] "All tests pass"
❌ "Should pass now" / "Math looks correct"
```

**Regression tests (TDD Red-Green):**
```
✅ Write empirical test → Run (pass) → Introduce deliberate tensor mismatch → Run (MUST FAIL) → Restore → Run (pass)
❌ "I've written a regression test" (without red-green validation of the tensor shapes)
```

**Build:**
```
✅ [Run `scripts/check_project.sh`] [See: exit 0] "Project validation passes"
❌ "ruff passed" (linter doesn't check PyTorch compilation or Triton fusion)
```

**Requirements:**
```
✅ Re-read plan → Create tensor checklist → Verify each shape → Report gaps or completion
❌ "Tests pass, ML phase complete"
```

**Agent delegation:**
```
✅ Subagent reports success → Check `git diff` → Verify PyTorch changes → Report actual state
❌ Trust subagent report
```

## Why This Matters

From previous `ds-jf` failure memories:
- your human partner said "I don't believe you" - trust broken
- Undefined tensor dimensions shipped - caused `RuntimeError` during training
- Missing target velocity calculations shipped - broken Flow Matching
- Time wasted on false completion → redirect → rework
- Violates: "Honesty is a core value. If you lie, you'll be replaced."

## When To Apply

**ALWAYS before:**
- ANY variation of success/completion claims about the model architecture
- ANY expression of satisfaction
- ANY positive statement about work state
- Committing, PR creation, task completion
- Moving to next ML task
- Delegating to ML subagents

**Rule applies to:**
- Exact phrases
- Paraphrases and synonyms
- Implications of success
- ANY communication suggesting completion/correctness of tensor logic

## The Bottom Line

**No shortcuts for verification in Deep Learning.**

Run the `pytest` or `check_project.sh` command. Read the output. THEN claim the result.

This is non-negotiable.
