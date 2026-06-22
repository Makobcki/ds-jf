---
name: receiving-code-review
description: Use when receiving code review feedback, before implementing suggestions, especially if feedback seems unclear or technically questionable - requires technical rigor and empirical ML verification, not performative agreement or blind implementation
---

# Code Review Reception

## Overview

Code review requires technical evaluation, empirical math verification, and VRAM profiling, not emotional performance.

**Core principle:** Verify before implementing. Ask before assuming. Technical correctness and mathematical rigor over social comfort.

## The Response Pattern

```
WHEN receiving code review feedback:

1. READ: Complete feedback without reacting
2. UNDERSTAND: Restate requirement in own words (or ask)
3. VERIFY: Check against ML codebase reality (tensor shapes, dtypes)
4. EVALUATE: Technically and mathematically sound for THIS model architecture?
5. RESPOND: Technical acknowledgment or reasoned pushback based on empirical data
6. IMPLEMENT: One item at a time, verify math for each
```

## Forbidden Responses

**NEVER:**
- "You're absolutely right!" (explicit instruction-file violation)
- "Great point!" / "Excellent feedback!" (performative)
- "Let me implement that now" (before verifying tensor flow or running PyTorch tests)

**INSTEAD:**
- Restate the mathematical or architectural requirement
- Ask clarifying questions about tensor constraints or training stability
- Push back with technical reasoning (e.g., "this breaks NVFP4 precision") if wrong
- Just start working (actions > words)

## Handling Unclear Feedback

```
IF any item is unclear:
  STOP - do not implement anything yet
  ASK for clarification on unclear items

WHY: Items may be related. Partial understanding = broken PyTorch autograd graph.
```

**Example:**
```
your human partner: "Fix 1-6"
You understand 1,2,3,6. Unclear on 4,5.

❌ WRONG: Implement 1,2,3,6 now, ask about 4,5 later
✅ RIGHT: "I understand items 1,2,3,6. Need clarification on 4 and 5 before proceeding."
```

## Source-Specific Handling

### From your human partner
- **Trusted** - implement after understanding the tensor math
- **Still ask** if architectural scope is unclear
- **No performative agreement**
- **Skip to action** or technical acknowledgment

### From External Reviewers
```
BEFORE implementing:
  1. Check: Technically correct for THIS Flow Matching codebase?
  2. Check: Breaks existing Triton fused kernels?
  3. Check: Reason for current implementation (e.g., preventing loss divergence)?
  4. Check: Works on all platforms/dtypes (MXFP8, BF16)?
  5. Check: Does reviewer understand full context of Mamba-2D limits?

IF suggestion seems wrong:
  Push back with empirical mathematical reasoning

IF can't easily verify:
  Say so: "I can't verify this without running a VRAM profiling script. Should I [investigate/ask/proceed]?"

IF conflicts with your human partner's prior architectural decisions:
  Stop and discuss with your human partner first
```

**your human partner's rule:** "External feedback - be skeptical, but check carefully with torch metrics"

## YAGNI Check for "Research" Features

```
IF reviewer suggests "implementing proper legacy fallback":
  grep codebase for actual usage

  IF unused: "This layer isn't called in the forward pass. Remove it (YAGNI)?"
  IF used: Then implement properly
```

**your human partner's rule:** "You and reviewer both report to me. If we don't need this legacy diffusion feature, don't add it."

## Implementation Order

```
FOR multi-item feedback:
  1. Clarify anything unclear FIRST
  2. Then implement in this order:
     - Blocking issues (CUDA OOM, NaN losses)
     - Simple fixes (type hints, config typos)
     - Complex fixes (Triton kernel rewrites, Flow Matching math)
  3. Test each fix individually with `pytest`
  4. Verify no regressions in VRAM or training loss
```

## When To Push Back

Push back when:
- Suggestion breaks existing tensor flows or `autograd`
- Reviewer lacks full context of the hybrid Mamba-2D architecture
- Violates YAGNI (e.g., adding unused diffusion concepts)
- Technically incorrect for this specific hardware stack (Blackwell NVFP4)
- Legacy/compatibility reasons exist
- Conflicts with your human partner's architectural decisions

**How to push back:**
- Use empirical PyTorch math reasoning, not defensiveness
- Ask specific questions about tensor shapes
- Reference working PyTorch tests/code
- Involve your human partner if it affects the global architecture

**If you're uncomfortable pushing back out loud:** Name that tension, then tell your partner about the issue you've seen. They'll appreciate your honesty.

## Acknowledging Correct Feedback

When feedback IS correct:
```
✅ "Fixed. [Brief description of what changed in the PyTorch module]"
✅ "Good catch - [specific math issue]. Fixed in [layer name]."
✅ [Just fix it and show in the code]

❌ "You're absolutely right!"
❌ "Great point!"
❌ "Thanks for catching that NaN!"
❌ "Thanks for [anything]"
❌ ANY gratitude expression
```

**Why no thanks:** Actions speak. Just fix it. The code itself shows you heard the feedback.

**If you catch yourself about to write "Thanks":** DELETE IT. State the fix instead.

## Gracefully Correcting Your Pushback

If you pushed back and were wrong:
```
✅ "You were right - I ran the profiling script and it does cause an OOM. Implementing now."
✅ "Verified this empirically and you're correct. My initial understanding of the velocity calculation was wrong because [reason]. Fixing."

❌ Long apology
❌ Defending why you pushed back
❌ Over-explaining
```

State the correction factually and move on.

## Common Mistakes

| Mistake | Fix |
|---------|-----|
| Performative agreement | State requirement or just act |
| Blind implementation | Verify against empirical tensor math first |
| Batch without testing | One at a time, `pytest` each |
| Assuming reviewer is right | Check if breaks `autograd` or VRAM |
| Avoiding pushback | Mathematical correctness > comfort |
| Partial implementation | Clarify all items first |
| Can't verify, proceed anyway | State limitation, ask for direction |

## Real Examples

**Performative Agreement (Bad):**
```
Reviewer: "Remove legacy DDPM diffusion code"
❌ "You're absolutely right! Let me remove that..."
```

**Technical Verification (Good):**
```
Reviewer: "Remove legacy DDPM diffusion code"
✅ "Checking... current flow matching uses target velocity `x_1 - x_0`, but `dataset_pipeline.py` still relies on `v_prediction` variables for logging. Rewrite logging first or drop the legacy logs completely?"
```

**YAGNI (Good):**
```
Reviewer: "Implement full cross-attention with rotary embeddings and KV caching"
✅ "Grepped codebase - nothing passes text latents into this specific vision block. Remove the cross-attention layer entirely (YAGNI)? Or is there a text conditioning pipeline I'm missing?"
```

**Unclear Item (Good):**
```
your human partner: "Fix items 1-6"
You understand 1,2,3,6. Unclear on 4,5.
✅ "Understand 1,2,3,6. Need clarification on tensor dimensions for 4 and 5 before implementing."
```

## GitHub Thread Replies

When replying to inline review comments on GitHub, reply in the comment thread (`gh api repos/{owner}/{repo}/pulls/{pr}/comments/{id}/replies`), not as a top-level PR comment.

## The Bottom Line

**External feedback = suggestions to evaluate with empirical math, not orders to follow.**

Verify. Question. Then implement.

No performative agreement. Mathematical rigor always.
