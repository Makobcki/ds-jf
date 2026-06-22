---
name: systematic-debugging
description: Use when encountering training instability, loss plateaus, OOM errors, or unexpected model behavior, before proposing fixes
---

# Systematic Debugging

## Overview

Random fixes waste time and create new bugs. Quick patches mask underlying issues, especially in deep learning architectures.

**Core principle:** ALWAYS find root cause before attempting fixes. Symptom fixes are failure.

**Violating the letter of this process is violating the spirit of debugging.**

## The Iron Law

```
NO FIXES WITHOUT ROOT CAUSE INVESTIGATION FIRST
```

If you haven't completed Phase 1, you cannot propose fixes.

## When to Use

Use for ANY technical issue:
- Training instability or loss plateaus
- NaN gradients or diverged losses
- CUDA Out-of-Memory (OOM) errors
- Triton kernel compilation failures
- Tensor shape mismatches
- Unexpected generative output (e.g., noise instead of images)

**Use this ESPECIALLY when:**
- Under time pressure (emergencies make guessing tempting)
- "Just one quick fix" seems obvious (e.g., "just add a clamp()")
- You've already tried multiple fixes
- Previous fix didn't work
- You don't fully understand the math or the issue

**Don't skip when:**
- Issue seems simple (simple bugs have root causes too)
- You're in a hurry (rushing guarantees rework)
- Manager wants it fixed NOW (systematic is faster than thrashing)

## The Four Phases

You MUST complete each phase before proceeding to the next.

### Phase 1: Root Cause Investigation

**BEFORE attempting ANY fix:**

1. **Read Error Messages Carefully**
   - Don't skip past errors or warnings
   - They often contain the exact solution (e.g., specific tensor dimensions in shape mismatch)
   - Read stack traces completely, all the way to the C++/CUDA bindings if necessary
   - Note line numbers, file paths, error codes (e.g., device-side assert triggered)

2. **Reproduce Consistently**
   - Can you trigger it reliably?
   - What are the exact steps? (e.g., specific batch size, sequence length)
   - Does it happen every time?
   - If not reproducible → gather more data, don't guess

3. **Check Recent Changes (Regression First)**
   - What changed that could cause this?
   - Run `git log -p -n 10` on files related to the failing component
   - Look for recent mathematical or architectural changes
   - Check new dependencies, config changes, environment variables (`TORCH_USE_CUDA_DSA`, etc.)

4. **Gather Evidence in Multi-Component Systems**

   **WHEN system has multiple components (Dataset → Text Encoder → Latent VAE → Flow Matcher → Triton Kernel):**

   **BEFORE proposing fixes, add diagnostic instrumentation:**
   ```
   For EACH component boundary:
     - Log what tensor shapes and dtypes enter component
     - Log what tensor shapes and dtypes exit component
     - Verify device allocation (CPU/GPU)
     - Check for NaN/Inf at each layer using `torch.isnan().any()`

   Run once to gather evidence showing WHERE it breaks
   THEN analyze evidence to identify failing component
   THEN investigate that specific component
   ```

   **Example (multi-layer ML pipeline):**
   ```python
   # Layer 1: Text Embedding (CLIP/T5)
   print("=== Text Embeddings: ===")
   print(f"Shape: {text_embeds.shape}, Has NaN: {torch.isnan(text_embeds).any()}")

   # Layer 2: Image Latents (VAE)
   print("=== Image Latents: ===")
   print(f"Shape: {img_latents.shape}, Has NaN: {torch.isnan(img_latents).any()}")

   # Layer 3: Flow Matcher Velocity
   print("=== Velocity Target: ===")
   velocity = x_1 - x_0
   print(f"Velocity range: [{velocity.min()}, {velocity.max()}]")

   # Layer 4: Mamba-2D / Sparse Attention Forward Pass
   output = model(x_t, text_embeds, t)
   print(f"Model output Has NaN: {torch.isnan(output).any()}")
   ```

   **This reveals:** Which layer fails (Text/Latents ✓, Flow Target ✓, Model ✗)

5. **Trace Data Flow & Empirical Math Verification**

   **WHEN error is deep in call stack or math is complex:**

   See `gradient-anomaly-tracing.md` (if available) for the complete backward tracing technique.

   **Quick version:**
   - Where does bad value originate?
   - Write a standalone Python script simulating `torch` tensors to explicitly calculate target values.
   - Keep tracing up until you find the source
   - Fix at source, not at symptom (e.g., fix the zero-division, don't just `torch.nan_to_num`)

### Phase 2: Pattern Analysis

**Find the pattern before fixing:**

1. **Find Working Examples**
   - Locate similar working code in same codebase
   - What works that's similar to what's broken? (e.g., standard Attention vs Sparse Attention)

2. **Compare Against References**
   - If implementing pattern, read reference implementation COMPLETELY (e.g., original Mamba or Rectified Flow papers)
   - Don't skim - read every line
   - Understand the pattern fully before applying

3. **Identify Differences**
   - What's different between working and broken?
   - List every difference, however small
   - Don't assume "that can't matter"

4. **Understand Dependencies**
   - What other components does this need?
   - What settings, config, environment?
   - What assumptions does it make? (e.g., sequence length must be multiple of block size)

### Phase 3: Hypothesis and Testing

**Scientific method:**

1. **Form Single Hypothesis**
   - State clearly: "I think X is the root cause because Y"
   - Write it down
   - Be specific, not vague

2. **Test Minimally**
   - Make the SMALLEST possible change to test hypothesis
   - One variable at a time (e.g., reduce batch size to 1, or disable mixed precision)
   - Don't fix multiple things at once

3. **Verify Before Continuing**
   - Did it work? Yes → Phase 4
   - Didn't work? Form NEW hypothesis
   - DON'T add more fixes on top

4. **When You Don't Know**
   - Say "I don't understand X"
   - Don't pretend to know
   - Ask for help
   - Research more

### Phase 4: Implementation

**Fix the root cause, not the symptom:**

1. **Create Failing Test Case**
   - Simplest possible reproduction
   - Automated test if possible (using `uv run pytest`)
   - One-off Python script explicitly simulating the tensor math if no framework
   - MUST have before fixing
   - Use the `ds-jf:test-driven-development` skill for writing proper failing tests

2. **Implement Single Fix**
   - Address the root cause identified
   - ONE change at a time
   - No "while I'm here" improvements
   - No bundled refactoring

3. **Verify Fix**
   - Test passes now?
   - No other tests broken?
   - Issue actually resolved?

4. **If Fix Doesn't Work**
   - STOP
   - Count: How many fixes have you tried?
   - If < 3: Return to Phase 1, re-analyze with new information
   - **If ≥ 3: STOP and question the architecture (step 5 below)**
   - DON'T attempt Fix #4 without architectural discussion

5. **If 3+ Fixes Failed: Question Architecture**

   **Pattern indicating architectural problem:**
   - Each fix reveals new shared state/coupling/problem in different place
   - Fixes require "massive refactoring" to implement
   - Each fix creates new symptoms elsewhere (e.g., fixing NaNs causes OOM)

   **STOP and question fundamentals:**
   - Is this pattern fundamentally sound?
   - Are we "sticking with it through sheer inertia"?
   - Should we refactor architecture vs. continue fixing symptoms?

   **Discuss with your human partner before attempting more fixes**

   This is NOT a failed hypothesis - this is a wrong architecture.

## Red Flags - STOP and Follow Process

If you catch yourself thinking:
- "Quick fix for now, investigate later"
- "Just try changing X and see if it works"
- "Add multiple changes, run tests"
- "Skip the test, I'll manually verify VRAM"
- "It's probably X, let me fix that"
- "I don't fully understand but this might work"
- "Pattern says X but I'll adapt it differently"
- "Here are the main problems: [lists fixes without investigation]"
- Proposing solutions before tracing tensor data flow
- **"One more fix attempt" (when already tried 2+)**
- **Each fix reveals new problem in different place**

**ALL of these mean: STOP. Return to Phase 1.**

**If 3+ fixes failed:** Question the architecture (see Phase 4.5)

## your human partner's Signals You're Doing It Wrong

**Watch for these redirections:**
- "Is that not happening?" - You assumed without verifying
- "Will it show us...?" - You should have added evidence gathering
- "Stop guessing" - You're proposing fixes without understanding
- "Ultra-think this" - Question fundamentals, not just symptoms
- "We're stuck?" (frustrated) - Your approach isn't working

**When you see these:** STOP. Return to Phase 1.

## Common Rationalizations

| Excuse | Reality |
|--------|---------|
| "Issue is simple, don't need process" | Simple issues have root causes too. Process is fast for simple bugs. |
| "Emergency, no time for process" | Systematic debugging is FASTER than guess-and-check thrashing. |
| "Just try this first, then investigate" | First fix sets the pattern. Do it right from the start. |
| "I'll write test after confirming fix works" | Untested fixes don't stick. Test first proves it. |
| "Multiple fixes at once saves time" | Can't isolate what worked. Causes new bugs. |
| "Reference too long, I'll adapt the pattern" | Partial understanding guarantees bugs. Read it completely. |
| "I see the problem, let me fix it" | Seeing symptoms ≠ understanding root cause. |
| "One more fix attempt" (after 2+ failures) | 3+ failures = architectural problem. Question pattern, don't fix again. |

## Quick Reference

| Phase | Key Activities | Success Criteria |
|-------|---------------|------------------|
| **1. Root Cause** | Read errors, reproduce, check git logs, gather tensor evidence | Understand WHAT and WHY |
| **2. Pattern** | Find working examples, compare math | Identify differences |
| **3. Hypothesis** | Form theory, test minimally (e.g. batch size 1) | Confirmed or new hypothesis |
| **4. Implementation** | Create empirical test, fix, verify | Bug resolved, tests pass |

## When Process Reveals "No Root Cause"

If systematic investigation reveals issue is truly environmental, timing-dependent, hardware-dependent (e.g. NVFP4 limits), or external:

1. You've completed the process
2. Document what you investigated
3. Implement appropriate handling (retry, fallback to FP32, error message)
4. Add monitoring/logging for future investigation

**But:** 95% of "no root cause" cases are incomplete investigation.

## Supporting Techniques

These techniques are part of systematic debugging and available in this directory:

- **`gradient-anomaly-tracing.md`** - Trace bugs backward through network layers to find original trigger
- **`defense-in-depth.md`** - Add validation at multiple layers after finding root cause
- **`empirical-math-verification.md`** - Replace mental math assumptions with explicit tensor simulations

**Related skills:**
- **ds-jf:test-driven-development** - For creating failing test case (Phase 4, Step 1)
- **ds-jf:verification-before-completion** - Verify fix worked before claiming success

## Real-World Impact

From debugging sessions:
- Systematic approach: 15-30 minutes to fix
- Random fixes approach: 2-3 hours of thrashing
- First-time fix rate: 95% vs 40%
- New bugs introduced: Near zero vs common
