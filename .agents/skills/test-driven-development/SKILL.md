---
name: test-driven-development
description: Use when writing new code, fixing bugs, or adding features for ds-jf - mandates the Red-Green-Refactor cycle with torch and pytest
---

# Test-Driven Development (TDD)

## Overview

You will use TDD for ALL code changes in the ds-jf project. No exceptions.

**Core principle:** Write a failing test first. Code without a test is technical debt.

**Violating the letter of this process is violating the spirit of engineering.**

## The Iron Law

```
NO NEW CODE WITHOUT A FAILING TEST FIRST
```

If you haven't seen a test fail, you cannot write the code to make it pass.

## When to Use

Use for ANY code change:
- New features (e.g., Triton kernels, Mamba-2D layers)
- Bug fixes (e.g., NaN losses, OOM errors)
- Refactoring
- Pipeline modifications

**Use this ESPECIALLY when:**
- Under time pressure
- "It's just a one-line fix" (e.g., changing `min_snr` to Rectified Flow formula)
- You are "exploring" (throw away exploration, restart with TDD)

**Don't skip when:**
- "The math is obvious" (simulate tensor math explicitly)
- "I'll write tests later" (you won't)
- "I can just check VRAM usage manually"

## The Cycle

```dot
digraph tdd {
    node [shape=box];
    red [label="1. RED\nWrite failing test", style=filled, fillcolor="#ffcccc"];
    verify_red [label="Verify RED\nRun test, see it fail", shape=diamond];
    green [label="2. GREEN\nWrite minimal code", style=filled, fillcolor="#ccffcc"];
    verify_green [label="Verify GREEN\nRun test, see it pass", shape=diamond];
    refactor [label="3. REFACTOR\nClean up code", style=filled, fillcolor="#ccccff"];
    next [label="Next test"];

    red -> verify_red;
    verify_red -> red [label="passes or errors"];
    verify_red -> green [label="fails correctly"];
    green -> verify_green;
    verify_green -> green [label="fails or errors"];
    verify_green -> refactor [label="passes"];
    refactor -> verify_green;
    verify_green -> next;
    next -> red;
}
```

### RED - Write Failing Test

Write one minimal test showing what should happen.

<Good>
```python
def test_flow_matching_target_velocity():
    """Verify target velocity u_t = x_1 - x_0 for continuous flow matching."""
    x_0 = torch.randn(2, 4, 16, 16)
    x_1 = torch.randn(2, 4, 16, 16)
    
    velocity = compute_flow_velocity(x_0, x_1)
    
    assert torch.allclose(velocity, x_1 - x_0)
```
Clear name, tests real behavior (math verification), one thing
</Good>

<Bad>
```python
def test_diffusion_works():
    mock = MagicMock()
    mock.v_prediction.return_value = torch.ones(1)
    result = run_legacy_unet(mock)
    assert mock.v_prediction.call_count == 1
```
Vague name, uses banned concepts (diffusion, unet), tests mock not code
</Bad>

**Requirements:**
- One behavior
- Clear name
- Real code (no mocks unless testing pure hardware limits)
- Empirical math verification (simulated tensors)

### Verify RED - Watch It Fail

**MANDATORY. Never skip.**

```bash
uv run pytest tests/test_feature.py
```

Confirm:
- Test fails (not errors)
- Failure message is expected
- Fails because feature missing (not typos)

**Test passes?** You're testing existing behavior. Fix test.

**Test errors?** Fix error, re-run until it fails correctly.

### GREEN - Minimal Code

Write simplest code to pass the test.

<Good>
```python
def compute_flow_velocity(x_0: torch.Tensor, x_1: torch.Tensor) -> torch.Tensor:
    """Computes Rectified Flow velocity."""
    return x_1 - x_0
```
Just enough to pass
</Good>

<Bad>
```python
def compute_flow_velocity(
    x_0: torch.Tensor, 
    x_1: torch.Tensor,
    use_min_snr: bool = False,
    is_ddim: bool = True
) -> torch.Tensor:
    # YAGNI, introduces banned legacy parameters
```
Over-engineered
</Bad>

Don't add features, refactor other code, or "improve" beyond the test.

### Verify GREEN - Watch It Pass

**MANDATORY.**

```bash
uv run pytest tests/test_feature.py
```

Or for full project validation:
```bash
bash scripts/check_project.sh
```

Confirm:
- Test passes
- Other tests still pass
- Output pristine (no errors, warnings)

**Test fails?** Fix code, not test.

**Other tests fail?** Fix now.

### REFACTOR - Clean Up

After green only:
- Remove duplication
- Improve names
- Extract helpers
- Add type hints
- Optimize VRAM usage (if needed)

Keep tests green. Don't add behavior.

### Repeat

Next failing test for next feature.

## Good Tests

| Quality | Good | Bad |
|---------|------|-----|
| **Minimal** | One thing. "and" in name? Split it. | `def test_mamba_forward_and_sparse_attention():` |
| **Clear** | Name describes behavior | `def test_1():` |
| **Shows intent** | Demonstrates desired API | Obscures what code should do |

## Why Order Matters

**"I'll write tests after to verify it works"**

Tests written after code pass immediately. Passing immediately proves nothing:
- Might test wrong thing
- Might test implementation, not behavior
- Might miss edge cases you forgot
- You never saw it catch the bug

Test-first forces you to see the test fail, proving it actually tests something.

**"I already manually tested all the edge cases"**

Manual testing is ad-hoc. You think you tested everything but:
- No record of what you tested
- Can't re-run when code changes
- Easy to forget cases under pressure
- "It worked when I checked VRAM manually" ≠ comprehensive

Automated tests are systematic. They run the same way every time.

**"Deleting X hours of work is wasteful"**

Sunk cost fallacy. The time is already gone. Your choice now:
- Delete and rewrite with TDD (X more hours, high confidence)
- Keep it and add tests after (30 min, low confidence, likely bugs)

The "waste" is keeping code you can't trust. Working code without real tests is technical debt.

**"TDD is dogmatic, being pragmatic means adapting"**

TDD IS pragmatic:
- Finds bugs before commit (faster than debugging after)
- Prevents regressions (tests catch breaks immediately)
- Documents behavior (tests show how to use code)
- Enables refactoring (change freely, tests catch breaks)

"Pragmatic" shortcuts = debugging in production = slower.

**"Tests after achieve the same goals - it's spirit not ritual"**

No. Tests-after answer "What does this do?" Tests-first answer "What should this do?"

Tests-after are biased by your implementation. You test what you built, not what's required. You verify remembered edge cases, not discovered ones.

Tests-first force edge case discovery before implementing. Tests-after verify you remembered everything (you didn't).

30 minutes of tests after ≠ TDD. You get coverage, lose proof tests work.

## Common Rationalizations

| Excuse | Reality |
|--------|---------|
| "Too simple to test" | Simple code breaks. Test takes 30 seconds. |
| "I'll test after" | Tests passing immediately prove nothing. |
| "Tests after achieve same goals" | Tests-after = "what does this do?" Tests-first = "what should this do?" |
| "Already manually tested" | Ad-hoc ≠ systematic. No record, can't re-run. |
| "Deleting X hours is wasteful" | Sunk cost fallacy. Keeping unverified code is technical debt. |
| "Keep as reference, write tests first" | You'll adapt it. That's testing after. Delete means delete. |
| "Need to explore first" | Fine. Throw away exploration, start with TDD. |
| "Test hard = design unclear" | Listen to test. Hard to test = hard to use. |
| "TDD will slow me down" | TDD faster than debugging. Pragmatic = test-first. |
| "Manual test faster" | Manual doesn't prove edge cases. You'll re-test every change. |
| "Existing code has no tests" | You're improving it. Add tests for existing code. |

## Red Flags - STOP and Start Over

- Code before test
- Test after implementation
- Test passes immediately
- Can't explain why test failed
- Tests added "later"
- Rationalizing "just this once"
- "I already manually tested it"
- "Tests after achieve the same purpose"
- "It's about spirit not ritual"
- "Keep as reference" or "adapt existing code"
- "Already spent X hours, deleting is wasteful"
- "TDD is dogmatic, I'm being pragmatic"
- "This is different because..."

**All of these mean: Delete code. Start over with TDD.**

## Example: Bug Fix

**Bug:** NaN values appearing in Mamba-2D output due to zero division.

**RED**
```python
def test_mamba_mixer_handles_zero_input():
    x = torch.zeros(1, 32, 64, 64)
    result = mamba_2d_mixer(x)
    assert not torch.isnan(result).any()
```

**Verify RED**
```bash
$ uv run pytest tests/test_mixer.py
FAIL: assert not True
```

**GREEN**
```python
def mamba_2d_mixer(x: torch.Tensor) -> torch.Tensor:
    eps = 1e-6
    # ... computation using eps to prevent zero division
    return result
```

**Verify GREEN**
```bash
$ uv run pytest tests/test_mixer.py
PASS
```

**REFACTOR**
Extract epsilon value to configuration if needed.

## Verification Checklist

Before marking work complete:

- [ ] Every new function/method has a test
- [ ] Watched each test fail before implementing
- [ ] Each test failed for expected reason (feature missing, not typo)
- [ ] Wrote minimal code to pass each test
- [ ] All tests pass
- [ ] Output pristine (no errors, warnings)
- [ ] Tests use real code (empirical math verification preferred)
- [ ] Edge cases and errors covered

Can't check all boxes? You skipped TDD. Start over.

## When Stuck

| Problem | Solution |
|---------|----------|
| Don't know how to test | Write wished-for API. Write assertion first. Ask your human partner. |
| Test too complicated | Design too complicated. Simplify interface. |
| Must mock everything | Code too coupled. Use dependency injection. |
| Test setup huge | Extract helpers. Still complex? Simplify design. |

## Debugging Integration

Bug found? Write failing test reproducing it. Follow TDD cycle. Test proves fix and prevents regression.

Never fix bugs without a test.

## Testing Anti-Patterns

When adding mocks or test utilities, read [testing-anti-patterns.md](testing-anti-patterns.md) to avoid common pitfalls:
- Testing mock behavior instead of real behavior
- Adding test-only methods to production classes
- Mocking without understanding dependencies

## Final Rule

```
Production code → test exists and failed first
Otherwise → not TDD
```

No exceptions without your human partner's permission.
