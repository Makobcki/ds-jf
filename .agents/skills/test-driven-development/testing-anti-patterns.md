# Testing Anti-Patterns

**Load this reference when:** writing or changing tests, adding mocks, or tempted to add test-only methods to production code.

## Overview

Tests must verify real behavior, not mock behavior. Mocks are a means to isolate, not the thing being tested.

**Core principle:** Test what the code does, not what the mocks do.

**Following strict TDD prevents these anti-patterns.**

## The Iron Laws

```
1. NEVER test mock behavior
2. NEVER add test-only methods to production classes
3. NEVER mock without understanding dependencies
```

## Anti-Pattern 1: Testing Mock Behavior

**The violation:**
```python
# ❌ BAD: Testing that the mock exists or was called with specific shapes instead of mathematical correctness
def test_attention_layer():
    mock_attention = MagicMock()
    model = Mamba2DModel(attention_layer=mock_attention)
    x = torch.randn(1, 32, 64, 64)
    model(x)
    
    mock_attention.assert_called_once()
```

**Why this is wrong:**
- You're verifying the mock was called, not that the attention layer works
- Test passes even if the mathematical output of attention is completely wrong (e.g., NaN)
- Tells you nothing about real behavior

**your human partner's correction:** "Are we testing the behavior of a mock?"

**The fix:**
```python
# ✅ GOOD: Test real mathematical behavior with empirical verification
def test_attention_layer():
    attention = SparseAttentionLayer()
    model = Mamba2DModel(attention_layer=attention)
    x = torch.randn(1, 32, 64, 64)
    
    output = model(x)
    assert output.shape == x.shape
    assert not torch.isnan(output).any()
```

### Gate Function

```
BEFORE asserting on any mock element:
  Ask: "Am I testing real mathematical behavior or just mock existence?"

  IF testing mock existence:
    STOP - Delete the assertion or unmock the layer

  Test real tensor math behavior instead
```

## Anti-Pattern 2: Test-Only Methods in Production

**The violation:**
```python
# ❌ BAD: _override_velocity_for_test only used in tests
class ContinuousFlowMatcher:
    def _override_velocity_for_test(self, mock_velocity):
        self.velocity = mock_velocity
        
    def compute_loss(self, x_0, x_1):
        # ... real computation
        pass
```

**Why this is wrong:**
- Production class polluted with test-only state mutation
- Dangerous if accidentally called in production (corrupts target velocities)
- Violates YAGNI and separation of concerns

**The fix:**
```python
# ✅ GOOD: Test utilities handle test-specific setup
# ContinuousFlowMatcher has no _override_velocity_for_test - it's stateless

# In tests/utils.py
def create_mock_flow_matcher(velocity_override):
    matcher = ContinuousFlowMatcher()
    matcher.velocity = velocity_override  # Set state externally if absolutely needed for isolation
    return matcher
```

### Gate Function

```
BEFORE adding any method to production class:
  Ask: "Is this only used by tests?"

  IF yes:
    STOP - Don't add it
    Put it in test utilities instead
```

## Anti-Pattern 3: Mocking Without Understanding

**The violation:**
```python
# ❌ BAD: Mock breaks PyTorch autograd graph that test depends on!
@patch('ds_jf.layers.linear.LinearLayer.forward')
def test_gradient_flow(mock_linear):
    # Mock prevents backward pass because it returns a detached tensor
    mock_linear.return_value = torch.ones(1, 10)

    loss = model(torch.randn(1, 10)).sum()
    loss.backward()  # Will throw "element 0 of tensors does not require grad"
```

**Why this is wrong:**
- Mocked method destroyed the `autograd` graph
- Over-mocking to "be safe" breaks PyTorch backpropagation
- Test fails mysteriously because of mock mechanics, not code logic

**The fix:**
```python
# ✅ GOOD: Mock at correct level or use identity operations
def test_gradient_flow():
    # Don't mock the PyTorch operation, just use smaller dimensions if slow
    model = SmallModelVariant()
    loss = model(torch.randn(1, 10, requires_grad=True)).sum()
    loss.backward()
    assert model.parameters().grad is not None
```

### Gate Function

```
BEFORE mocking any method:
  STOP - Don't mock yet

  1. Ask: "What side effects does the real method have? (e.g., autograd tracking)"
  2. Ask: "Does this test depend on any of those side effects?"
  3. Ask: "Do I fully understand what this test needs?"

  IF depends on side effects like autograd:
    Use smaller real tensor sizes instead of mocking
    OR use test doubles that preserve necessary autograd behavior
```

## Anti-Pattern 4: Incomplete Mocks

**The violation:**
```python
# ❌ BAD: Partial mock of a dataloader batch
mock_batch = {
    'images': torch.randn(2, 3, 256, 256),
    'text': "A cat"
    # Missing: 'attention_mask' that downstream code uses
}

# Later: breaks when Mamba-2D tries to apply attention_mask
```

**Why this is wrong:**
- **Partial mocks hide structural assumptions** - You only mocked fields you know about
- **Downstream code may depend on fields you didn't include** - Silent failures
- **Tests pass but integration fails** - Mock incomplete, real Dataset complete
- **False confidence** - Test proves nothing about real behavior

**The Iron Rule:** Mock the COMPLETE data structure as it exists in reality, not just fields your immediate test uses.

**The fix:**
```python
# ✅ GOOD: Mirror real Dataset completeness
mock_batch = {
    'images': torch.randn(2, 3, 256, 256),
    'text': "A cat",
    'attention_mask': torch.ones(2, 77)
    # All fields real Dataset returns
}
```

### Gate Function

```
BEFORE creating mock tensors or batches:
  Check: "What fields does the real Dataloader return?"

  Actions:
    1. Examine actual Dataset output
    2. Include ALL fields model might consume downstream
    3. Verify mock matches real tensor shapes exactly

  If uncertain: Include all documented fields and tensor shapes
```

## Anti-Pattern 5: Integration Tests as Afterthought

**The violation:**
```
✅ Implementation of Triton kernel complete
❌ No tests written
"Ready for benchmarking"
```

**Why this is wrong:**
- Testing is part of implementation, not optional follow-up
- TDD would have caught this
- Can't claim complete without tests

**The fix:**
```
TDD cycle:
1. Write failing empirical math test (comparing Triton output to PyTorch fallback)
2. Implement Triton kernel to pass
3. Refactor and Optimize
4. THEN claim complete
```

## When Mocks Become Too Complex

**Warning signs:**
- Mock setup longer than test logic
- Mocking PyTorch internals to make test pass
- Test breaks when mock changes, but code works

**your human partner's question:** "Do we need to be using a mock here?"

**Consider:** Real tensor operations with small dimensions (e.g., 2x2 matrices) are almost always simpler and better than complex mocks.

## TDD Prevents These Anti-Patterns

**Why TDD helps:**
1. **Write test first** → Forces you to think about what you're actually testing mathematically
2. **Watch it fail** → Confirms test tests real behavior, not mocks
3. **Minimal implementation** → No test-only methods creep in
4. **Real dependencies** → You see what the test actually needs before mocking

**If you're testing mock behavior, you violated TDD** - you added mocks without watching test fail against real code first.

## Quick Reference

| Anti-Pattern | Fix |
|--------------|-----|
| Assert on mock elements | Test real PyTorch module or unmock it |
| Test-only methods in production | Move to test utilities |
| Mock without understanding | Understand PyTorch autograd first, mock minimally |
| Incomplete mocks | Mirror real Dataset dictionary completely |
| Tests as afterthought | TDD - tests first |
| Over-complex mocks | Use real small-dimension tensors instead |

## Red Flags

- Assertion checks for `mock_attention.assert_called()` instead of tensor correctness
- Methods only called in test files
- Mock setup is >50% of test
- Mock breaks PyTorch `autograd`
- Mocking "just to be safe"

## The Bottom Line

**Mocks are tools to isolate, not things to test.**

If TDD reveals you're testing mock behavior instead of empirical math, you've gone wrong.

Fix: Test real tensor math or question why you're mocking at all.
