---
name: dispatching-parallel-agents
description: Use when facing 2+ independent tasks that can be worked on without shared state or sequential dependencies
---

# Dispatching Parallel Agents

## Overview

You delegate tasks to specialized agents (e.g., *Data Pipeline Specialist*, *Triton Kernel Engineer*, *Flow Matching Architect*) with isolated context. By precisely crafting their instructions and context, you ensure they stay focused and succeed at their task. They should never inherit your session's context or history — you construct exactly what they need. This also preserves your own context for coordination work.

When you have multiple unrelated failures (different test files, different ML subsystems, different bugs), investigating them sequentially wastes time. Each investigation is independent and can happen in parallel.

**Core principle:** Dispatch one agent per independent problem domain. Let them work concurrently.

## When to Use

```dot
digraph when_to_use {
    "Multiple failures?" [shape=diamond];
    "Are they independent?" [shape=diamond];
    "Single agent investigates all" [shape=box];
    "One agent per problem domain" [shape=box];
    "Can they work in parallel?" [shape=diamond];
    "Sequential agents" [shape=box];
    "Parallel dispatch" [shape=box];

    "Multiple failures?" -> "Are they independent?" [label="yes"];
    "Are they independent?" -> "Single agent investigates all" [label="no - related"];
    "Are they independent?" -> "Can they work in parallel?" [label="yes"];
    "Can they work in parallel?" -> "Parallel dispatch" [label="yes"];
    "Can they work in parallel?" -> "Sequential agents" [label="no - shared state"];
}
```

**Use when:**
- 3+ test files failing with different root causes (e.g., Data Loader vs Triton Kernel)
- Multiple ML subsystems broken independently
- Each problem can be understood without context from others
- No shared state between investigations

**Don't use when:**
- Failures are related (fixing NaN in one layer might fix NaNs downstream)
- Need to understand full system state
- Agents would interfere with each other (e.g., editing the same base architecture file)

## The Pattern

### 1. Identify Independent Domains

Group failures by what's broken:
- File A tests: Triton Fused Attention
- File B tests: Flow Matching Target Velocity
- File C tests: Mamba-2D Mixer dimensions

Each domain is independent - fixing Triton fusion doesn't affect Mamba-2D shapes.

### 2. Create Focused Agent Tasks

Each agent gets:
- **Specific scope:** One test file or subsystem
- **Clear goal:** Make these tests pass
- **Constraints:** Don't change other code, don't use legacy diffusion terms (`unet`, `DDPM`)
- **Expected output:** Summary of what you found and fixed, with tensor shapes

### 3. Dispatch in Parallel

Issue all three subagent dispatches in the same response — they run in parallel:

```text
Subagent (Triton Kernel Engineer): "Fix test_triton_fused_attention.py failures"
Subagent (Flow Matching Architect): "Fix test_flow_matching_velocity.py failures"
Subagent (general-purpose): "Fix test_mamba_2d_mixer.py failures"
# All three run concurrently.
```

Multiple dispatch calls in one response = parallel execution. One per response = sequential.

### 4. Review and Integrate

When agents return:
- Read each summary
- Verify fixes don't conflict
- Run full test suite (`bash scripts/check_project.sh`)
- Integrate all changes

## Agent Prompt Structure

Good agent prompts are:
1. **Focused** - One clear problem domain
2. **Self-contained** - All context needed to understand the problem
3. **Specific about output** - What should the agent return?

```markdown
Fix the 3 failing tests in tests/test_triton_fused_attention.py:

1. "test_fused_attention_precision" - outputs NaN under MXFP8 dtype
2. "test_block_size_alignment" - CUDA illegal memory access on block size 128
3. "test_backward_pass_gradient" - gradients are diverging

These are kernel optimization/math issues. Your task:

1. Read the test file and understand what each test verifies mathematically
2. Identify root cause - block size misalignment or actual PyTorch bug?
3. Fix by:
   - Ensuring memory is aligned to 256 for Blackwell NVFP4/MXFP8 specs
   - Fixing bugs in the Triton grid configuration if found
   - Adjusting test expectations if testing changed behavior

Do NOT just add `torch.nan_to_num` - find the real mathematical issue.

Return: Summary of what you found and what you fixed, including updated shapes.
```

## Common Mistakes

**❌ Too broad:** "Fix all the tests" - agent gets lost
**✅ Specific:** "Fix test_triton_fused_attention.py" - focused scope

**❌ No context:** "Fix the NaNs" - agent doesn't know where
**✅ Context:** Paste the error messages, test names, and PyTorch stack traces

**❌ No constraints:** Agent might refactor the entire model architecture
**✅ Constraints:** "Do NOT change the base Attention class" or "Fix kernel math only"

**❌ Vague output:** "Fix it" - you don't know what changed
**✅ Specific:** "Return summary of root cause and tensor math changes"

## When NOT to Use

**Related failures:** Fixing one might fix others - investigate together first (e.g., loss divergence usually stems from one bad layer)
**Need full context:** Understanding requires seeing entire data flow (e.g., Latents -> Decoder)
**Exploratory debugging:** You don't know what's broken yet
**Shared state:** Agents would interfere (editing same PyTorch modules, using same resources)

## Real Example from Session

**Scenario:** 6 test failures across 3 files after major architectural refactoring

**Failures:**
- `test_triton_fused_attention.py`: 3 failures (CUDA memory access issues)
- `test_flow_matching_velocity.py`: 2 failures (Target velocity not converging)
- `test_mamba_2d_mixer.py`: 1 failure (Tensor dimension mismatch)

**Decision:** Independent domains - kernel logic separate from flow matching math separate from sequence dimensions

**Dispatch:**
```
Agent 1 → Fix test_triton_fused_attention.py
Agent 2 → Fix test_flow_matching_velocity.py
Agent 3 → Fix test_mamba_2d_mixer.py
```

**Results:**
- Agent 1: Replaced unaligned memory accesses with padded grid sizes
- Agent 2: Fixed target velocity calculation (`x_1 - x_0` instead of legacy DDPM fallback)
- Agent 3: Added missing `.permute()` to align shapes for Mamba-2D

**Integration:** All fixes independent, no conflicts, full suite green

**Time saved:** 3 problems solved in parallel vs sequentially

## Key Benefits

1. **Parallelization** - Multiple investigations happen simultaneously
2. **Focus** - Each agent has narrow scope, less context to track
3. **Independence** - Agents don't interfere with each other
4. **Speed** - 3 problems solved in time of 1

## Verification

After agents return:
1. **Review each summary** - Understand what changed mathematically
2. **Check for conflicts** - Did agents edit same PyTorch modules?
3. **Run full suite** - Verify all fixes work together (`uv run pytest`)
4. **Spot check** - Agents can make systematic errors (e.g., using `float32` everywhere instead of maintaining mixed precision)

## Real-World Impact

From debugging session:
- 6 failures across 3 PyTorch test files
- 3 agents dispatched in parallel
- All investigations completed concurrently
- All mathematical fixes integrated successfully
- Zero conflicts between agent changes
