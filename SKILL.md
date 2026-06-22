---
name: ds-jf-master-index
description: "Master directory of ds-jf workflows, CLI commands, and specialized agent skills."
category: project-reference
risk: safe
---

# ds-jf Master Skill Index

This project uses a rigorous, methodical approach to Deep Learning development. You have access to a specialized suite of skills in the `.agents/skills/` directory.

## 🧭 Which Skill Should I Use?

Do not rely on generic software engineering heuristics. When assigned a task, identify its nature and immediately read the corresponding skill file:

| Task Type                      | Target Skill Directory to Read                   | Purpose                                                                                               |
| :----------------------------- | :----------------------------------------------- | :---------------------------------------------------------------------------------------------------- |
| **Bugs, OOMs, Loss Plateaus**  | `.agents/skills/systematic-debugging/`           | Teaches Empirical Math Verification, `git log` regression analysis, and tensor shape tracking.        |
| **New Math, Kernels, Layers**  | `.agents/skills/test-driven-development/`        | Enforces writing naive PyTorch reference tests to prove mathematical equivalence before optimization. |
| **Large Features & Epics**     | `.agents/skills/subagent-driven-development/`    | Explains how to dispatch specialized personas (e.g., _Flow Matching Architect_, _Triton Engineer_).   |
| **Multi-step Architecture**    | `.agents/skills/writing-plans/`                  | Framework for documenting changes before coding to avoid breaking public APIs.                        |
| **Refactoring & PR Readiness** | `.agents/skills/verification-before-completion/` | Final checklist ensuring `check_project.sh` passes and no VRAM leaks exist.                           |

## 🚀 ds-jf CLI Cheat Sheet

Use `uv run <command>` for all environment interactions.

| Action                   | Command                                             | Target / Purpose                                  |
| :----------------------- | :-------------------------------------------------- | :------------------------------------------------ |
| **Validate Project**     | `bash scripts/check_project.sh`                     | Runs py_compile, ruff, pytest, and dry-runs.      |
| **Run Linter/Formatter** | `uv run ruff check --fix . && uv run ruff format .` | Enforces Google Python Style Guide.               |
| **Run Unit Tests**       | `uv run pytest -q tests/`                           | Validates layer shapes and kernel equivalence.    |
| **Prepare Text Cache**   | `uv run ds-prepare-text-cache`                      | Caches frozen CLIP/T5 text embeddings.            |
| **Prepare Latents**      | `uv run ds-prepare-latents`                         | Precomputes VAE image latents.                    |
| **Train (Smoke Test)**   | `uv run ds-train --dry-run`                         | Verifies training loop without burning GPU hours. |
| **Sample (Inference)**   | `uv run ds-sample`                                  | Flow Matching generation entry point.             |

## ⚠️ Critical Reminder: Mathematical Constraints

- Target Velocity: $u_t = x_1 - x_0$
- Do NOT use `Min-SNR-gamma` or `DDPM` logic. This is a Rectified Flow architecture.
