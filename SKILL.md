---
name: ds-jf-skills
description: "Use when developing, testing, caching, training, or sampling with the ds-jf (Dual-Space Jamba Flow) engine."
category: project-reference
risk: safe
source: community
date_added: "2026-06-06"
---

## Research Overview

This skill set aligns with the specifications detailed in [RESEARCH.md](file:///home/frosty/ds-mm/docs/RESEARCH.md) and [ROADMAP.md](file:///home/frosty/ds-mm/docs/ROADMAP.md), describing the hybrid generative architecture (Attention + SSM), Flow Matching, and Nvidia Blackwell optimizations. The project structure follows KISS principles, prioritizing model research and architecture over production.

# ds-jf Development Skills

A comprehensive developer manual and skill guide for the **ds-jf** (Dual-Space Jamba Flow) generation, distillation, and training stack.

---

## ⚡ Quick Decision Tree

### What do you need to do?

1. **Set Up the Environment / Verify Installation:**
   - Install dependencies: `uv pip install -e ".[all]"`
   - Verify environment and syntax: `python -m scripts.lint` or `ds-lint`
   - Run project validation suite: `bash scripts/check_project.sh`

2. **Prepare Dataset and Cache:**
   - Prepare text encodings (CLIP/T5): `ds-prepare-text-cache` (or `python -m data.prepare_text_cache`)
   - Prepare image latents (VAE): `ds-prepare-latents` (or `python -m data.prepare_latents`)
   - Validate cache integrity: `ds-cache-validate` (or `python -m data.validate_cache`)

3. **Train the Model:**
   - Run smoke dry-run: `ds-train --dry-run --set training.use=single_gpu_debug`
   - Run smoke training: `ds-train --set training.use=single_gpu_debug`
   - Use custom config: `ds-train --config configs/train.yaml`

4. **Inference & Sampling:**
   - Text-to-Image: `ds-sample --ckpt <path> --prompt "..." --sampler flow_heun`
   - Image-to-Image: `ds-sample --ckpt <path> --task img2img --init-image <path> --strength 0.55`
   - Inpainting: `ds-sample --ckpt <path> --task inpaint --init-image <path> --mask <path>`

5. **Benchmarking & Evaluation:**
   - Run SOTA baseline and metrics: `ds-eval --config configs/eval.yaml` (or `python -m evaluation.metrics.eval_cli`)

---

## 📚 Component Index & Commands

| CLI Command / Script    | Path / Module                | Purpose                                                   |
| ----------------------- | ---------------------------- | --------------------------------------------------------- |
| `ds-train`              | `scripts/train.py`           | Main training & distillation loop entry point             |
| `ds-sample`             | `scripts/sample.py`          | Inference / generation entry point (Flow Matching)        |
| `ds-prepare-text-cache` | `data/prepare_text_cache.py` | Extracts and caches frozen CLIP/T5 text embeddings        |
| `ds-prepare-latents`    | `data/prepare_latents.py`    | Precomputes and caches VAE image latents                  |
| `ds-cache-validate`     | `data/validate_cache.py`     | Asserts latent/text cache alignment with dataset metadata |
| `ds-eval`               | `scripts/eval.py`            | Runs model benchmarking (ImageReward, HPSv2, DPG-Bench)   |
| `ds-lint`               | `scripts/lint.py`            | Project linter (compilation, hygiene check)               |
| `ds-config-resolve`     | `configs/`                   | Configuration directory containing YAML config schemas    |

---

## 🛠️ Developer Workflows

### 1. Verification & Formatting Loop

Always run this loop before committing any changes.
The project includes a validation script `scripts/check_project.sh` that checks for:

- Syntax errors (`py_compile`)
- Coding style & hygiene (no trailing whitespace, correct UTF-8, LF endings)
- Ruff lint errors (Ruff is the primary linter tool)
- Test suite pass rates (`pytest`)
- Dry-runs for training configs and sample CLIs
- Banned legacy keywords

**Command:**

```bash
bash scripts/check_project.sh
```

**Banned Legacy Terms Check:**
The project is strictly focused on **DS-JF Engine / Flow Matching**. Do not introduce legacy architectures or keywords:

- 🚫 `unet` / `U-Net`
- 🚫 `DDPM` / `DDIM` / `DPM`
- 🚫 `BPE`
- 🚫 `v_prediction`
- 🚫 `min_snr`

### 2. Cache Preparation

Training requires pre-cached text embeddings and image latents for high performance.

**Step 1: Text Cache**

```bash
python -m data.prepare_text_cache --config configs/train.yaml
```

**Step 2: Latents Cache**

```bash
python -m data.prepare_latents --config configs/train.yaml
```

**Step 3: Validate**

```bash
python -m data.validate_cache --config configs/train.yaml
```

---

## 📝 Coding Standards

1. **Style**: Follow the Google Python Style Guide.
2. **Type Hints**: Mandatory for all new or modified functions/classes.
3. **Config**: Nested configurations using YAML or KDL. Flat configurations are prohibited.
4. **Exceptions**: Do not use empty `except:` blocks. Raise specific exceptions (e.g. `ValueError`, `RuntimeError`).
5. **Linting**:
   ```bash
   # Automatically fix formatting and safe lint errors
   ruff check --fix .
   ruff format .
   python -m scripts.lint --fix
   ```

---

## 🔗 Related Documentation

- Technical Specification: [RESEARCH.md](file:///home/frosty/ds-mm/docs/RESEARCH.md)
- Development Roadmap: [ROADMAP.md](file:///home/frosty/ds-mm/docs/ROADMAP.md)
- Phase 1 Specification (SSM + Attention): [P1.md](file:///home/frosty/ds-mm/docs/P1.md)
- Phase 2 Specification (Flow Matching & Distillation): [P2.md](file:///home/frosty/ds-mm/docs/P2.md)
- Phase 3 Specification (Blackwell Optimization): [P3.md](file:///home/frosty/ds-mm/docs/P3.md)
- Phase 4 Specification (Benchmarking & Evaluation): [P4.md](file:///home/frosty/ds-mm/docs/P4.md)
- Detailed Dataset Specs: [dataset.md](file:///home/frosty/ds-mm/docs/dataset.md) (Note: Currently not present in the workspace)
- Training Details: [training.md](file:///home/frosty/ds-mm/docs/training.md) (Note: Currently not present in the workspace)
- Troubleshooting Guide: [troubleshooting.md](file:///home/frosty/ds-mm/docs/troubleshooting.md) (Note: Currently not present in the workspace)
