# Dual-Space Jamba Flow (DS-JF) Engine

DS-JF is a sub-quadratic generative modeling framework optimized for Nvidia Blackwell architectures. It integrates Mamba-2D state-space models (SSMs) and sparse global attention with continuous flow matching (CFM) to produce high-fidelity images with 4-to-8 step trajectories under 100 ms latency.

## Architecture Highlights

1. **Jamba-2D Backbone:** Combines local 16x16 dense self-attention blocks in FP8 and inter-block Mamba-2 SSM scans in SRAM/TMEM.
2. **Unified Dual-Head Encoder:** Integrates a Spatial Head ($\Phi_S$) with Residual Vector Quantization (RVQ) and a Semantic Head ($\Phi_{Sem}$) with CLIP alignment.
3. **Continuous Flow Matching:** Straight-line probability path mapping trained to predict velocity fields ($v_t$), solved via second-order predictor-corrector Heun solvers.
4. **Adversarial Distillation:** Few-step student generation guided by a Patch Discriminator and human-preference surrogate rewards (ImageReward, HPSv2).

## Repository Structure

```text
./
├── configs/                  # YAML configurations (hyperparameters, routing, quantization)
├── docs/                     # Architectural specs and phase documentation
├── data/                     # Dataloaders and cache preprocessing scripts
├── models/
│   ├── modules/              # Base blocks (Mamba2D, Sparse Attention, Router)
│   ├── backbones/            # Hybrid backbone, Dual-head Encoder & Decoder
│   └── flow/                 # Vector field logic and ODE Solvers
├── kernels/                  # Fused Triton/CUDA dequantization & execution kernels
├── training/
│   ├── trainers/             # CFM and Distillation training loops
│   ├── losses/               # Hinge PatchGAN and Preference Reward losses
│   └── optim/                # Cosine learning rate schedulers
├── evaluation/
│   ├── metrics/              # FID, ImageReward, HPSv2, DPG-Bench
│   └── human_eval/           # Blind A/B Elo rating matrix interface
├── scripts/                  # Launchers and linter utilities
├── tests/                    # pytest suite
├── pyproject.toml            # Setuptools definitions and CLIs
└── requirements.txt          # Python dependencies
```

## Setup & Testing

To install the project in editable mode with development dependencies:

```bash
pip install -e ".[all]"
```

To run linting and code formatting validation:

```bash
python scripts/lint.py
```

To run the unit tests suite:

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 pytest -q
```

## CLI Usage

- **Train base model:**
  ```bash
  ds-train --model_config configs/model_config.yaml --training_config configs/training_config.yaml
  ```
- **Few-step sample generator:**
  ```bash
  ds-sample --prompt "A sleek modern web UI" --checkpoint path/to/model.pt --output output.png
  ```
- **Prepare latent caches:**
  ```bash
  ds-prepare-latents --image_dir path/to/images --output_dir data/cache/latents
  ```
- **Validate training caches:**
  ```bash
  ds-cache-validate --cache_dir data/cache
  ```
