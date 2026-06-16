"""Tests for SOTA baseline wrappers."""

import torch

from evaluation.baselines import FluxBaseline, SDBaseline


def test_flux_baseline_mock() -> None:
    """Verifies Flux wrapper loads in mock mode and generates correctly shaped tensors."""
    baseline = FluxBaseline(
        "black-forest-labs/FLUX.1-schnell", device="cpu", torch_dtype=torch.float32
    )
    assert baseline.is_mock

    prompt = "A beautiful sunset"
    imgs = baseline.generate(prompt, num_inference_steps=2, height=64, width=64, seed=42)
    assert imgs.shape == (1, 3, 64, 64)
    assert isinstance(imgs, torch.Tensor)


def test_sd_baseline_mock() -> None:
    """Verifies SD wrapper loads in mock mode and generates correctly shaped tensors."""
    baseline = SDBaseline(
        "stabilityai/stable-diffusion-3.5-medium", device="cpu", torch_dtype=torch.float32
    )
    assert baseline.is_mock

    prompt = ["A high tech server room", "A cute cat"]
    imgs = baseline.generate(prompt, num_inference_steps=2, height=128, width=64, seed=10)
    assert imgs.shape == (2, 3, 128, 64)
    assert isinstance(imgs, torch.Tensor)
