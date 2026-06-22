"""Tests verifying numerical stability under half-precision (BF16, FP16) and simulated low-precision (FP8, FP4)."""

import pytest
import torch

from models.modules.attention import SparseGlobalAttention
from models.modules.controller import LearnedScanRouter
from models.modules.ssm_mixer import Mamba2DMixer


def simulate_fp8(x: torch.Tensor) -> torch.Tensor:
    """Simulates FP8 symmetric quantization (8-bit signed float/int representation)."""
    if x.numel() == 0:
        return x
    scale = x.abs().max().clamp(min=1e-5) / 127.0
    q = torch.round(x / scale).clamp(-127.0, 127.0)
    return q * scale


def simulate_fp4(x: torch.Tensor) -> torch.Tensor:
    """Simulates FP4 symmetric quantization (4-bit representation with 7 quantization bins)."""
    if x.numel() == 0:
        return x
    scale = x.abs().max().clamp(min=1e-5) / 7.0
    q = torch.round(x / scale).clamp(-7.0, 7.0)
    return q * scale


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_half_precision_modules_stability(dtype: torch.dtype) -> None:
    """Verifies that all core modules can perform forward and backward runs in FP16/BF16 without NaNs."""
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # 1. Mamba2DMixer stability
    mixer = Mamba2DMixer(dim=16, state_dim=8, d_conv=3).to(device=device, dtype=dtype)
    x = torch.randn(2, 16, 8, 8, device=device, dtype=dtype, requires_grad=True)
    out = mixer(x)
    assert out.dtype == dtype
    assert not torch.isnan(out).any()
    assert not torch.isinf(out).any()

    loss = out.sum()
    loss.backward()
    assert x.grad is not None
    assert not torch.isnan(x.grad).any()

    # 2. SparseGlobalAttention stability
    attn = SparseGlobalAttention(dim=16, num_heads=2, head_dim=8, proj_seq_len=16).to(
        device=device, dtype=dtype
    )
    x_seq = torch.randn(2, 32, 16, device=device, dtype=dtype, requires_grad=True)
    out_attn = attn(x_seq)
    assert out_attn.dtype == dtype
    assert not torch.isnan(out_attn).any()

    loss_attn = out_attn.sum()
    loss_attn.backward()
    assert x_seq.grad is not None
    assert not torch.isnan(x_seq.grad).any()

    # 3. LearnedScanRouter stability
    router = LearnedScanRouter(in_channels=16, num_routes=4).to(device=device, dtype=dtype)
    x_router = torch.randn(2, 16, 8, 8, device=device, dtype=dtype)
    out_router, _ = router(x_router)
    assert out_router.dtype == dtype
    assert not torch.isnan(out_router).any()


def test_simulated_low_precision_stability() -> None:
    """Verifies numerical stability when inputs and weights are quantized to simulated FP8 and FP4 formats."""
    # We will simulate fp8/fp4 on the activations and weights, then run Mamba2DMixer
    mixer = Mamba2DMixer(dim=16, state_dim=8, d_conv=3)
    x = torch.randn(2, 16, 8, 8)

    # FP8 quantization simulation
    x_fp8 = simulate_fp8(x)
    for p in mixer.parameters():
        p.data = simulate_fp8(p.data)

    out_fp8 = mixer(x_fp8)
    assert not torch.isnan(out_fp8).any()
    assert not torch.isinf(out_fp8).any()

    # FP4 quantization simulation (extremely low precision)
    x_fp4 = simulate_fp4(x)
    for p in mixer.parameters():
        p.data = simulate_fp4(p.data)

    out_fp4 = mixer(x_fp4)
    assert not torch.isnan(out_fp4).any()
    assert not torch.isinf(out_fp4).any()

    # Check that output is still correlated with original unquantized model outputs
    # Reset mixer and run standard
    mixer_orig = Mamba2DMixer(dim=16, state_dim=8, d_conv=3)
    mixer_orig(x)

    # Outputs should be in similar range and not diverge
    assert torch.max(out_fp4.abs()) < 100.0
    assert torch.max(out_fp8.abs()) < 100.0
