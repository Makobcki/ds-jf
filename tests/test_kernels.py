"""Unit tests for GPU kernel fusions and operations (fused dequantization, AdaLN-Zero)."""

import torch

from kernels.fused_ops import fused_adaln_zero_mamba_first_layer


def test_fused_adaln_zero() -> None:
    """Tests the custom fused AdaLN-Zero + first layer operations."""
    batch_size = 2
    seq_len = 256
    dim = 64

    x = torch.randn(batch_size, seq_len, dim)
    scale = torch.randn(batch_size, seq_len, dim)
    shift = torch.randn(batch_size, seq_len, dim)
    gate = torch.randn(batch_size, seq_len, dim)

    out = fused_adaln_zero_mamba_first_layer(x, scale, shift, gate)

    assert out.shape == x.shape, f"Expected shape {x.shape}, got {out.shape}"
    assert not torch.isnan(out).any(), "NaN detected in fused adaln output"


def test_fused_dequant_gemm() -> None:
    """Tests the custom fused dequantization + GEMM operation."""
    from kernels.fused_ops import fused_dequant_gemm

    m, n, k = 4, 8, 16
    activations = torch.randn(m, k)
    weights = torch.randn(n, k)
    scales = torch.randn(n, k)

    out = fused_dequant_gemm(weights, activations, scales)

    assert out.shape == (m, n), f"Expected shape {(m, n)}, got {out.shape}"
    assert not torch.isnan(out).any(), "NaN detected in fused dequant gemm output"
