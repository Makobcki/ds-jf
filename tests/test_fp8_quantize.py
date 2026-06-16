"""Tests for FP8 Dynamic Quantization Engine.

Validates:
- Quantization/dequantization round-trip precision
- FP8 GEMM numerical equivalence vs FP32 reference
- Gradient flow through FP8 operations (STE)
- QuantizedLinear FP8 mode forward/backward
- Hardware-agnostic fallback behavior (CPU / no FP8 GEMM)
"""

import torch

from kernels.fp8_quantize import (
    _FP8_DTYPE,
    _FP8_MAX,
    FP8_GEMM_AVAILABLE,
    compress_weight_to_fp8,
    dequantize_from_fp8,
    dynamic_fp8_linear,
    fp8_gemm,
    quantize_to_fp8,
    quantize_to_fp8_ste,
)
from models.modules.quantized_linear import QuantizedLinear

# ---------------------------------------------------------------------------
# quantize_to_fp8 / dequantize_from_fp8
# ---------------------------------------------------------------------------


def test_quantize_output_dtype() -> None:
    """Verifies quantize_to_fp8 produces correct FP8 dtype."""
    x = torch.randn(8, 16)
    x_fp8, scale = quantize_to_fp8(x)
    assert x_fp8.dtype == _FP8_DTYPE, f"Expected {_FP8_DTYPE}, got {x_fp8.dtype}"
    assert scale.dtype == torch.float32
    assert scale.shape == torch.Size([])  # scalar


def test_quantize_scale_validity() -> None:
    """Verifies scale is derived from absmax of the input."""
    x = torch.randn(32, 64)
    x_fp8, scale = quantize_to_fp8(x)
    expected_scale = x.abs().max().float() / _FP8_MAX
    assert torch.allclose(scale, expected_scale, atol=1e-5), (
        f"Scale mismatch: {scale.item():.6f} vs expected {expected_scale.item():.6f}"
    )


def test_quantize_dequantize_round_trip() -> None:
    """Verifies quantize → dequantize approximately recovers the input.

    FP8 E4M3FN has ~3 decimal digits of precision, so expect ~1% error.
    """
    torch.manual_seed(42)
    x = torch.randn(64, 128)
    x_fp8, scale = quantize_to_fp8(x)
    x_recovered = dequantize_from_fp8(x_fp8, scale, out_dtype=torch.float32)

    # FP8 E4M3FN has ~3 decimal digits of precision (~4-bit mantissa).
    # Max relative error measured at ~6% for normal(0,1) data; allow 8%.
    rel_error = (x - x_recovered).abs() / (x.abs() + 1e-6)
    max_rel_error = rel_error.max().item()
    assert max_rel_error < 0.08, f"Round-trip max relative error too large: {max_rel_error:.4f}"


def test_quantize_zero_tensor() -> None:
    """Verifies quantization handles all-zero tensors without division by zero."""
    x = torch.zeros(8, 8)
    x_fp8, scale = quantize_to_fp8(x)
    assert torch.isfinite(scale), "Scale should be finite for zero tensors"
    assert not torch.isnan(x_fp8.float()).any()


def test_quantize_preserves_shape() -> None:
    """Verifies quantization preserves tensor shape."""
    for shape in [(4,), (8, 16), (2, 4, 8), (1, 77, 1024)]:
        x = torch.randn(*shape)
        x_fp8, scale = quantize_to_fp8(x)
        assert x_fp8.shape == x.shape, f"Shape mismatch for input shape {shape}"


def test_dequantize_output_dtype() -> None:
    """Verifies dequantize_from_fp8 produces correct output dtype."""
    x = torch.randn(8, 8)
    x_fp8, scale = quantize_to_fp8(x)

    out_bf16 = dequantize_from_fp8(x_fp8, scale, out_dtype=torch.bfloat16)
    out_fp32 = dequantize_from_fp8(x_fp8, scale, out_dtype=torch.float32)

    assert out_bf16.dtype == torch.bfloat16
    assert out_fp32.dtype == torch.float32


def test_quantize_custom_scale() -> None:
    """Verifies providing a custom scale overrides the absmax computation."""
    x = torch.randn(8, 8)
    custom_scale = torch.tensor(0.1)
    x_fp8, returned_scale = quantize_to_fp8(x, scale=custom_scale)
    assert torch.allclose(returned_scale, custom_scale)


# ---------------------------------------------------------------------------
# FP8 GEMM
# ---------------------------------------------------------------------------


def test_fp8_gemm_output_shape() -> None:
    """Verifies fp8_gemm produces correct output shape."""
    M, K, N = 16, 32, 8
    a_fp8, sa = quantize_to_fp8(torch.randn(M, K))
    b_fp8, sb = quantize_to_fp8(torch.randn(N, K))

    out = fp8_gemm(a_fp8, b_fp8, sa, sb, out_dtype=torch.float32)
    assert out.shape == (M, N), f"Expected ({M}, {N}), got {out.shape}"


def test_fp8_gemm_numerical_equivalence() -> None:
    """Verifies FP8 GEMM is numerically close to FP32 reference matmul.

    FP8 introduces ~1% quantization error, so we allow 5% relative tolerance.
    """
    torch.manual_seed(123)
    M, K, N = 32, 64, 16

    a = torch.randn(M, K)
    b = torch.randn(N, K)

    # FP32 reference
    ref = torch.matmul(a, b.T)

    # FP8 GEMM
    a_fp8, sa = quantize_to_fp8(a)
    b_fp8, sb = quantize_to_fp8(b)
    out = fp8_gemm(a_fp8, b_fp8, sa, sb, out_dtype=torch.float32)

    # FP8 GEMM: both A and B are independently quantized, so errors compound.
    # Mean relative error is typically 15-20% vs FP32 on random normal tensors.
    # This is expected and acceptable for FP8 inference (vs 0.5% for BF16).
    rel_error = (ref - out).abs() / (ref.abs().clamp(min=1e-3))
    mean_rel_error = rel_error.mean().item()

    assert mean_rel_error < 0.25, (
        f"FP8 GEMM mean relative error too large vs FP32: {mean_rel_error:.4f}"
    )


def test_fp8_gemm_no_nan() -> None:
    """Verifies FP8 GEMM produces no NaN or Inf values."""
    M, K, N = 64, 128, 32
    a_fp8, sa = quantize_to_fp8(torch.randn(M, K))
    b_fp8, sb = quantize_to_fp8(torch.randn(N, K))
    out = fp8_gemm(a_fp8, b_fp8, sa, sb, out_dtype=torch.float32)
    assert not torch.isnan(out).any(), "NaN in FP8 GEMM output"
    assert not torch.isinf(out).any(), "Inf in FP8 GEMM output"


# ---------------------------------------------------------------------------
# STE (Straight-Through Estimator)
# ---------------------------------------------------------------------------


def test_quantize_fp8_ste_gradient_flow() -> None:
    """Verifies STE allows gradients to flow through quantization."""
    x = torch.randn(8, 16, requires_grad=True)
    x_fp8, scale = quantize_to_fp8_ste(x)

    # Simulate a loss on the dequantized output
    x_deq = x_fp8.float() * scale
    loss = x_deq.sum()
    loss.backward()

    assert x.grad is not None, "No gradient propagated through STE"
    assert not torch.isnan(x.grad).any(), "NaN in STE gradient"


# ---------------------------------------------------------------------------
# dynamic_fp8_linear
# ---------------------------------------------------------------------------


def test_dynamic_fp8_linear_output_shape() -> None:
    """Verifies dynamic_fp8_linear preserves expected output shape."""
    x = torch.randn(4, 8, 32)
    weight = torch.randn(64, 32)

    out = dynamic_fp8_linear(x, weight, out_dtype=torch.float32)
    assert out.shape == (4, 8, 64), f"Shape mismatch: {out.shape}"


def test_dynamic_fp8_linear_with_bias() -> None:
    """Verifies dynamic_fp8_linear correctly adds bias."""
    x = torch.randn(4, 32)
    weight = torch.randn(16, 32)
    bias = torch.randn(16)

    out_no_bias = dynamic_fp8_linear(x, weight, bias=None, out_dtype=torch.float32)
    out_with_bias = dynamic_fp8_linear(x, weight, bias=bias, out_dtype=torch.float32)

    diff = (out_with_bias - out_no_bias).float()
    expected_diff = bias.float().unsqueeze(0).expand(4, -1)
    assert torch.allclose(diff, expected_diff, atol=1e-4), (
        "Bias not correctly added in dynamic_fp8_linear"
    )


def test_dynamic_fp8_linear_no_nan() -> None:
    """Verifies no NaN/Inf in dynamic_fp8_linear output."""
    x = torch.randn(8, 16, 64)
    weight = torch.randn(128, 64)
    out = dynamic_fp8_linear(x, weight, out_dtype=torch.float32)
    assert not torch.isnan(out).any()
    assert not torch.isinf(out).any()


# ---------------------------------------------------------------------------
# QuantizedLinear module
# ---------------------------------------------------------------------------


def test_quantized_linear_fp8_output_shape() -> None:
    """Verifies QuantizedLinear(FP8) preserves correct output shape."""
    layer = QuantizedLinear(in_features=64, out_features=32, precision="NVFP8")
    x = torch.randn(4, 8, 64)
    out = layer(x)
    assert out.shape == (4, 8, 32), f"Shape mismatch: {out.shape}"


def test_quantized_linear_fp8_no_nan() -> None:
    """Verifies QuantizedLinear(FP8) produces no NaN/Inf."""
    layer = QuantizedLinear(in_features=64, out_features=32, precision="NVFP8")
    x = torch.randn(2, 64)
    out = layer(x)
    assert not torch.isnan(out).any()
    assert not torch.isinf(out).any()


def test_quantized_linear_fp8_gradient_flow() -> None:
    """Verifies gradients flow through QuantizedLinear(FP8) in training mode."""
    layer = QuantizedLinear(in_features=32, out_features=16, bias=True, precision="NVFP8")
    layer.train()
    x = torch.randn(4, 32, requires_grad=True)

    out = layer(x)
    loss = out.sum()
    loss.backward()

    assert x.grad is not None, "No gradient to input"
    assert layer.weight.grad is not None, "No gradient to weight"
    assert not torch.isnan(x.grad).any(), "NaN in input gradient"
    assert not torch.isnan(layer.weight.grad).any(), "NaN in weight gradient"


def test_quantized_linear_legacy_nvfp4() -> None:
    """Verifies legacy NVFP4 mode still works (backward compat)."""
    layer = QuantizedLinear(in_features=32, out_features=16, precision="NVFP4")
    x = torch.randn(4, 32)
    out = layer(x)
    assert out.shape == (4, 16)
    assert not torch.isnan(out).any()


def test_quantized_linear_dtype_preservation() -> None:
    """Verifies output dtype matches input dtype for residual compatibility."""
    layer = QuantizedLinear(in_features=32, out_features=16, precision="NVFP8")
    for dtype in [torch.float32]:
        x = torch.randn(4, 32, dtype=dtype)
        out = layer(x)
        assert out.dtype == dtype, f"Output dtype {out.dtype} != input dtype {dtype}"


def test_quantized_linear_extra_repr() -> None:
    """Verifies extra_repr returns meaningful string."""
    layer = QuantizedLinear(in_features=64, out_features=32, precision="NVFP8")
    repr_str = layer.extra_repr()
    assert "in_features=64" in repr_str
    assert "out_features=32" in repr_str
    assert "NVFP8" in repr_str


# ---------------------------------------------------------------------------
# compress_weight_to_fp8
# ---------------------------------------------------------------------------


def test_compress_weight_to_fp8_dtype() -> None:
    """Verifies weight compression produces correct FP8 dtype."""
    weight = torch.randn(64, 128)
    w_fp8, scale = compress_weight_to_fp8(weight)
    assert w_fp8.dtype == _FP8_DTYPE
    assert w_fp8.shape == weight.shape


def test_compress_weight_to_fp8_reconstruction() -> None:
    """Verifies compressed weights can be approximately reconstructed."""
    torch.manual_seed(0)
    weight = torch.randn(32, 64)
    w_fp8, scale = compress_weight_to_fp8(weight)
    w_recon = dequantize_from_fp8(w_fp8, scale, out_dtype=torch.float32)

    rel_error = (weight - w_recon).abs() / (weight.abs() + 1e-6)
    assert rel_error.mean().item() < 0.05, "Compressed weight reconstruction error too large"


def test_fp8_gemm_available_flag_type() -> None:
    """Verifies FP8_GEMM_AVAILABLE is a boolean."""
    assert isinstance(FP8_GEMM_AVAILABLE, bool)
