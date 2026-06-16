"""Tests for NVFP4 Packing and Dequantization Engine."""

import torch

from kernels.fused_ops import fused_dequant_gemm
from kernels.nvfp4_quantize import pack_to_nvfp4, unpack_from_nvfp4
from models.modules.quantized_linear import QuantizedLinear


def test_nvfp4_pack_unpack_equivalence():
    """Verifies that pack -> unpack preserves structure and scale within 4-bit error margin."""
    N, K = 32, 256
    group_size = 128

    # Original float weights
    weight_fp32 = torch.randn(N, K)

    # Pack
    packed_weight, scales = pack_to_nvfp4(weight_fp32, group_size=group_size)

    # Memory size check
    # packed_weight should be shape (N, K // 2), uint8
    assert packed_weight.dtype == torch.uint8
    assert packed_weight.shape == (N, K // 2)

    # Scales should be (N, K // group_size), float16
    assert scales.dtype == torch.float16
    assert scales.shape == (N, K // group_size)

    # Unpack
    unpacked_weight = unpack_from_nvfp4(
        packed_weight, scales, group_size=group_size, out_dtype=torch.float32
    )

    assert unpacked_weight.shape == (N, K)

    # Numerical error should be bounded by the quantization step size
    # Max error per group is roughly scale / 2
    # So max error < absmax / 14
    error = torch.abs(weight_fp32 - unpacked_weight)

    # Check that error is reasonable (SNR should be ok for 4-bit)
    # The quantization noise for 4-bit is relatively high but we just need
    # to ensure it's not totally broken
    relative_error = error.mean() / weight_fp32.abs().mean()
    assert relative_error < 0.25, f"High quantization error: {relative_error:.4f}"


def test_quantized_linear_nvfp4_memory():
    """Verifies QuantizedLinear in NVFP4 mode uses 4-bit memory representation."""
    in_features, out_features = 512, 512
    layer = QuantizedLinear(in_features, out_features, bias=False, precision="NVFP4")

    # weight_packed should have size out_features * (in_features // 2)
    expected_packed_bytes = out_features * (in_features // 2)
    assert (
        layer.weight_packed.nelement() * layer.weight_packed.element_size() == expected_packed_bytes
    )

    # scales should have size out_features * (in_features // group_size) * 2 bytes
    expected_scales_bytes = out_features * (in_features // layer.group_size) * 2
    assert layer.scales.nelement() * layer.scales.element_size() == expected_scales_bytes

    # Total memory should be approx 0.5 bytes per element
    total_bytes = expected_packed_bytes + expected_scales_bytes
    float16_bytes = out_features * in_features * 2
    compression_ratio = float16_bytes / total_bytes

    # Ratio should be close to 4 (from 16-bit to 4-bit), roughly ~3.2 because of scales overhead with group_size=16
    assert compression_ratio > 3.0


def test_fused_dequant_gemm_fallback():
    """Verifies fused_dequant_gemm fallback works with packed uint8 weights."""
    M, K, N = 16, 256, 64
    group_size = 128

    x = torch.randn(M, K, dtype=torch.float16)
    w_fp32 = torch.randn(N, K)

    packed, scales = pack_to_nvfp4(w_fp32, group_size=group_size)

    out = fused_dequant_gemm(packed, x, scales, group_size=group_size)

    assert out.shape == (M, N)
    assert out.dtype == torch.float16


def test_quantized_linear_nvfp4_group_size_16():
    """Verifies that QuantizedLinear respects the default group_size=16 for OCP Microscaling."""
    in_features, out_features = 256, 256
    layer = QuantizedLinear(in_features, out_features, bias=False, precision="NVFP4")

    assert layer.group_size == 16, "Default group_size should be 16 for Microscaling"
    assert layer.scales.shape == (out_features, in_features // 16), "Scales shape mismatch"

    # Test overriding group_size
    layer_override = QuantizedLinear(
        in_features, out_features, bias=False, precision="NVFP4", group_size=32
    )
    assert layer_override.group_size == 32
    assert layer_override.scales.shape == (out_features, in_features // 32)
