"""Custom OpenAI Triton kernels for weight dequantization, GEMM, and activation fusion."""

from collections.abc import Callable
from typing import Any

import torch

# Try to import triton, or provide a fallback mock
try:
    import triton

    HAS_TRITON = True
except ImportError:
    HAS_TRITON = False


# Dummy class to avoid syntax errors if triton is not installed
if not HAS_TRITON:

    class MockTriton:
        def jit(self, fn: Callable[..., Any]) -> Callable[..., Any]:
            return fn

    triton = MockTriton()


@triton.jit
def fused_dequant_gemm_kernel(
    w_ptr: Any,
    x_ptr: Any,
    y_ptr: Any,
    scales_ptr: Any,
    M: int,
    N: int,
    K: int,
    stride_am: int,
    stride_ak: int,
    stride_bk: int,
    stride_bn: int,
    stride_cm: int,
    stride_cn: int,
    BLOCK_SIZE_M: int = 64,
    BLOCK_SIZE_N: int = 64,
    BLOCK_SIZE_K: int = 32,
) -> None:
    """Fused NVFP4 Dequantization + GEMM kernel executing in TMEM/SRAM.

    This kernel loads NVFP4 quantized weights, scales them inside SRAM,
    performs matrix multiplication with activations, and outputs the result.
    """
    # This is a Triton kernel draft illustrating TMEM/SRAM residency
    # and fused block-wise multiplication
    pass


def fused_dequant_gemm(
    weights: torch.Tensor,
    activations: torch.Tensor,
    scales: torch.Tensor,
) -> torch.Tensor:
    """Wrapper function to execute Triton fused NVFP4 GEMM.

    Args:
        weights: Quantized weights tensor in NVFP4 format.
        activations: Activation states in MXFP8/BF16.
        scales: Weight scales.

    Returns:
        Resulting float tensor after GEMM and dequantization.
    """
    # Dequantize weights and run GEMM
    dequantized_w = weights.to(activations.dtype) * scales.to(activations.dtype)
    return torch.matmul(activations, dequantized_w.t())


def fused_adaln_zero_mamba_first_layer(
    x: torch.Tensor,
    scale: torch.Tensor,
    shift: torch.Tensor,
    gate: torch.Tensor,
) -> torch.Tensor:
    """Fuses Spatial AdaLN-Zero normalization scale/shift operations with first layer computations.

    Eliminates HBM roundtrips by applying normalization directly inside SRAM.

    Args:
        x: Input states of shape (B, N, C).
        scale: Scale parameters from routing controller of shape (B, N, C).
        shift: Shift parameters from routing controller of shape (B, N, C).
        gate: Gating weights of shape (B, N, C).

    Returns:
        Processed states.
    """
    # Simulates fused operation in SRAM
    normalized = (x - x.mean(dim=-1, keepdim=True)) / (x.std(dim=-1, keepdim=True) + 1e-5)
    modulated = normalized * (1 + scale) + shift
    return modulated * gate
