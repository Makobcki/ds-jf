"""NVFP4 Quantization Engine.

This module provides tools for 4-bit weight packing and block-wise scaling.
Weights are compressed into packed uint8 representations (two 4-bit values per byte),
reducing memory footprints by 8x compared to FP32, while maintaining structural
fidelity via fine-grained group scales.
"""

from __future__ import annotations

import torch


def pack_to_nvfp4(weight: torch.Tensor, group_size: int = 32) -> tuple[torch.Tensor, torch.Tensor]:
    """Packs a float weight tensor into a 4-bit NVFP4 representation using E2M1 format.

    Simulates MX-FP4 by quantizing floats to E2M1 values {±0, ±0.5, ±1, ±1.5, ±2, ±3, ±4, ±6}.
    Scales are computed per block of `group_size` elements along the last dimension.

    Args:
        weight: Input float tensor of shape (..., K).
        group_size: Number of elements sharing a single scale. K must be divisible
            by group_size, and group_size must be even.

    Returns:
        Tuple of:
            - packed_weight: uint8 tensor of shape (..., K // 2).
            - scales: float16 tensor of shape (..., K // group_size).
    """
    K = weight.shape[-1]
    if K % group_size != 0:
        raise ValueError(
            f"Weight dimension K ({K}) must be divisible by group_size ({group_size})."
        )
    if group_size % 2 != 0:
        raise ValueError(f"group_size ({group_size}) must be even for packing.")

    orig_shape = weight.shape
    # Reshape to (..., num_groups, group_size)
    num_groups = K // group_size
    w_grouped = weight.view(*orig_shape[:-1], num_groups, group_size)

    # Compute scales: absmax per group / 6.0
    absmax = w_grouped.abs().amax(dim=-1, keepdim=True).clamp(min=1e-12)
    scales = absmax / 6.0

    w_scaled = w_grouped / scales

    # Quantize to E2M1
    e2m1_mags = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], device=weight.device)
    mags = w_scaled.abs()
    diffs = torch.abs(mags.unsqueeze(-1) - e2m1_mags)
    mag_indices = diffs.argmin(dim=-1).to(torch.uint8)  # 0 to 7

    is_neg = (w_scaled < 0).to(torch.uint8)
    q_w_u = (is_neg << 3) | mag_indices

    # Flatten back to (..., K)
    q_w_u_flat = q_w_u.view(*orig_shape)

    # Pack two 4-bit elements into one byte:
    # lower 4 bits = even index, upper 4 bits = odd index
    q_w_u_0 = q_w_u_flat[..., 0::2]
    q_w_u_1 = q_w_u_flat[..., 1::2]

    packed = (q_w_u_0 | (q_w_u_1 << 4)).contiguous()

    return packed, scales.squeeze(-1).to(torch.float16)


def unpack_from_nvfp4(
    packed_weight: torch.Tensor,
    scales: torch.Tensor,
    group_size: int = 32,
    out_dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """Unpacks a 4-bit NVFP4 representation back into floating point.

    This is the PyTorch equivalent of the Triton kernel's decompression logic,
    used for CPU fallback or validation.

    Args:
        packed_weight: uint8 tensor of shape (..., K // 2).
        scales: float16 tensor of shape (..., K // group_size).
        group_size: Number of elements sharing a single scale.
        out_dtype: Target precision for the unpacked tensor.

    Returns:
        Unpacked float tensor of shape (..., K).
    """
    orig_shape_packed = packed_weight.shape

    # Extract lower and upper 4 bits
    val_0 = (packed_weight & 0x0F).to(torch.uint8)
    val_1 = ((packed_weight >> 4) & 0x0F).to(torch.uint8)

    # Interleave them back to (..., K)
    unpacked_uint = torch.empty(
        *orig_shape_packed[:-1],
        orig_shape_packed[-1] * 2,
        dtype=torch.uint8,
        device=packed_weight.device,
    )
    unpacked_uint[..., 0::2] = val_0
    unpacked_uint[..., 1::2] = val_1

    # Map indices to float values
    e2m1_values = torch.tensor(
        [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
        dtype=out_dtype,
        device=packed_weight.device,
    )
    unpacked_float = e2m1_values[unpacked_uint.long()]

    # Reshape to apply block-wise scaling
    K = unpacked_float.shape[-1]
    num_groups = K // group_size
    unpacked_grouped = unpacked_float.view(*orig_shape_packed[:-1], num_groups, group_size)
    scales_expanded = scales.unsqueeze(-1).to(out_dtype)

    unpacked_scaled = unpacked_grouped * scales_expanded

    return unpacked_scaled.view(*orig_shape_packed[:-1], K)
