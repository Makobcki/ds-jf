"""NVFP4 Quantization Engine.

This module provides tools for 4-bit weight packing and block-wise scaling.
Weights are compressed into packed uint8 representations (two 4-bit values per byte),
reducing memory footprints by 8x compared to FP32, while maintaining structural
fidelity via fine-grained group scales.
"""

from __future__ import annotations

import torch


def pack_to_nvfp4(weight: torch.Tensor, group_size: int = 128) -> tuple[torch.Tensor, torch.Tensor]:
    """Packs a float weight tensor into a 4-bit NVFP4 representation.

    Simulates NVFP4 by quantizing floats to signed 4-bit integers [-7, 7],
    shifting them to unsigned [1, 15], and packing two elements per `uint8` byte.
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

    # Compute scales: absmax per group / 7.0
    absmax = w_grouped.abs().amax(dim=-1, keepdim=True).clamp(min=1e-12)
    scales = absmax / 7.0

    # Quantize to [-7, 7]
    q_w = torch.clamp(torch.round(w_grouped / scales), -7, 7).to(torch.int8)

    # Shift to unsigned [1, 15] for easy packing
    q_w_u = (q_w + 8).to(torch.uint8)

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
    group_size: int = 128,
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
    val_0 = (packed_weight & 0x0F).to(torch.int8) - 8
    val_1 = ((packed_weight >> 4) & 0x0F).to(torch.int8) - 8

    # Interleave them back to (..., K)
    unpacked_int = torch.empty(
        *orig_shape_packed[:-1],
        orig_shape_packed[-1] * 2,
        dtype=torch.int8,
        device=packed_weight.device,
    )
    unpacked_int[..., 0::2] = val_0
    unpacked_int[..., 1::2] = val_1

    # Apply scales
    unpacked_float = unpacked_int.to(out_dtype)

    # Reshape to apply block-wise scaling
    K = unpacked_float.shape[-1]
    num_groups = K // group_size
    unpacked_grouped = unpacked_float.view(*orig_shape_packed[:-1], num_groups, group_size)
    scales_expanded = scales.unsqueeze(-1).to(out_dtype)

    unpacked_scaled = unpacked_grouped * scales_expanded

    return unpacked_scaled.view(*orig_shape_packed[:-1], K)
