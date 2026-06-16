"""Key-Value Cache module with MXFP8 compression support.

Provides stateful caching for attention mechanisms, enabling
autoregressive generation, CFG optimization, and temporal cross-attention.
Supports dynamic MXFP8 compression to halve memory footprint.
"""

from __future__ import annotations

import torch

try:
    from kernels.fp8_quantize import compress_weight_to_fp8, dequantize_from_fp8

    HAS_FP8 = True
except ImportError:
    HAS_FP8 = False


class KVCache:
    """Manages Key-Value states with optional MXFP8 compression."""

    def __init__(self, precision: str = "BF16") -> None:
        """Initializes the KV Cache.

        Args:
            precision: The precision to store the cache in.
                Supports "MXFP8", "FP8", "BF16", "FP16", "FP32".
        """
        self.precision = precision.upper()
        self.use_fp8 = self.precision in ("MXFP8", "NVFP8", "FP8")

        if self.use_fp8 and not HAS_FP8:
            raise RuntimeError(
                f"Requested KV cache precision {self.precision}, but FP8 quantization "
                "engine is not available."
            )

        self.k: torch.Tensor | None = None
        self.v: torch.Tensor | None = None

        # Scales for FP8 decompression
        self.k_scale: torch.Tensor | None = None
        self.v_scale: torch.Tensor | None = None

    def update(self, k_new: torch.Tensor, v_new: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Updates the cache with new K and V tensors and returns the full concatenated history.

        Args:
            k_new: New key tensor of shape (B, h, N_new, d)
            v_new: New value tensor of shape (B, h, N_new, d)

        Returns:
            Tuple of (K_full, V_full) in the original dtype of k_new.
        """
        dtype = k_new.dtype

        # Decompress existing cache if present
        k_full = self._decompress(self.k, self.k_scale, dtype) if self.k is not None else None
        v_full = self._decompress(self.v, self.v_scale, dtype) if self.v is not None else None

        # Concatenate
        if k_full is not None and v_full is not None:
            k_full = torch.cat([k_full, k_new], dim=-2)
            v_full = torch.cat([v_full, v_new], dim=-2)
        else:
            k_full = k_new
            v_full = v_new

        # Compress and store
        self.k, self.k_scale = self._compress(k_full)
        self.v, self.v_scale = self._compress(v_full)

        return k_full, v_full

    def _compress(self, tensor: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Compresses a tensor to FP8 if enabled."""
        if not self.use_fp8:
            return tensor.clone(), None

        return compress_weight_to_fp8(tensor)

    def _decompress(
        self, tensor: torch.Tensor, scale: torch.Tensor | None, out_dtype: torch.dtype
    ) -> torch.Tensor:
        """Decompresses an FP8 tensor if enabled."""
        if not self.use_fp8:
            return tensor.to(out_dtype)

        assert scale is not None
        return dequantize_from_fp8(tensor, scale, out_dtype=out_dtype)

    def clear(self) -> None:
        """Clears the KV cache."""
        self.k = None
        self.v = None
        self.k_scale = None
        self.v_scale = None
