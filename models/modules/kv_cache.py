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

    def __init__(self, precision: str = "BF16", max_seq_len: int = 8192) -> None:
        """Initializes the KV Cache.

        Args:
            precision: The precision to store the cache in.
                Supports "MXFP8", "FP8", "BF16", "FP16", "FP32".
            max_seq_len: Maximum sequence length to pre-allocate.
        """
        self.precision = precision.upper()
        self.use_fp8 = self.precision in ("MXFP8", "NVFP8", "FP8")
        self.max_seq_len = max_seq_len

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

        self.current_seq_len = 0

    def update(self, k_new: torch.Tensor, v_new: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Updates the cache with new K and V tensors and returns the full history.

        Args:
            k_new: New key tensor of shape (B, h, N_new, d)
            v_new: New value tensor of shape (B, h, N_new, d)

        Returns:
            Tuple of (K_full, V_full) in the original dtype of k_new.
        """
        batch_size, num_heads, seq_len_new, head_dim = k_new.shape
        dtype = k_new.dtype
        device = k_new.device

        start = self.current_seq_len
        end = start + seq_len_new

        if end > self.max_seq_len:
            raise ValueError(f"KV cache max_seq_len {self.max_seq_len} exceeded.")

        if self.k is None or self.v is None:
            alloc_dtype = torch.float8_e4m3fn if self.use_fp8 else dtype
            self.k = torch.empty(
                (batch_size, num_heads, self.max_seq_len, head_dim),
                dtype=alloc_dtype,
                device=device,
            )
            self.v = torch.empty(
                (batch_size, num_heads, self.max_seq_len, head_dim),
                dtype=alloc_dtype,
                device=device,
            )
            if self.use_fp8:
                self.k_scale = torch.empty(
                    (batch_size, num_heads, self.max_seq_len, 1), dtype=torch.float32, device=device
                )
                self.v_scale = torch.empty(
                    (batch_size, num_heads, self.max_seq_len, 1), dtype=torch.float32, device=device
                )

        # Compress new chunks
        k_new_comp, k_new_scale = self._compress(k_new)
        v_new_comp, v_new_scale = self._compress(v_new)

        # Insert chunks
        assert self.k is not None and self.v is not None
        self.k[..., start:end, :] = k_new_comp
        self.v[..., start:end, :] = v_new_comp

        if self.use_fp8:
            # We assume scale is a scalar from _compress, so we broadcast it to the chunk
            assert self.k_scale is not None and self.v_scale is not None
            assert k_new_scale is not None and v_new_scale is not None
            self.k_scale[..., start:end, :] = k_new_scale
            self.v_scale[..., start:end, :] = v_new_scale

        self.current_seq_len = end

        # Decompress up to current seq len to return
        k_full_comp = self.k[..., :end, :]
        v_full_comp = self.v[..., :end, :]

        if self.use_fp8:
            assert self.k_scale is not None and self.v_scale is not None
            k_full_scale = self.k_scale[..., :end, :]
            v_full_scale = self.v_scale[..., :end, :]
        else:
            k_full_scale = None
            v_full_scale = None

        k_full = self._decompress(k_full_comp, k_full_scale, dtype)
        v_full = self._decompress(v_full_comp, v_full_scale, dtype)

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
        self.current_seq_len = 0
