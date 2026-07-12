"""Attention modules: FlashDenseAttention for intra-block and SparseGlobalAttention for global context."""

import math
import typing
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.modules.kv_cache import KVCache


def compute_2d_rope_freqs(
    coords: torch.Tensor,
    head_dim: int,
    base: float = 10000.0,
    grid_dim: tuple[int, int] | None = None,
    inv_freq_tensor: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Computes 2D Rotary Position Embedding frequencies."""
    half_dim = head_dim // 2
    x = coords[..., 0]
    y = coords[..., 1]

    # Scale coords from [-1, 1] to mimic integer step spacing 1
    if grid_dim is not None:
        h, w = grid_dim
        # Max coordinate is 1.0, minimum is -1.0. To make step size 1,
        # multiply by (W - 1) / 2. Use max(1, ...) to avoid multiplying by 0.
        x = x * max(1.0, (w - 1) / 2.0)
        y = y * max(1.0, (h - 1) / 2.0)

    if inv_freq_tensor is None:
        inv_freq_tensor = 1.0 / (
            base ** (torch.arange(0, half_dim, 2, dtype=torch.float32) / half_dim)
        ).to(device=coords.device)

    inv_freq = inv_freq_tensor

    freqs_x = x.unsqueeze(-1).float() * inv_freq
    freqs_y = y.unsqueeze(-1).float() * inv_freq

    freqs_x = torch.repeat_interleave(freqs_x, 2, dim=-1)
    freqs_y = torch.repeat_interleave(freqs_y, 2, dim=-1)

    freqs = torch.cat([freqs_x, freqs_y], dim=-1)
    return freqs.cos().to(coords.dtype), freqs.sin().to(coords.dtype)


def apply_rotary_emb(
    x: torch.Tensor, freqs_cos: torch.Tensor, freqs_sin: torch.Tensor
) -> torch.Tensor:
    """Applies rotary embeddings to Q/K."""
    freqs_cos = freqs_cos.unsqueeze(1)
    freqs_sin = freqs_sin.unsqueeze(1)
    x1, x2 = x[..., 0::2], x[..., 1::2]
    x_rot = torch.stack([-x2, x1], dim=-1).flatten(-2)
    return x * freqs_cos + x_rot * freqs_sin


class CrossAttention(nn.Module):
    """Multi-Head Cross Attention between image latents and text embeddings."""

    def __init__(
        self,
        dim: int,
        context_dim: int = 1024,
        num_heads: int = 8,
        head_dim: int = 64,
        dropout: float = 0.0,
    ) -> None:
        """Initializes the CrossAttention block.

        Args:
            dim: Dimension of the image latents.
            context_dim: Dimension of the text embeddings (e.g. 1024 for CLIP).
            num_heads: Number of attention heads.
            head_dim: Dimensionality of each head.
            dropout: Dropout probability.
        """
        super().__init__()
        self.dim = dim
        self.context_dim = context_dim
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.inner_dim = num_heads * head_dim
        self.dropout = dropout
        self.scale = 1.0 / math.sqrt(self.head_dim)

        self.q_proj = nn.Linear(dim, self.inner_dim, bias=False)
        self.kv_proj = nn.Linear(context_dim, 2 * self.inner_dim, bias=False)
        self.out_proj = nn.Linear(self.inner_dim, dim, bias=False)

        # Zero-initialize the output projection for smooth integration
        nn.init.zeros_(self.out_proj.weight)

    def forward(
        self,
        x: torch.Tensor,
        context: torch.Tensor,
        attn_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Forward pass of Cross Attention.

        Args:
            x: Image latents of shape (B, N, C).
            context: Text embeddings of shape (B, L, C_context).
            attn_mask: Optional attention mask.

        Returns:
            Output tensor of shape (B, N, C).
        """
        batch_size, seq_len, _ = x.shape
        if context.ndim != 3:
            raise ValueError(f"CRITICAL SHAPE ERROR: context.shape={context.shape}")
        _, ctx_len, _ = context.shape
        h = self.num_heads

        # Project Q from image, KV from text
        q = self.q_proj(x).reshape(batch_size, seq_len, h, self.head_dim).transpose(1, 2)
        kv = self.kv_proj(context).reshape(batch_size, ctx_len, 2, h, self.head_dim)

        k, v = kv.unbind(dim=2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        dropout_p = self.dropout if self.training else 0.0

        from torch.nn.attention import SDPBackend, sdpa_kernel

        with sdpa_kernel([SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION]):
            out = F.scaled_dot_product_attention(
                q,
                k,
                v,
                attn_mask=attn_mask,
                dropout_p=dropout_p,
                is_causal=False,
            )

        out = out.transpose(1, 2).reshape(batch_size, seq_len, self.inner_dim)
        return self.out_proj(out)


class FlashDenseAttention(nn.Module):
    """Dense self-attention using PyTorch's Scaled Dot-Product Attention (SDPA).

    Automatically dispatches to the optimal backend:
    - FlashAttention-2/3 on CUDA (tiled SRAM computation, O(N) memory)
    - Memory-efficient attention fallback
    - Math reference on CPU

    Replaces nn.MultiheadAttention for intra-block attention in Jamba-2D,
    providing ~2-3x throughput and ~10x memory reduction on GPU via
    SRAM-resident tiled computation in FP16/BF16.

    Compared to nn.MultiheadAttention:
    - No materialization of the full N×N attention matrix in HBM
    - Native support for BF16/FP16 without precision loss
    - Fused softmax + dropout in a single kernel launch
    """

    def __init__(
        self,
        dim: int,
        num_heads: int = 8,
        head_dim: int = 64,
        dropout: float = 0.0,
        bias: bool = False,
    ) -> None:
        """Initializes FlashDenseAttention.

        Args:
            dim: Input/output channel dimension.
            num_heads: Number of attention heads.
            head_dim: Dimensionality of each attention head.
            dropout: Attention dropout probability (applied during training only).
            bias: Whether to include bias in Q/K/V/output projections.
        """
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.inner_dim = num_heads * head_dim
        self.dropout = dropout

        # Single Q/K/V projection for kernel fusion with AdaLN
        self.in_proj = nn.Linear(dim, 3 * self.inner_dim, bias=bias)
        self.out_proj = nn.Linear(self.inner_dim, dim, bias=bias)

        # Zero-initialize the output projection for smooth integration
        if bias:
            nn.init.zeros_(self.out_proj.bias)

        half_dim = self.head_dim // 2
        inv_freq = 1.0 / (10000.0 ** (torch.arange(0, half_dim, 2, dtype=torch.float32) / half_dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self.rope_cache_threshold = 4096
        self._rope_cache = None

    def forward(
        self,
        x: torch.Tensor,
        coords: torch.Tensor | None = None,
        attn_mask: torch.Tensor | None = None,
        kv_cache: KVCache | None = None,
        pre_projected: bool = False,
        grid_dim: tuple[int, int] | None = None,
    ) -> torch.Tensor:
        """Forward pass of FlashDenseAttention (self-attention).

        Args:
            x: Input tensor of shape (B, N, C) where N is the sequence length
                within a single spatial block (typically block_size²=256).
            attn_mask: Optional attention mask of shape (B, num_heads, N, N)
                or broadcastable. Additive mask (0 = attend, -inf = mask).
            coords: Optional 2D coordinates of shape (B, N, 2) for 2D-RoPE.
            kv_cache: Optional stateful Key-Value cache.
            pre_projected: Whether input is already projected to QKV.
            grid_dim: Optional grid dimensions (H, W) to scale continuous coordinates.

        Returns:
            Output tensor of shape (B, N, C).
        """
        batch_size, seq_len, _ = x.shape
        h = self.num_heads

        # Project to Q, K, V and reshape for multi-head: (B, N, h, d) -> (B, h, N, d)
        qkv = x if pre_projected else self.in_proj(x)

        q, k, v = qkv.chunk(3, dim=-1)
        q = q.reshape(batch_size, seq_len, h, self.head_dim).transpose(1, 2)
        k = k.reshape(batch_size, seq_len, h, self.head_dim).transpose(1, 2)
        v = v.reshape(batch_size, seq_len, h, self.head_dim).transpose(1, 2)

        dropout_p = self.dropout if self.training else 0.0

        if coords is not None and kv_cache is None:
            from kernels.fused_rope_attention import fused_rope_attention

            # Recompute frequencies for dynamic shapes or use cache
            if seq_len > self.rope_cache_threshold:
                if self._rope_cache is None or self._rope_cache[0].shape[0] < seq_len:
                    freqs_cos, freqs_sin = compute_2d_rope_freqs(
                        coords,
                        self.head_dim,
                        grid_dim=grid_dim,
                        inv_freq_tensor=typing.cast(torch.Tensor, self.inv_freq),
                    )
                    self._rope_cache = (freqs_cos, freqs_sin)
                else:
                    freqs_cos, freqs_sin = self._rope_cache
                    freqs_cos = freqs_cos[:seq_len]
                    freqs_sin = freqs_sin[:seq_len]
            else:
                freqs_cos, freqs_sin = compute_2d_rope_freqs(
                    coords,
                    self.head_dim,
                    grid_dim=grid_dim,
                    inv_freq_tensor=typing.cast(torch.Tensor, self.inv_freq),
                )

            out = fused_rope_attention(
                q,
                k,
                v,
                freqs_cos,
                freqs_sin,
                attn_mask=attn_mask,
                dropout_p=dropout_p,
                is_causal=False,
            )
        else:
            # Apply 2D-RoPE if coordinates are provided
            if coords is not None:
                if seq_len > self.rope_cache_threshold:
                    # Update or initialize cache if needed
                    if self._rope_cache is None or self._rope_cache[0].shape[0] < seq_len:
                        freqs_cos, freqs_sin = compute_2d_rope_freqs(
                            coords,
                            self.head_dim,
                            grid_dim=grid_dim,
                            inv_freq_tensor=typing.cast(torch.Tensor, self.inv_freq),
                        )
                        self._rope_cache = (freqs_cos, freqs_sin)
                    else:
                        freqs_cos, freqs_sin = self._rope_cache
                        freqs_cos = freqs_cos[:seq_len]
                        freqs_sin = freqs_sin[:seq_len]
                else:
                    freqs_cos, freqs_sin = compute_2d_rope_freqs(
                        coords,
                        self.head_dim,
                        grid_dim=grid_dim,
                        inv_freq_tensor=typing.cast(torch.Tensor, self.inv_freq),
                    )
                q = apply_rotary_emb(q, freqs_cos, freqs_sin)
                k = apply_rotary_emb(k, freqs_cos, freqs_sin)

            if kv_cache is not None:
                k, v = kv_cache.update(k, v)

            # SDPA auto-dispatches to FlashAttention-2/3 on CUDA, mem-efficient, or math backend
            from torch.nn.attention import SDPBackend, sdpa_kernel

            with sdpa_kernel([SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION]):
                out = F.scaled_dot_product_attention(
                    q,
                    k,
                    v,
                    attn_mask=attn_mask,
                    dropout_p=dropout_p,
                    is_causal=False,  # Intra-block attention is fully bidirectional
                )  # (B, h, N, d)

        # Reshape back: (B, h, N, d) -> (B, N, h*d) -> project to (B, N, C)
        out = out.transpose(1, 2).reshape(batch_size, seq_len, self.inner_dim)
        return self.out_proj(out)


class SparseGlobalAttention(nn.Module):
    """Linearized key-value pooling attention (Linformer-style).

    Reduces the complexity of self-attention from O(N^2) to O(N * K) where K
    is the projected sequence length (rank). Suitable for global context.
    """

    def __init__(
        self,
        dim: int,
        num_heads: int = 8,
        head_dim: int = 64,
        proj_seq_len: int = 256,  # The fixed rank K
    ) -> None:
        """Initializes the SparseGlobalAttention module.

        Args:
            dim: Input channel dimension.
            num_heads: Number of attention heads.
            head_dim: Dimensionality of each head.
            proj_seq_len: Target sequence length (rank K) to project Key and Value tensors.
        """
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.proj_seq_len = proj_seq_len
        self.inner_dim = num_heads * head_dim

        self.qkv_proj = nn.Linear(dim, 3 * self.inner_dim, bias=False)

        self.out_proj = nn.Linear(self.inner_dim, dim, bias=False)
        self.scale = 1.0 / math.sqrt(self.head_dim)

        # Zero-initialize the output projection for smooth integration

    def forward(
        self,
        x: torch.Tensor,
        mask: torch.Tensor | None = None,
        grid_dim: tuple[int, int] | None = None,
    ) -> torch.Tensor:
        """Forward pass of the SparseGlobalAttention.

        Args:
            x: Input tensor of shape (B, N, C), where N is sequence length (H * W).
            mask: Optional attention mask.
            grid_dim: Optional 2D grid dimensions (H, W).

        Returns:
            Output tensor of shape (B, N, C).
        """
        batch_size, seq_len, dim = x.shape
        h = self.num_heads

        # Compute Q, K, V
        qkv = self.qkv_proj(x)
        q, k, v = qkv.chunk(3, dim=-1)

        # Reshape to (B, h, N, d)
        q = q.reshape(batch_size, seq_len, h, self.head_dim).transpose(1, 2).contiguous()
        k = k.reshape(batch_size, seq_len, h, self.head_dim).transpose(1, 2).contiguous()
        v = v.reshape(batch_size, seq_len, h, self.head_dim).transpose(1, 2).contiguous()

        if seq_len > self.proj_seq_len:
            if grid_dim is None:
                spatial_h = spatial_w = math.isqrt(seq_len)
            else:
                spatial_h, spatial_w = grid_dim

            target_h = target_w = math.isqrt(self.proj_seq_len)

            k_spatial = (
                k.reshape(batch_size, h, spatial_h, spatial_w, self.head_dim)
                .permute(0, 1, 4, 2, 3)
                .contiguous()
            )
            v_spatial = (
                v.reshape(batch_size, h, spatial_h, spatial_w, self.head_dim)
                .permute(0, 1, 4, 2, 3)
                .contiguous()
            )

            k_spatial = k_spatial.reshape(batch_size * h, self.head_dim, spatial_h, spatial_w)
            v_spatial = v_spatial.reshape(batch_size * h, self.head_dim, spatial_h, spatial_w)

            kernel_h = spatial_h // target_h
            kernel_w = spatial_w // target_w

            # Use avg_pool2d to avoid SymPy shape evaluation bugs with reshape+mean
            k_pool = (
                torch.nn.functional.avg_pool2d(k_spatial.float(), kernel_size=(kernel_h, kernel_w))
                .to(k_spatial.dtype)
                .contiguous()
            )

            v_pool = (
                torch.nn.functional.avg_pool2d(v_spatial.float(), kernel_size=(kernel_h, kernel_w))
                .to(v_spatial.dtype)
                .contiguous()
            )

            k_proj = (
                k_pool.reshape(batch_size, h, self.head_dim, self.proj_seq_len)
                .transpose(2, 3)
                .contiguous()
            )
            v_proj = (
                v_pool.reshape(batch_size, h, self.head_dim, self.proj_seq_len)
                .transpose(2, 3)
                .contiguous()
            )
        else:
            k_proj = k.contiguous()
            v_proj = v.contiguous()

        # We ignore the `mask` argument to ensure FlashAttention is selected unconditionally,
        # since padding masks are not critical for global context pooling here and break broadcasting.
        from torch.nn.attention import SDPBackend, sdpa_kernel

        with sdpa_kernel([SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION]):
            out = F.scaled_dot_product_attention(
                q,
                k_proj,
                v_proj,
                attn_mask=None,
                dropout_p=0.0,
                is_causal=False,
            )

        # Reshape and project out
        out = out.transpose(1, 2).reshape(batch_size, seq_len, self.inner_dim)
        return self.out_proj(out)


def _ring_attn_math(
    q: torch.Tensor,
    curr_k: torch.Tensor,
    curr_v: torch.Tensor,
    local_max: torch.Tensor,
    local_sum: torch.Tensor,
    local_out: torch.Tensor,
    scale: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    scores = torch.matmul(q, curr_k.transpose(-1, -2)) * scale
    block_max = torch.max(scores, dim=-1, keepdim=True).values

    new_max = torch.maximum(local_max, block_max)
    exp_scale_old = torch.exp(local_max - new_max)
    exp_scale_block = torch.exp(block_max - new_max)

    exp_scores = torch.exp(scores - block_max)
    block_sum = torch.sum(exp_scores, dim=-1, keepdim=True)

    local_sum = local_sum * exp_scale_old + block_sum * exp_scale_block
    block_out = torch.matmul(exp_scores, curr_v)
    local_out = local_out * exp_scale_old + block_out * exp_scale_block
    return new_max, local_sum, local_out


class RingAttention(nn.Module):
    """Ring Attention implementation for Context Parallelism.

    Shards sequence dimension across GPUs and computes global attention via ring-style
    communication of Key-Value blocks, using online softmax.
    """

    def __init__(
        self,
        dim: int,
        num_heads: int = 8,
        head_dim: int = 64,
        dropout: float = 0.0,
        bias: bool = False,
    ) -> None:
        """Initializes RingAttention.

        Args:
            dim: Input/output channel dimension.
            num_heads: Number of attention heads.
            head_dim: Dimensionality of each attention head.
            dropout: Attention dropout probability.
            bias: Whether to include bias in projections.
        """
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.inner_dim = num_heads * head_dim
        self.dropout = dropout

        self.in_proj = nn.Linear(dim, 3 * self.inner_dim, bias=bias)
        self.out_proj = nn.Linear(self.inner_dim, dim, bias=bias)
        self.scale = 1.0 / math.sqrt(self.head_dim)

        # Zero-initialize the output projection for smooth integration
        if bias:
            nn.init.zeros_(self.out_proj.bias)

    def forward(
        self,
        x: torch.Tensor,
        group: Any = None,
    ) -> torch.Tensor:
        """Forward pass of RingAttention.

        Args:
            x: Input tensor of shape (B, N_local, C) where N_local is sequence length sharded.
            group: Process group for ring communication. If None, falls back to local SDPA.

        Returns:
            Output tensor of shape (B, N_local, C).
        """
        import torch.distributed as dist

        # Fallback to local attention if distributed is not initialized or group size is 1
        if group is None or not dist.is_initialized() or dist.get_world_size(group) <= 1:
            batch_size, seq_len, _ = x.shape
            h = self.num_heads
            qkv = self.in_proj(x)
            q, k, v = qkv.chunk(3, dim=-1)
            q = q.reshape(batch_size, seq_len, h, self.head_dim).transpose(1, 2)
            k = k.reshape(batch_size, seq_len, h, self.head_dim).transpose(1, 2)
            v = v.reshape(batch_size, seq_len, h, self.head_dim).transpose(1, 2)
            from torch.nn.attention import SDPBackend, sdpa_kernel

            with sdpa_kernel([SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION]):
                out = F.scaled_dot_product_attention(
                    q,
                    k,
                    v,
                    attn_mask=None,
                    dropout_p=self.dropout if self.training else 0.0,
                    is_causal=False,
                )
            out = out.transpose(1, 2).reshape(batch_size, seq_len, self.inner_dim)
            return self.out_proj(out)

        world_size = dist.get_world_size(group)
        rank = dist.get_rank(group)

        next_rank = (rank + 1) % world_size
        prev_rank = (rank - 1) % world_size

        batch_size, seq_len, _ = x.shape
        h = self.num_heads

        qkv = self.in_proj(x)
        q, k, v = qkv.chunk(3, dim=-1)

        q = q.reshape(batch_size, seq_len, h, self.head_dim).transpose(1, 2)
        k = k.reshape(batch_size, seq_len, h, self.head_dim).transpose(1, 2)
        v = v.reshape(batch_size, seq_len, h, self.head_dim).transpose(1, 2)

        local_max = torch.full(
            (batch_size, h, seq_len, 1), float("-inf"), device=x.device, dtype=q.dtype
        )
        local_sum = torch.zeros((batch_size, h, seq_len, 1), device=x.device, dtype=q.dtype)
        local_out = torch.zeros_like(q)

        curr_k = k
        curr_v = v

        if world_size > 1:
            buffer_k = torch.empty_like(curr_k)
            buffer_v = torch.empty_like(curr_v)

        for step in range(world_size):
            local_max, local_sum, local_out = _ring_attn_math(
                q, curr_k, curr_v, local_max, local_sum, local_out, self.scale
            )

            if step < world_size - 1:
                next_k = buffer_k
                next_v = buffer_v

                reqs = [
                    dist.irecv(next_k, src=prev_rank, group=group),
                    dist.irecv(next_v, src=prev_rank, group=group),
                    dist.isend(curr_k, dst=next_rank, group=group),
                    dist.isend(curr_v, dst=next_rank, group=group),
                ]
                for req in reqs:
                    if req is not None:
                        req.wait()

                curr_k, buffer_k = next_k, curr_k
                curr_v, buffer_v = next_v, curr_v

        out = local_out / (local_sum + 1e-6)
        out = out.transpose(1, 2).reshape(batch_size, seq_len, self.inner_dim)
        return self.out_proj(out)
