"""Fallback implementation of fused 2D-RoPE and FlashAttention.

Since writing a full custom OpenAI Triton kernel for fused FlashAttention with 2D-RoPE
is highly complex and outside the scope of rapid modification, this module provides
the fallback implementation.

The fallback computes 2D-RoPE in-place and dispatches to PyTorch's F.scaled_dot_product_attention,
which automatically utilizes the highly optimized C++ FlashAttention-2 backend.
"""

import torch
import torch.nn.functional as F


def fused_rope_attention_fallback(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    freqs_cos: torch.Tensor,
    freqs_sin: torch.Tensor,
    attn_mask: torch.Tensor | None = None,
    dropout_p: float = 0.0,
    is_causal: bool = False,
) -> torch.Tensor:
    """Applies 2D-RoPE in-place (fallback) and computes SDPA."""
    from models.modules.attention import apply_rotary_emb

    q_rope = apply_rotary_emb(q, freqs_cos, freqs_sin)
    k_rope = apply_rotary_emb(k, freqs_cos, freqs_sin)

    return F.scaled_dot_product_attention(
        q_rope,
        k_rope,
        v,
        attn_mask=attn_mask,
        dropout_p=dropout_p,
        is_causal=is_causal,
    )
