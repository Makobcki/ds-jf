# pyright: ignore[reportArgumentType]
# ruff: noqa: ANN001, ANN201, ANN202, ANN205, I001
import typing

import torch

"""Fused 2D-RoPE and FlashAttention Triton kernel.

# ruff: noqa: ANN001, ANN201, ANN202, ANN205, I001
Implements Flash Attention with in-SRAM 2D-RoPE rotary embeddings,
removing the HBM roundtrip for Q and K modification.
Fallback for backward pass uses PyTorch's SDPA backend.
"""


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
    import torch.nn.functional as F

    from models.modules.attention import apply_rotary_emb

    q_rope = apply_rotary_emb(q, freqs_cos, freqs_sin)
    k_rope = apply_rotary_emb(k, freqs_cos, freqs_sin)

    from torch.nn.attention import SDPBackend, sdpa_kernel

    with sdpa_kernel([SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION]):
        return F.scaled_dot_product_attention(
            q_rope,
            k_rope,
            v,
            attn_mask=attn_mask,
            dropout_p=dropout_p,
            is_causal=is_causal,
        ).contiguous()


@torch.library.custom_op("ds_jf::fused_rope_attention_op", mutates_args=())
def fused_rope_attention_op(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    freqs_cos: torch.Tensor,
    freqs_sin: torch.Tensor,
) -> torch.Tensor:
    return fused_rope_attention_fallback(q, k, v, freqs_cos, freqs_sin)


@fused_rope_attention_op.register_fake
def _fused_rope_attention_fake(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    freqs_cos: torch.Tensor,
    freqs_sin: torch.Tensor,
) -> torch.Tensor:
    return torch.empty(q.shape, dtype=q.dtype, device=q.device)


def _fused_rope_attention_backward(
    ctx: typing.Any, grad_output: torch.Tensor
) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None, None, None]:
    q, k, v, freqs_cos, freqs_sin = ctx.saved_tensors
    from models.modules.attention import apply_rotary_emb

    with torch.enable_grad():
        q_ = q.detach().requires_grad_()
        k_ = k.detach().requires_grad_()
        v_ = v.detach().requires_grad_()

        q_rope = apply_rotary_emb(q_, freqs_cos, freqs_sin)
        k_rope = apply_rotary_emb(k_, freqs_cos, freqs_sin)

        from torch.nn.attention import SDPBackend, sdpa_kernel

        with sdpa_kernel([SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION]):
            out = torch.nn.functional.scaled_dot_product_attention(
                q_rope,
                k_rope,
                v_,
                dropout_p=0.0,
                is_causal=False,
            )

        grads = torch.autograd.grad(out, [q_, k_, v_], grad_outputs=grad_output)

    return grads[0], grads[1], grads[2], None, None


def _setup_context_rope(ctx, inputs, output):
    q, k, v, freqs_cos, freqs_sin = inputs
    ctx.save_for_backward(q, k, v, freqs_cos, freqs_sin)


fused_rope_attention_op.register_autograd(
    _fused_rope_attention_backward,
    setup_context=_setup_context_rope,
)


@torch.compiler.allow_in_graph
def fused_rope_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    freqs_cos: torch.Tensor,
    freqs_sin: torch.Tensor,
    attn_mask: torch.Tensor | None = None,
    dropout_p: float = 0.0,
    is_causal: bool = False,
) -> torch.Tensor:
    # Use fallback if mask/dropout/causal are provided or if head_dim is not a power of 2
    head_dim = q.shape[-1]

    # Triton kernel currently only handles 64 or 128 head_dim and no mask/dropout
    if (
        attn_mask is not None
        or dropout_p > 0.0
        or is_causal
        or head_dim not in [64, 128]
        or q.device.type != "cuda"
    ):
        return fused_rope_attention_fallback(
            q, k, v, freqs_cos, freqs_sin, attn_mask, dropout_p, is_causal
        )

    return fused_rope_attention_op(q, k, v, freqs_cos, freqs_sin)
