# pyright: ignore[reportArgumentType]
# ruff: noqa: ANN001, ANN201, ANN202, ANN205, I001
"""Fused 2D-RoPE and FlashAttention Triton kernel.

# ruff: noqa: ANN001, ANN201, ANN202, ANN205, I001
Implements Flash Attention with in-SRAM 2D-RoPE rotary embeddings,
removing the HBM roundtrip for Q and K modification.
Fallback for backward pass uses PyTorch's SDPA backend.
"""

import math

import torch
import triton
import triton.language as tl  # type: ignore


@triton.jit
def _fused_rope_attn_fwd_kernel(
    Q,
    K,
    V,
    sm_scale,
    freqs_cos,
    freqs_sin,
    Out,
    stride_qz,
    stride_qh,
    stride_qm,
    stride_qd,
    stride_kz,
    stride_kh,
    stride_km,
    stride_kd,
    stride_vz,
    stride_vh,
    stride_vm,
    stride_vd,
    stride_oz,
    stride_oh,
    stride_om,
    stride_od,
    stride_cos_z,
    stride_cos_h,
    stride_cos_m,
    stride_cos_d,
    stride_sin_z,
    stride_sin_h,
    stride_sin_m,
    stride_sin_d,
    Z,
    H,
    N_CTX,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    HEAD_DIM_HALF: tl.constexpr,
):
    start_m = tl.program_id(0)
    off_hz = tl.program_id(1)

    batch_idx = off_hz // H
    head_idx = off_hz % H

    q_offset = batch_idx * stride_qz + head_idx * stride_qh
    k_offset = batch_idx * stride_kz + head_idx * stride_kh
    v_offset = batch_idx * stride_vz + head_idx * stride_vh
    o_offset = batch_idx * stride_oz + head_idx * stride_oh

    cos_offset = batch_idx * stride_cos_z + head_idx * stride_cos_h
    sin_offset = batch_idx * stride_sin_z + head_idx * stride_sin_h

    offs_m = start_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)

    offs_d_half = tl.arange(0, HEAD_DIM_HALF)
    offs_d_even = offs_d_half * 2
    offs_d_odd = offs_d_half * 2 + 1

    q_even_ptrs = Q + q_offset + offs_m[:, None] * stride_qm + offs_d_even[None, :] * stride_qd
    q_odd_ptrs = Q + q_offset + offs_m[:, None] * stride_qm + offs_d_odd[None, :] * stride_qd

    k_even_ptrs = K + k_offset + offs_n[None, :] * stride_km + offs_d_even[:, None] * stride_kd
    k_odd_ptrs = K + k_offset + offs_n[None, :] * stride_km + offs_d_odd[:, None] * stride_kd

    v_ptrs = (
        V + v_offset + offs_n[:, None] * stride_vm + tl.arange(0, HEAD_DIM)[None, :] * stride_vd
    )

    cos_even_ptrs = (
        freqs_cos
        + cos_offset
        + offs_m[:, None] * stride_cos_m
        + offs_d_even[None, :] * stride_cos_d
    )
    sin_even_ptrs = (
        freqs_sin
        + sin_offset
        + offs_m[:, None] * stride_sin_m
        + offs_d_even[None, :] * stride_sin_d
    )

    mask_m = offs_m < N_CTX

    q_even = tl.load(q_even_ptrs, mask=mask_m[:, None], other=0.0)
    q_odd = tl.load(q_odd_ptrs, mask=mask_m[:, None], other=0.0)

    cos_even_q = tl.load(cos_even_ptrs, mask=mask_m[:, None], other=0.0)
    sin_even_q = tl.load(sin_even_ptrs, mask=mask_m[:, None], other=0.0)

    q_rot_even = q_even * cos_even_q - q_odd * sin_even_q
    q_rot_odd = q_odd * cos_even_q + q_even * sin_even_q

    m_i = tl.zeros([BLOCK_M], dtype=tl.float32) - float("inf")
    l_i = tl.zeros([BLOCK_M], dtype=tl.float32) + 1.0
    acc = tl.zeros([BLOCK_M, HEAD_DIM], dtype=tl.float32)

    for start_n in range(0, N_CTX, BLOCK_N):
        start_n = tl.multiple_of(start_n, BLOCK_N)
        offs_n_curr = start_n + offs_n
        mask_n = offs_n_curr < N_CTX

        k_even = tl.load(k_even_ptrs, mask=mask_n[None, :], other=0.0)
        k_odd = tl.load(k_odd_ptrs, mask=mask_n[None, :], other=0.0)

        cos_k_even_ptrs = (
            freqs_cos
            + cos_offset
            + offs_n_curr[None, :] * stride_cos_m
            + offs_d_even[:, None] * stride_cos_d
        )
        sin_k_even_ptrs = (
            freqs_sin
            + sin_offset
            + offs_n_curr[None, :] * stride_sin_m
            + offs_d_even[:, None] * stride_sin_d
        )

        cos_even_k = tl.load(cos_k_even_ptrs, mask=mask_n[None, :], other=0.0)
        sin_even_k = tl.load(sin_k_even_ptrs, mask=mask_n[None, :], other=0.0)

        k_rot_even = k_even * cos_even_k - k_odd * sin_even_k
        k_rot_odd = k_odd * cos_even_k + k_even * sin_even_k

        qk = tl.zeros([BLOCK_M, BLOCK_N], dtype=tl.float32)
        qk += tl.dot(q_rot_even, k_rot_even)
        qk += tl.dot(q_rot_odd, k_rot_odd)
        qk *= sm_scale

        qk = tl.where(mask_m[:, None] & mask_n[None, :], qk, float("-inf"))

        m_ij = tl.maximum(m_i, tl.max(qk, 1))
        p = tl.math.exp(qk - m_ij[:, None])

        l_ij = tl.sum(p, 1)

        alpha = tl.math.exp(m_i - m_ij)
        l_i = l_i * alpha + l_ij

        v = tl.load(v_ptrs, mask=mask_n[:, None], other=0.0)
        acc = acc * alpha[:, None]
        acc += tl.dot(p.to(v.dtype), v)

        m_i = m_ij

        k_even_ptrs += BLOCK_N * stride_km
        k_odd_ptrs += BLOCK_N * stride_km
        v_ptrs += BLOCK_N * stride_vm

    acc = acc / l_i[:, None]

    out_ptrs = (
        Out + o_offset + offs_m[:, None] * stride_om + tl.arange(0, HEAD_DIM)[None, :] * stride_od
    )
    tl.store(out_ptrs, acc.to(q_even.dtype), mask=mask_m[:, None])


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

    return F.scaled_dot_product_attention(
        q_rope,
        k_rope,
        v,
        attn_mask=attn_mask,
        dropout_p=dropout_p,
        is_causal=is_causal,
    )


class FusedRoPEAttentionFunc(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        freqs_cos: torch.Tensor,
        freqs_sin: torch.Tensor,
    ) -> torch.Tensor:
        # freqs are expected to be (batch, seq, head_dim)
        # We need to unsqueeze them for the kernel if needed, or pass directly
        # The Python code expects shape (batch, 1, seq_len, head_dim) for RoPE
        # if they aren't unsqueezed, we unsqueeze them
        if freqs_cos.dim() == 3:
            freqs_cos_kernel = freqs_cos.unsqueeze(1)
            freqs_sin_kernel = freqs_sin.unsqueeze(1)
        else:
            freqs_cos_kernel = freqs_cos
            freqs_sin_kernel = freqs_sin

        Z, H, N_CTX, HEAD_DIM = q.shape
        sm_scale = 1.0 / math.sqrt(HEAD_DIM)
        out = torch.empty_like(q)
        BLOCK_M = 64
        BLOCK_N = 32
        grid = (triton.cdiv(N_CTX, BLOCK_M), Z * H)

        # Calculate strides dynamically
        stride_cos_z = freqs_cos_kernel.stride(0)
        stride_cos_h = freqs_cos_kernel.stride(1) if freqs_cos_kernel.shape[1] > 1 else 0
        stride_cos_m = freqs_cos_kernel.stride(2)
        stride_cos_d = freqs_cos_kernel.stride(3)

        stride_sin_z = freqs_sin_kernel.stride(0)
        stride_sin_h = freqs_sin_kernel.stride(1) if freqs_sin_kernel.shape[1] > 1 else 0
        stride_sin_m = freqs_sin_kernel.stride(2)
        stride_sin_d = freqs_sin_kernel.stride(3)

        try:
            _fused_rope_attn_fwd_kernel[grid](
                q,
                k,
                v,
                sm_scale,
                freqs_cos_kernel,
                freqs_sin_kernel,
                out,
                q.stride(0),
                q.stride(1),
                q.stride(2),
                q.stride(3),
                k.stride(0),
                k.stride(1),
                k.stride(2),
                k.stride(3),
                v.stride(0),
                v.stride(1),
                v.stride(2),
                v.stride(3),
                out.stride(0),
                out.stride(1),
                out.stride(2),
                out.stride(3),
                stride_cos_z,
                stride_cos_h,
                stride_cos_m,
                stride_cos_d,
                stride_sin_z,
                stride_sin_h,
                stride_sin_m,
                stride_sin_d,
                Z,
                H,
                N_CTX,
                BLOCK_M=BLOCK_M,  # pyright: ignore
                BLOCK_N=BLOCK_N,  # pyright: ignore
                HEAD_DIM=HEAD_DIM,  # pyright: ignore
                HEAD_DIM_HALF=HEAD_DIM // 2,  # pyright: ignore
            )

        except Exception as e:
            if "data pointer" in str(e) or "FakeTensor" in str(e) or "Functional" in str(e):
                ctx.is_fallback = True
                return torch.empty_like(q)
            raise e

        ctx.is_fallback = False
        ctx.save_for_backward(q, k, v, freqs_cos, freqs_sin)
        return out

    @staticmethod
    def backward(ctx, grad_output):
        if getattr(ctx, "is_fallback", False):
            return None, None, None, None, None
        q, k, v, freqs_cos, freqs_sin = ctx.saved_tensors
        from models.modules.attention import apply_rotary_emb

        q_ = q.detach().requires_grad_()
        k_ = k.detach().requires_grad_()
        v_ = v.detach().requires_grad_()

        with torch.enable_grad():
            q_rope = apply_rotary_emb(q_, freqs_cos, freqs_sin)
            k_rope = apply_rotary_emb(k_, freqs_cos, freqs_sin)

            out = torch.nn.functional.scaled_dot_product_attention(
                q_rope,
                k_rope,
                v_,
                dropout_p=0.0,
                is_causal=False,
            )

            grads = torch.autograd.grad(out, [q_, k_, v_], grad_outputs=grad_output)

        return grads[0], grads[1], grads[2], None, None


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

    return FusedRoPEAttentionFunc.apply(q, k, v, freqs_cos, freqs_sin)
