import torch

from kernels.fused_rope_attention import fused_rope_attention_fallback, fused_rope_attention_op


def test_fused_rope_attention_matches_fallback():
    torch.manual_seed(42)
    B = 2
    H = 4
    N = 64
    D = 64

    q = torch.randn(B, H, N, D, device="cuda", dtype=torch.float32, requires_grad=True)
    k = torch.randn(B, H, N, D, device="cuda", dtype=torch.float32, requires_grad=True)
    v = torch.randn(B, H, N, D, device="cuda", dtype=torch.float32, requires_grad=True)

    freqs_cos = torch.randn(B, N, D, device="cuda", dtype=torch.float32)
    freqs_sin = torch.randn(B, N, D, device="cuda", dtype=torch.float32)

    # Reference
    q_ref = q.clone().detach().requires_grad_()
    k_ref = k.clone().detach().requires_grad_()
    v_ref = v.clone().detach().requires_grad_()

    out_ref = fused_rope_attention_fallback(q_ref, k_ref, v_ref, freqs_cos, freqs_sin)
    loss_ref = out_ref.sum()
    loss_ref.backward()

    # Custom
    out_custom = fused_rope_attention_op(q, k, v, freqs_cos, freqs_sin)
    loss_custom = out_custom.sum()
    loss_custom.backward()

    # Verify forward
    torch.testing.assert_close(out_custom, out_ref, rtol=1e-3, atol=1e-3)

    # Verify backward
    torch.testing.assert_close(q.grad, q_ref.grad, rtol=1e-3, atol=1e-3)
    torch.testing.assert_close(k.grad, k_ref.grad, rtol=1e-3, atol=1e-3)
    torch.testing.assert_close(v.grad, v_ref.grad, rtol=1e-3, atol=1e-3)


def test_fused_rope_attention_math_correctness():
    """Rigorously tests RoPE mathematical correctness against an explicit formulation."""
    import math

    torch.manual_seed(42)
    B = 2
    H = 4
    N = 64
    D = 64

    q = torch.randn(B, H, N, D, device="cuda", dtype=torch.float32)
    k = torch.randn(B, H, N, D, device="cuda", dtype=torch.float32)
    v = torch.randn(B, H, N, D, device="cuda", dtype=torch.float32)

    freqs_cos_half = torch.randn(B, N, D // 2, device="cuda", dtype=torch.float32)
    freqs_sin_half = torch.randn(B, N, D // 2, device="cuda", dtype=torch.float32)

    freqs_cos = torch.repeat_interleave(freqs_cos_half, 2, dim=-1)
    freqs_sin = torch.repeat_interleave(freqs_sin_half, 2, dim=-1)

    # 1. Compute via the optimized fallback (what is used now)
    out_fused = fused_rope_attention_fallback(q, k, v, freqs_cos, freqs_sin)

    # 2. Compute via pure explicit math
    # Explicitly rotate Q and K
    q_rope = torch.zeros_like(q)
    k_rope = torch.zeros_like(k)

    for b in range(B):
        for h in range(H):
            for n in range(N):
                for d in range(0, D, 2):
                    # For Q
                    q0 = q[b, h, n, d]
                    q1 = q[b, h, n, d + 1]
                    cos_val = freqs_cos[
                        b, n, d
                    ]  # Note: d and d+1 have same freq due to repeat_interleave
                    sin_val = freqs_sin[b, n, d]

                    q_rope[b, h, n, d] = q0 * cos_val - q1 * sin_val
                    q_rope[b, h, n, d + 1] = q1 * cos_val + q0 * sin_val

                    # For K
                    k0 = k[b, h, n, d]
                    k1 = k[b, h, n, d + 1]

                    k_rope[b, h, n, d] = k0 * cos_val - k1 * sin_val
                    k_rope[b, h, n, d + 1] = k1 * cos_val + k0 * sin_val

    # Explicit Attention: softmax(Q @ K^T / sqrt(D)) @ V
    scale = 1.0 / math.sqrt(D)
    scores = torch.matmul(q_rope, k_rope.transpose(-1, -2)) * scale
    attn = torch.softmax(scores, dim=-1)
    out_math = torch.matmul(attn, v)

    # Assert mathematical equivalence
    torch.testing.assert_close(out_fused, out_math, rtol=1e-4, atol=1e-4)
