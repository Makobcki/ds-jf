"""Tests for FlashDenseAttention (SDPA-backed) correctness.

Validates:
- Output shape preservation
- Numerical equivalence vs explicit matmul attention
- Gradient flow through the module
- Compatibility with Jamba-2D block segmentation shapes
- Dropout training/eval mode behavior
"""

import math

import torch
import torch.nn as nn

from models.modules.attention import FlashDenseAttention


def _reference_attention(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, scale: float
) -> torch.Tensor:
    """Reference manual attention: softmax(Q @ K^T / scale) @ V.

    Args:
        q: Query tensor of shape (B, h, N, d).
        k: Key tensor of shape (B, h, N, d).
        v: Value tensor of shape (B, h, N, d).
        scale: Scaling factor (1/sqrt(d)).

    Returns:
        Attention output of shape (B, h, N, d).
    """
    scores = torch.matmul(q, k.transpose(-1, -2)) * scale
    attn = torch.softmax(scores, dim=-1)
    return torch.matmul(attn, v)


def test_flash_attention_output_shape() -> None:
    """Verifies FlashDenseAttention preserves input shape."""
    for dim, num_heads, head_dim in [(64, 4, 16), (128, 8, 16), (256, 16, 16)]:
        for seq_len in [4, 16, 64, 256]:
            attn = FlashDenseAttention(dim=dim, num_heads=num_heads, head_dim=head_dim)
            x = torch.randn(2, seq_len, dim)
            out = attn(x)
            assert out.shape == x.shape, (
                f"Shape mismatch: dim={dim}, heads={num_heads}, seq={seq_len}: "
                f"expected {x.shape}, got {out.shape}"
            )


def test_flash_attention_no_nan() -> None:
    """Verifies no NaN in output for normal inputs."""
    attn = FlashDenseAttention(dim=64, num_heads=4, head_dim=16)
    x = torch.randn(2, 256, 64)
    out = attn(x)
    assert not torch.isnan(out).any(), "NaN detected in FlashDenseAttention output"
    assert not torch.isinf(out).any(), "Inf detected in FlashDenseAttention output"


def test_flash_attention_numerical_equivalence() -> None:
    """Verifies SDPA-based attention matches explicit matmul reference.

    Uses the same Q/K/V projections to ensure the only difference is
    the attention computation method (SDPA vs manual matmul).
    """
    torch.manual_seed(42)
    dim = 64
    num_heads = 4
    head_dim = 16
    seq_len = 32
    batch_size = 2

    attn = FlashDenseAttention(dim=dim, num_heads=num_heads, head_dim=head_dim)
    nn.init.normal_(attn.out_proj.weight)
    attn.eval()

    x = torch.randn(batch_size, seq_len, dim)

    # Get SDPA result
    out_flash = attn(x)

    # Compute reference result using the same projections
    with torch.no_grad():
        qkv = attn.in_proj(x)
        q, k, v = qkv.chunk(3, dim=-1)
        q = q.view(batch_size, seq_len, num_heads, head_dim).transpose(1, 2)
        k = k.view(batch_size, seq_len, num_heads, head_dim).transpose(1, 2)
        v = v.view(batch_size, seq_len, num_heads, head_dim).transpose(1, 2)

        scale = 1.0 / math.sqrt(head_dim)
        ref_out = _reference_attention(q, k, v, scale)
        ref_out = (
            ref_out.transpose(1, 2).contiguous().view(batch_size, seq_len, num_heads * head_dim)
        )
        ref_out = attn.out_proj(ref_out)

    max_diff = torch.max(torch.abs(out_flash - ref_out)).item()
    assert max_diff < 1e-4, f"Numerical mismatch vs reference: max_diff={max_diff:.6e}"


def test_flash_attention_gradient_flow() -> None:
    """Verifies gradients flow correctly through FlashDenseAttention."""
    attn = FlashDenseAttention(dim=64, num_heads=4, head_dim=16)
    x = torch.randn(2, 64, 64, requires_grad=True)

    out = attn(x)
    loss = out.sum()
    loss.backward()

    assert x.grad is not None, "No gradient propagated to input"
    assert not torch.isnan(x.grad).any(), "NaN in input gradient"

    # Verify parameter gradients exist
    for name, param in attn.named_parameters():
        assert param.grad is not None, f"No gradient for parameter {name}"
        assert not torch.isnan(param.grad).any(), f"NaN gradient for parameter {name}"


def test_flash_attention_block_segmentation_shapes() -> None:
    """Verifies FlashDenseAttention works with block-segmented inputs.

    In Jamba-2D, inputs are segmented into blocks of shape
    (B * num_blocks, block_size², dim). This tests that exact shape.
    """
    dim = 64
    num_heads = 4
    head_dim = 16
    block_size = 16
    tokens_per_block = block_size * block_size  # 256
    num_blocks = 4
    batch_size = 2

    attn = FlashDenseAttention(dim=dim, num_heads=num_heads, head_dim=head_dim)

    # Shape matching _block_segment output: (B * num_blocks, block_size^2, dim)
    blocks = torch.randn(batch_size * num_blocks, tokens_per_block, dim, requires_grad=True)
    out = attn(blocks)

    assert out.shape == blocks.shape, f"Expected {blocks.shape}, got {out.shape}"
    assert not torch.isnan(out).any(), "NaN in block-segmented attention output"

    loss = out.sum()
    loss.backward()
    assert blocks.grad is not None, "No gradient for block-segmented input"


def test_flash_attention_dropout_modes() -> None:
    """Verifies dropout behavior: active in training, disabled in eval."""
    attn = FlashDenseAttention(dim=64, num_heads=4, head_dim=16, dropout=0.5)
    nn.init.normal_(attn.out_proj.weight)
    x = torch.randn(2, 32, 64)

    # In eval mode, dropout should be disabled -> deterministic output
    attn.eval()
    out_eval_1 = attn(x)
    out_eval_2 = attn(x)
    assert torch.allclose(out_eval_1, out_eval_2), "Eval mode should be deterministic"

    # In training mode with high dropout, outputs should differ between runs
    attn.train()
    out_train_1 = attn(x)
    out_train_2 = attn(x)
    # With p=0.5, the outputs should almost certainly differ
    if x.shape[1] > 1:  # Skip check for trivially small sequences
        assert not torch.allclose(out_train_1, out_train_2, atol=1e-6), (
            "Training mode with p=0.5 should produce different outputs"
        )


def test_flash_attention_small_dim_matches_nn_mha() -> None:
    """Cross-validates against nn.MultiheadAttention on a small problem.

    Both modules should produce the same result (up to floating point)
    when using the same weight initialization.
    """
    torch.manual_seed(123)
    dim = 32
    num_heads = 4
    head_dim = dim // num_heads  # = 8
    seq_len = 16
    batch_size = 2

    # Create both modules
    flash_attn = FlashDenseAttention(dim=dim, num_heads=num_heads, head_dim=head_dim, bias=True)
    mha = nn.MultiheadAttention(embed_dim=dim, num_heads=num_heads, batch_first=True, bias=True)

    # Copy weights from MHA to FlashDenseAttention
    # nn.MultiheadAttention stores Q/K/V as a single in_proj_weight of shape (3*dim, dim)
    with torch.no_grad():
        qkv_weight = mha.in_proj_weight.data  # (3*dim, dim)
        qkv_bias = mha.in_proj_bias.data  # (3*dim,)

        flash_attn.in_proj.weight.copy_(qkv_weight)
        flash_attn.in_proj.bias.copy_(qkv_bias)
        flash_attn.out_proj.weight.copy_(mha.out_proj.weight.data)
        flash_attn.out_proj.bias.copy_(mha.out_proj.bias.data)

    # Compare outputs
    x = torch.randn(batch_size, seq_len, dim)
    flash_attn.eval()
    mha.eval()

    out_flash = flash_attn(x)
    out_mha, _ = mha(x, x, x)

    max_diff = torch.max(torch.abs(out_flash - out_mha)).item()
    assert max_diff < 1e-4, (
        f"FlashDenseAttention vs nn.MultiheadAttention mismatch: max_diff={max_diff:.6e}"
    )
