import torch

from models.modules.attention import FlashDenseAttention


def test_rope_uses_cache_for_long_sequences():
    attn = FlashDenseAttention(dim=128, num_heads=4, head_dim=32)
    # Short sequence: should use ALU path
    x_short = torch.randn(1, 64, 128)
    coords_short = torch.randn(1, 64, 2)
    _ = attn(x_short, coords=coords_short)
    assert not hasattr(attn, "_rope_cache") or attn._rope_cache is None

    # Long sequence: should populate cache
    x_long = torch.randn(1, 8192, 128)
    coords_long = torch.randn(1, 8192, 2)
    _ = attn(x_long, coords=coords_long)
    assert getattr(attn, "_rope_cache", None) is not None, (
        "Cache must be populated for sequences > threshold"
    )
