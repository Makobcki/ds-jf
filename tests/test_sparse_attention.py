import torch

from models.modules.attention import SparseGlobalAttention


def test_sparse_attention_uses_pooling():
    """Verify SparseGlobalAttention uses lightweight sequence reduction instead of heavy linear projections."""
    dim = 64
    num_heads = 4
    head_dim = 16
    proj_seq_len = 32

    attn = SparseGlobalAttention(dim, num_heads, head_dim, proj_seq_len)

    # Verify heavy parameter matrices are removed
    assert not hasattr(attn, "e_proj"), "Heavy e_proj parameter should be removed"
    assert not hasattr(attn, "f_proj"), "Heavy f_proj parameter should be removed"

    # Verify forward pass works with an arbitrary sequence length
    B, N, C = 2, 1024, dim
    x = torch.randn(B, N, C)
    out = attn(x)

    assert out.shape == (B, N, C)
    assert not torch.isnan(out).any()
