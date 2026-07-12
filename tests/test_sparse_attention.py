import torch

from models.modules.attention import SparseGlobalAttention


def test_sparse_attention_uses_pooling():
    """Verify SparseGlobalAttention uses lightweight sequence reduction instead of heavy linear projections."""
    dim = 64
    num_heads = 4
    head_dim = 16
    proj_seq_len = 64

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


def test_sparse_attention_fused_qkv():
    """Verify SparseGlobalAttention uses a single fused qkv_proj instead of q_proj, k_proj, v_proj."""
    dim = 64
    num_heads = 4
    head_dim = 16
    proj_seq_len = 64

    attn = SparseGlobalAttention(dim, num_heads, head_dim, proj_seq_len)

    assert hasattr(attn, "qkv_proj"), "Should use fused qkv_proj"
    assert not hasattr(attn, "q_proj"), "Should not use separate q_proj"
    assert not hasattr(attn, "k_proj"), "Should not use separate k_proj"
    assert not hasattr(attn, "v_proj"), "Should not use separate v_proj"

    # Weight shape should be (3 * inner_dim, dim)
    assert attn.qkv_proj.weight.shape == (3 * num_heads * head_dim, dim)


def test_sparse_attention_no_avg_pool():
    """Verify AdaptiveAvgPool1d is replaced with learnable strided attention / Conv1d."""
    dim = 64
    num_heads = 4
    head_dim = 16
    proj_seq_len = 64

    attn = SparseGlobalAttention(dim, num_heads, head_dim, proj_seq_len)

    # AdaptiveAvgPool1d is bad for layout. Expecting a Conv1d or similar learnable projection
    if hasattr(attn, "pool"):
        assert not isinstance(attn.pool, torch.nn.AdaptiveAvgPool1d), (
            "AdaptiveAvgPool1d causes layout and Tensor Core issues"
        )
