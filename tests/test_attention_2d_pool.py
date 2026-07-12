import torch
from models.modules.attention import SparseGlobalAttention

def test_sparse_global_attention_2d_pooling():
    attn = SparseGlobalAttention(dim=64, num_heads=4, head_dim=16, proj_seq_len=64)
    x = torch.randn(2, 256, 64) # 16x16 grid
    
    # Should accept grid_dim
    out = attn(x, mask=None, grid_dim=(16, 16))
    assert out.shape == (2, 256, 64)
