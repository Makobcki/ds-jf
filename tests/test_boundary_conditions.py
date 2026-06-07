"""Tests checking boundary conditions, zero inputs, extreme values, and empty batches for model layers."""

import pytest
import torch

from models.backbones.encoder import UnifiedDualHeadEncoder
from models.backbones.jamba_2d import Jamba2DBlock
from models.modules.attention import SparseGlobalAttention
from models.modules.controller import LearnedScanRouter
from models.modules.ssm_mixer import Mamba2DMixer


@pytest.mark.parametrize("grid_size", [2, 3, 4, 8, 16, 32, 64])
@pytest.mark.parametrize("batch_size", [1, 2])
def test_ssm_mixer_grid_sizes(grid_size: int, batch_size: int) -> None:
    """Verifies Mamba2DMixer runs stably on a variety of grid dimensions and batch sizes."""
    mixer = Mamba2DMixer(dim=8, state_dim=4, d_conv=3)
    x = torch.randn(batch_size, 8, grid_size, grid_size)
    out = mixer(x)
    assert out.shape == x.shape
    assert not torch.isnan(out).any()


@pytest.mark.parametrize("seq_len", [4, 16, 64, 256, 512, 1024])
def test_attention_sequence_lengths(seq_len: int) -> None:
    """Verifies Linformer attention functions properly on small to large sequences."""
    dim = 16
    attn = SparseGlobalAttention(dim=dim, num_heads=2, head_dim=8, proj_seq_len=32)
    x = torch.randn(1, seq_len, dim)
    out = attn(x)
    assert out.shape == x.shape
    assert not torch.isnan(out).any()


@pytest.mark.parametrize("val", [0.0, 1e-15, 1e5, -1e5])
def test_ssm_mixer_extreme_values(val: float) -> None:
    """Tests Mamba2DMixer stability when inputs contain zeros or extreme value scales."""
    mixer = Mamba2DMixer(dim=8, state_dim=4, d_conv=3)
    x = torch.full((1, 8, 4, 4), val)
    out = mixer(x)
    assert out.shape == x.shape
    assert not torch.isnan(out).any()


@pytest.mark.parametrize("val", [0.0, 1e-15, 1e5, -1e5])
def test_attention_extreme_values(val: float) -> None:
    """Tests Linformer attention stability when inputs contain zero or extreme values."""
    attn = SparseGlobalAttention(dim=16, num_heads=2, head_dim=8, proj_seq_len=32)
    x = torch.full((1, 16, 16), val)
    out = attn(x)
    assert out.shape == x.shape
    assert not torch.isnan(out).any()


def test_empty_batch_handling() -> None:
    """Verifies how models handle empty batch inputs (batch_size = 0)."""
    encoder = UnifiedDualHeadEncoder(in_channels=3, base_dim=8, spatial_dim=4, semantic_dim=16)
    img = torch.randn(0, 3, 16, 16)

    try:
        out = encoder(img)
        assert out["spatial_features"].shape[0] == 0
        assert out["semantic_features"].shape[0] == 0
    except Exception as e:
        assert isinstance(e, (RuntimeError, ValueError, IndexError))


@pytest.mark.parametrize("temp", [0.01, 0.1, 0.5, 1.0, 5.0, 10.0])
def test_learned_router_temperatures(temp: float) -> None:
    """Tests LearnedScanRouter with different Gumbel-Softmax temperature values."""
    router = LearnedScanRouter(in_channels=8, num_routes=4, temperature=temp)
    x = torch.randn(2, 8, 8, 8)

    router.train()
    out_train = router(x, hard=True)
    assert out_train.shape == (2, 4)
    assert torch.allclose(out_train.sum(dim=-1), torch.ones(2))

    router.eval()
    out_eval = router(x)
    assert out_eval.shape == (2, 4)
    assert torch.allclose(out_eval.sum(dim=-1), torch.ones(2))


@pytest.mark.parametrize("block_size", [2, 4, 8])
def test_jamba_2d_block_sizes(block_size: int) -> None:
    """Tests Jamba2DBlock with varying block segmentation sizes."""
    dim = 16
    seq_len = 16  # 4x4 grid
    block = Jamba2DBlock(dim=dim, num_heads=2, head_dim=8, state_dim=4, block_size=block_size)

    x = torch.randn(2, seq_len, dim)
    coords = torch.randn(2, seq_len, 2)
    out = block(x, coords)

    assert out.shape == x.shape
    assert not torch.isnan(out).any()
