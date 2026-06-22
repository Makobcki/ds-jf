"""Unit tests for the Jamba-2D hybrid model layers (SSM, Attention, Controller)."""

import torch

from models.backbones.jamba_2d import Jamba2DBackbone, Jamba2DBlock
from models.modules.attention import SparseGlobalAttention
from models.modules.controller import LearnedScanRouter
from models.modules.ssm_mixer import Mamba2DMixer


def test_mamba_2d_mixer_forward_backward() -> None:
    """Verifies forward and backward passes of Mamba2DMixer."""
    batch_size = 2
    channels = 16
    h, w = 16, 16
    x = torch.randn(batch_size, channels, h, w, requires_grad=True)

    mixer = Mamba2DMixer(dim=channels, state_dim=16, d_conv=3)
    out = mixer(x)

    assert out.shape == x.shape, f"Expected shape {x.shape}, got {out.shape}"
    assert not torch.isnan(out).any(), "NaN detected in output"

    # Backward pass verification
    loss = out.sum()
    loss.backward()
    assert x.grad is not None, "Gradient was not backpropagated to inputs"
    assert not torch.isnan(x.grad).any(), "NaN detected in input gradients"


def test_sparse_global_attention() -> None:
    """Verifies Linformer attention layers."""
    batch_size = 2
    seq_len = 256
    dim = 64
    x = torch.randn(batch_size, seq_len, dim, requires_grad=True)

    attn = SparseGlobalAttention(dim=dim, num_heads=4, head_dim=16, proj_seq_len=64)
    out = attn(x)

    assert out.shape == x.shape, f"Expected shape {x.shape}, got {out.shape}"
    assert not torch.isnan(out).any(), "NaN detected in output"

    loss = out.sum()
    loss.backward()
    assert x.grad is not None
    assert not torch.isnan(x.grad).any()


def test_learned_scan_router() -> None:
    """Verifies learned routing selector networks."""
    batch_size = 2
    channels = 16
    h, w = 16, 16
    x = torch.randn(batch_size, channels, h, w)

    router = LearnedScanRouter(in_channels=channels, num_routes=4)
    weights, loss = router(x)

    assert weights.shape == (batch_size, 4), (
        f"Expected shape {(batch_size, 4)}, got {weights.shape}"
    )
    assert torch.allclose(weights.sum(dim=-1), torch.ones(batch_size)), (
        "Routing weights do not sum to 1"
    )
    assert not torch.isnan(weights).any()


def test_jamba_2d_block_forward_backward() -> None:
    """Verifies forward and backward passes of Jamba2DBlock."""
    batch_size = 2
    seq_len = 16  # 4x4 grid
    dim = 64
    x = torch.randn(batch_size, seq_len, dim, requires_grad=True)
    coords = torch.randn(batch_size, seq_len, 2)

    block = Jamba2DBlock(dim=dim, num_heads=4, head_dim=16, state_dim=16, block_size=2)
    out, _ = block(x, coords=coords, h=4, w=4)

    assert out.shape == x.shape, f"Expected shape {x.shape}, got {out.shape}"
    assert not torch.isnan(out).any(), "NaN detected in block output"

    loss = out.sum()
    loss.backward()
    assert x.grad is not None, "Gradient was not backpropagated to inputs"
    assert not torch.isnan(x.grad).any(), "NaN detected in gradients"


def test_jamba_2d_backbone_forward_backward() -> None:
    """Verifies forward and backward passes of Jamba2DBackbone."""
    batch_size = 2
    seq_len = 16  # 4x4 grid
    dim = 64
    x = torch.randn(batch_size, seq_len, dim, requires_grad=True)

    backbone = Jamba2DBackbone(
        dim=dim, num_layers=2, num_heads=4, head_dim=16, state_dim=16, block_size=2
    )
    out, r_losses = backbone(x)

    assert out.shape == x.shape, f"Expected shape {x.shape}, got {out.shape}"
    loss = out.sum()
    if r_losses:
        for r_loss in r_losses:
            loss = loss + r_loss
    loss.backward()
    assert not torch.isnan(out).any(), "NaN detected in backbone output"
    assert x.grad is not None, "Gradient was not backpropagated to inputs"
    assert not torch.isnan(x.grad).any(), "NaN detected in gradients"
