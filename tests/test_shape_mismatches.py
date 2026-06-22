"""Tests for shape mismatches, boundary grid sizes, and edge case dimensions for all modules."""

import pytest
import torch

from models.backbones.decoder import LatentDecoder
from models.backbones.encoder import UnifiedDualHeadEncoder
from models.backbones.jamba_2d import Jamba2DBackbone, Jamba2DBlock
from models.modules.attention import SparseGlobalAttention
from models.modules.controller import LearnedScanRouter
from models.modules.ssm_mixer import Mamba2DMixer


def test_ssm_mixer_shape_mismatches() -> None:
    """Tests Mamba2DMixer with odd dimensions, non-square shapes, and extreme grid sizes."""
    # 1. Non-square grid: 7 x 13
    mixer = Mamba2DMixer(dim=16, state_dim=8, d_conv=3, ssm_version="v1")
    x = torch.randn(2, 16, 7, 13)
    out = mixer(x)
    assert out.shape == x.shape, f"Expected {x.shape}, got {out.shape}"

    # 2. Minimum grid: 2 x 2
    x_min = torch.randn(1, 16, 2, 2)
    out_min = mixer(x_min)
    assert out_min.shape == x_min.shape

    # 3. Dynamic routing weights shape mismatch
    # Expected routing weights shape: (B, 2) (horizontal vs vertical scanning scale)
    routing_weights_good = torch.randn(2, 2)
    out_rw = mixer(x, routing_weights=routing_weights_good)
    assert out_rw.shape == x.shape

    # Invalid routing weights shape: width is 1, so accessing routing_weights[:, 1] fails
    routing_weights_bad = torch.randn(2, 1)
    with pytest.raises(IndexError):
        mixer(x, routing_weights=routing_weights_bad)


def test_attention_shape_mismatches() -> None:
    """Tests Linformer-style attention with sequence length mismatches, smaller/larger than max_seq_len."""
    dim = 32
    attn = SparseGlobalAttention(dim=dim, num_heads=2, head_dim=16, proj_seq_len=64)

    # 1. seq_len < proj_seq_len
    x_small = torch.randn(2, 16, dim)
    out_small = attn(x_small)
    assert out_small.shape == x_small.shape

    # 2. seq_len > proj_seq_len but < max_seq_len
    x_medium = torch.randn(2, 128, dim)
    out_medium = attn(x_medium)
    assert out_medium.shape == x_medium.shape

    # 3. seq_len > max_seq_len (dynamically interpolated, no shape mismatch error)
    x_large = torch.randn(1, 4097, dim)
    out_large = attn(x_large)
    assert out_large.shape == x_large.shape


def test_controller_shape_mismatches() -> None:
    """Tests LearnedScanRouter with various spatial dimensions, including tiny and non-square grids."""
    router = LearnedScanRouter(in_channels=8, num_routes=4)

    # 1. Minimal grid: 2x2
    x_tiny = torch.randn(2, 8, 2, 2)
    out_tiny, _ = router(x_tiny)
    assert out_tiny.shape == (2, 4)

    # 2. Huge grid: 64x64
    x_huge = torch.randn(2, 8, 64, 64)
    out_huge, _ = router(x_huge)
    assert out_huge.shape == (2, 4)

    # 3. Odd shape: 3x17
    x_rect = torch.randn(2, 8, 3, 17)
    out_rect, _ = router(x_rect)
    assert out_rect.shape == (2, 4)


def test_encoder_decoder_shape_mismatches() -> None:
    """Tests encoder and decoder shapes, downsampling/upsampling alignment, and non-divisible inputs."""
    encoder = UnifiedDualHeadEncoder(in_channels=3, base_dim=16, spatial_dim=8, semantic_dim=64)
    decoder = LatentDecoder(spatial_dim=8, base_dim=16, out_channels=3)

    # 1. Odd dimensions: 35 x 47
    img = torch.randn(2, 3, 35, 47)
    enc_out = encoder(img)

    # Check downsampling scale (4x downsampling by Conv2D stride 2 layers)
    # Trunk downsamples 2x then 2x -> 4x
    h_expected = 35 // 4
    w_expected = 47 // 4
    assert enc_out["spatial_features"].shape == (2, 8, h_expected, w_expected)
    assert enc_out["semantic_features"].shape == (2, 64)

    # Test decoder on this latent space
    dec_out = decoder(enc_out["spatial_features"])
    # ConvTranspose2d with kernel=4, stride=2, padding=1 doubles the spatial dims
    # Out dims: h_expected * 4, w_expected * 4
    assert dec_out.shape == (2, 3, h_expected * 4, w_expected * 4)


def test_jamba_2d_shape_mismatches() -> None:
    """Tests Jamba2DBlock and backbone with non-square and non-matching coordinate matrices."""
    block = Jamba2DBlock(dim=32, num_heads=2, head_dim=16, state_dim=8, block_size=4)

    # Jamba2DBlock assumes square sequence lengths (int(seq_len**0.5)) for parsing
    # Let's test with a non-square sequence length (e.g. 15), which should cause issues or be caught.
    x_bad = torch.randn(2, 15, 32)
    coords_bad = torch.randn(2, 15, 2)
    with pytest.raises(RuntimeError):
        block(x_bad, coords_bad)

    # Let's test with valid square sequence lengths (e.g. 16, which is 4x4)
    x_good = torch.randn(2, 16, 32)
    coords_good = torch.randn(2, 16, 2)
    out, _ = block(x_good, coords_good)
    assert out.shape == x_good.shape

    # Let's test with non-square sequence lengths (e.g. 32, which is 4x8) by passing h and w explicitly
    x_nonsquare = torch.randn(2, 32, 32)
    coords_nonsquare = torch.randn(2, 32, 2)
    out_nonsquare, _ = block(x_nonsquare, coords_nonsquare, h=4, w=8)
    assert out_nonsquare.shape == x_nonsquare.shape

    # Let's test Jamba2DBackbone with mismatched sequence lengths
    backbone = Jamba2DBackbone(
        dim=32, num_layers=1, num_heads=2, head_dim=16, state_dim=8, block_size=4
    )
    out_bb, _ = backbone(x_good)  # Coords generated dynamically inside
    assert out_bb.shape == x_good.shape

    # Let's test Jamba2DBackbone with non-square sequence lengths and dynamic coords generation
    out_bb_nonsquare, _ = backbone(x_nonsquare, h=4, w=8)
    assert out_bb_nonsquare.shape == x_nonsquare.shape
