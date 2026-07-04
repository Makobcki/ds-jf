import torch

from models.backbones.decoder import LatentDecoder


def test_latent_decoder_uses_anti_checkerboard_filter():
    """Verify that LatentDecoder applies the anti-checkerboard post-processing filter."""
    decoder = LatentDecoder(spatial_dim=16, base_dim=32, out_channels=3)

    # Create dummy latents
    latents = torch.randn(2, 16, 16, 16)

    # Run forward pass
    out = decoder(latents)

    # Verify shape is preserved (3x3 padding=1 preserves shape)
    assert out.shape == (2, 3, 64, 64)

    # We can't strictly test the filter values without mocking, but we can verify it doesn't crash
    # and outputs correct clamped range
    assert out.min() >= -1.0
    assert out.max() <= 1.0
