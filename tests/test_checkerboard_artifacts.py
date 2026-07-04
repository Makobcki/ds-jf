import torch.nn as nn

from models.backbones.decoder import LatentDecoder
from models.backbones.jamba_2d import DualSpaceJambaFlow, Jamba2DBackbone


def test_latent_decoder_uses_smoothed_conv():
    """Verify that LatentDecoder uses SmoothedConvTranspose2d to avoid checkerboards."""
    decoder = LatentDecoder(spatial_dim=16, base_dim=32, out_channels=3)

    # Check if SmoothedConvTranspose2d is used
    has_smoothed = False

    # Also verify it accepts standard ConvTranspose2d state_dict
    standard_conv = nn.ConvTranspose2d(32 * 4, 32 * 2, kernel_size=4, stride=2, padding=1)

    for module in decoder.modules():
        if module.__class__.__name__ == "SmoothedConvTranspose2d":
            has_smoothed = True
            # Verify state dict compatibility
            sd = standard_conv.state_dict()
            if module.in_channels == 128:
                module.load_state_dict(sd)  # Should not raise error

    assert has_smoothed, "LatentDecoder must use SmoothedConvTranspose2d to fix checkerboards"


def test_dual_space_jamba_flow_smoothing_preserves_keys():
    """Verify that DualSpaceJambaFlow uses SmoothedConvTranspose2d."""
    backbone = Jamba2DBackbone(
        dim=64,
        num_layers=1,
        num_heads=2,
        head_dim=16,
        state_dim=16,
        block_size=2,
        scan_directions=4,
    )
    model = DualSpaceJambaFlow(backbone=backbone, latent_channels=16, patch_size=2)

    assert model.output_proj.__class__.__name__ == "SmoothedConvTranspose2d"

    # Verify state dict keys match original ConvTranspose2d
    sd = model.output_proj.state_dict()
    assert "weight" in sd
    assert "bias" in sd
    assert len(sd) == 2
