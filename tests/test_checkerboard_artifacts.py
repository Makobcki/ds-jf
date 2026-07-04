import torch.nn as nn

from models.backbones.decoder import LatentDecoder
from models.backbones.jamba_2d import DualSpaceJambaFlow, Jamba2DBackbone


def test_latent_decoder_avoids_checkerboard():
    """Verify that LatentDecoder uses Upsample instead of ConvTranspose2d for spatial upscaling."""
    decoder = LatentDecoder(spatial_dim=16, base_dim=32, out_channels=3)

    # Check if there are any ConvTranspose2d layers in the decoder sequence
    has_conv_transpose = False
    has_upsample = False

    for module in decoder.modules():
        if isinstance(module, nn.ConvTranspose2d):
            has_conv_transpose = True
        if isinstance(module, nn.Upsample):
            has_upsample = True

    assert not has_conv_transpose, (
        "LatentDecoder uses ConvTranspose2d, which causes checkerboard artifacts"
    )
    assert has_upsample, "LatentDecoder should use nn.Upsample for spatial upscaling"


def test_dual_space_jamba_flow_smoothing():
    """Verify that DualSpaceJambaFlow applies a smoothing Conv2d after patchification projection."""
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

    # Check that output_proj is a Sequential containing ConvTranspose2d followed by Conv2d
    assert isinstance(model.output_proj, nn.Sequential), (
        "output_proj should be nn.Sequential to include smoothing"
    )

    modules = list(model.output_proj.children())
    assert len(modules) >= 2, "output_proj must have at least 2 layers (upsample + smooth)"
    assert isinstance(modules[0], nn.ConvTranspose2d), (
        "First layer should be ConvTranspose2d for patch expansion"
    )
    assert isinstance(modules[-1], nn.Conv2d), "Last layer must be Conv2d for boundary smoothing"
    assert modules[-1].kernel_size == (3, 3), "Smoothing conv should have kernel_size 3"
    assert modules[-1].padding == (1, 1), "Smoothing conv should have padding 1"
