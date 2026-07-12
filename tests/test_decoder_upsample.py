import torch

from models.backbones.decoder import LatentDecoder


def test_decoder_bilinear_upsample():
    decoder = LatentDecoder(spatial_dim=16, base_dim=32, out_channels=3)

    # Check that ConvTranspose2d is used
    has_conv_transpose = any(
        isinstance(module, torch.nn.ConvTranspose2d) for module in decoder.modules()
    )
    assert has_conv_transpose, "ConvTranspose2d should be used for optimal hardware compatibility"

    x = torch.randn(2, 16, 16, 16)
    out = decoder(x)
    assert out.shape == (2, 3, 64, 64)
