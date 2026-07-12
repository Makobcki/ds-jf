import torch

from models.backbones.decoder import LatentDecoder


def test_decoder_bilinear_upsample():
    decoder = LatentDecoder(spatial_dim=16, base_dim=32, out_channels=3)

    # Check that ConvTranspose2d is no longer used
    for module in decoder.modules():
        assert not isinstance(module, torch.nn.ConvTranspose2d), (
            "ConvTranspose2d should be replaced by Upsample+Conv2d"
        )

    x = torch.randn(2, 16, 16, 16)
    out = decoder(x)
    assert out.shape == (2, 3, 64, 64)
