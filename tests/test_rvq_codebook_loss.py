import torch

from models.backbones.encoder import UnifiedDualHeadEncoder


def test_rvq_returns_combined_loss():
    encoder = UnifiedDualHeadEncoder(
        in_channels=3,
        base_dim=16,
        spatial_dim=8,
        semantic_dim=32,
        num_quantizers=1,
        codebook_size=64,
    )
    img = torch.randn(2, 3, 32, 32)
    out = encoder(img)

    # We should have a valid, non-zero loss combining commit and codebook
    loss = out["quantization_loss"]
    assert loss.item() > 0.0, "Quantization loss must be > 0"

    # Ensure gradients flow to codebook
    loss.backward()
    assert encoder.rvq_layers[0].weight.grad is not None, (
        "Codebook must receive gradients from codebook loss"
    )
