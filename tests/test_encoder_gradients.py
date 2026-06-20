import torch

from models.backbones.encoder import UnifiedDualHeadEncoder


def test_semantic_head_gradient_flow():
    encoder = UnifiedDualHeadEncoder(
        in_channels=3,
        base_dim=16,
        spatial_dim=8,
        semantic_dim=32,
        num_quantizers=1,
        codebook_size=64,
    )
    img = torch.randn(2, 3, 32, 32, requires_grad=True)
    out = encoder(img)

    # Calculate dummy loss only on semantic features
    loss = out["semantic_features"].sum()
    loss.backward()

    # Check if gradients flowed back to the shared trunk
    assert encoder.trunk[0].weight.grad is not None, (
        "Gradients must flow from Semantic Head to trunk"
    )
    assert encoder.trunk[0].weight.grad.abs().sum() > 0, "Gradients should be non-zero"
