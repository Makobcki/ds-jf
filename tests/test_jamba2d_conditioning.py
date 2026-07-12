import torch

from models.backbones.jamba_2d import DualSpaceJambaFlow, Jamba2DBackbone


def test_decoupled_conditioning_and_zero_init():
    backbone = Jamba2DBackbone(dim=64, num_layers=1, num_heads=2, head_dim=32, state_dim=16)
    model = DualSpaceJambaFlow(backbone, latent_channels=4, patch_size=2)

    # Ensure text_proj is restored (we reverted the decoupled conditioning upgrade)
    assert hasattr(model, "text_proj")

    # Ensure output is perfectly zero initialized
    x = torch.randn(2, 4, 16, 16)
    t = torch.tensor([0.1, 0.5])
    cond = torch.randn(2, 77, 1024)
    out, _ = model(x, t, cond)

    assert torch.allclose(out, torch.zeros_like(out)), "Output projection is not zero-initialized"
