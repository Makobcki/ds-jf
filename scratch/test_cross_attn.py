# ruff: noqa
import torch

from models.backbones.jamba_2d import DualSpaceJambaFlow, Jamba2DBackbone


def test():
    torch.manual_seed(42)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    backbone = Jamba2DBackbone(
        dim=256,
        num_layers=2,
        num_heads=4,
        head_dim=64,
        state_dim=16,
        block_size=16,
        scan_directions=4,
    )
    
    model = DualSpaceJambaFlow(backbone=backbone, latent_channels=16).to(device)
    
    x = torch.randn(2, 16, 64, 64, device=device)
    t = torch.rand(2, device=device)
    cond = torch.randn(2, 77, 1024, device=device)
    
    out = model(x, t, cond)
    print("Output shape:", out.shape)
    assert out.shape == (2, 16, 64, 64)
    
    loss = out.sum()
    loss.backward()
    print("Backward pass successful!")

if __name__ == "__main__":
    test()
