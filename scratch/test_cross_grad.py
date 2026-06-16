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
    cond = torch.randn(2, 77, 1024, device=device, requires_grad=True)
    
    # We must ensure that gate_c is non-zero so gradients flow back
    # Or just let it flow because the AdaLN params will receive gradients!
    # Wait, if gate_c is exactly 0 (from Linear init?), then the gradient to CrossAttention will be 0.
    # By default, nn.Linear(dim, 9*dim) is initialized with Kaiming uniform. So gate_c is not 0!
    # Let's verify:
    
    out = model(x, t, cond)
    loss = out.sum()
    loss.backward()
    
    if cond.grad is not None:
        print("Gradient flows to cond:", cond.grad.abs().sum().item())
        if cond.grad.abs().sum().item() > 0:
            print("Success!")
        else:
            print("Gradient is zero!")
    else:
        print("No gradient for cond!")

if __name__ == "__main__":
    test()
