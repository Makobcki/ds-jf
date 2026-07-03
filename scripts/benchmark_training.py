import bitsandbytes as bnb
import torch
from torch.profiler import ProfilerActivity, profile, record_function

from models.backbones.jamba_2d import DualSpaceJambaFlow, Jamba2DBackbone


def benchmark_training() -> None:
    device = "cuda"
    dim = 512
    num_layers = 4
    num_heads = 8
    head_dim = 64
    batch_size = 2
    latent_resolution = 32

    print("Initializing model...")
    backbone = Jamba2DBackbone(
        dim=dim,
        num_layers=num_layers,
        num_heads=num_heads,
        head_dim=head_dim,
        state_dim=64,
        block_size=16,
        scan_directions=4,
    )
    model = DualSpaceJambaFlow(backbone=backbone, latent_channels=16).to(
        device, dtype=torch.bfloat16
    )
    optimizer = bnb.optim.AdamW8bit  # pyright: ignore(model.parameters(), lr=1e-4)

    x = torch.randn(
        batch_size, 16, latent_resolution, latent_resolution, device=device, dtype=torch.bfloat16
    )
    t = torch.rand(batch_size, device=device, dtype=torch.bfloat16)
    cond = torch.randn(batch_size, 77, 1024, device=device, dtype=torch.bfloat16)

    print("Warming up...")
    for _ in range(3):
        optimizer.zero_grad()
        vt, _ = model(x, t, cond)
        loss = vt.mean()
        loss.backward()
        optimizer.step()

    print("Profiling...")
    with (
        profile(
            activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
            record_shapes=True,
            profile_memory=True,
            with_stack=False,
        ) as prof,
        record_function("training_step"),
    ):
        optimizer.zero_grad()
        vt, _ = model(x, t, cond)
        loss = vt.mean()
        loss.backward()
        optimizer.step()

    print("=== PROFILING RESULTS ===")
    print(prof.key_averages().table(sort_by="cuda_time_total", row_limit=30))


if __name__ == "__main__":
    benchmark_training()
