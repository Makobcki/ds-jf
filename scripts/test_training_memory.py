import bitsandbytes as bnb
import torch

from models.backbones.jamba_2d import DualSpaceJambaFlow, Jamba2DBackbone


def measure_real_training_vram(
    dim: int,
    num_layers: int,
    num_heads: int,
    head_dim: int,
    batch_size: int,
    latent_resolution: int = 32,
) -> tuple[float | None, float | str]:
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    # Init model
    backbone = Jamba2DBackbone(
        dim=dim,
        num_layers=num_layers,
        num_heads=num_heads,
        head_dim=head_dim,
        state_dim=64,
        block_size=16,
        scan_directions=4,
    )
    model = DualSpaceJambaFlow(backbone=backbone, latent_channels=16)
    model = model.to(device="cuda", dtype=torch.bfloat16)

    # Init optimizer (AdamW allocates state tensors during step())
    optimizer = bnb.optim.AdamW8bit(model.parameters(), lr=1e-4)  # type: ignore

    # Input data
    x = torch.randn(
        batch_size, 16, latent_resolution, latent_resolution, device="cuda", dtype=torch.bfloat16
    )
    t = torch.randn(batch_size, device="cuda", dtype=torch.bfloat16)
    cond = torch.randn(batch_size, 77, 1024, device="cuda", dtype=torch.bfloat16)

    try:
        # Step 1: Forward
        out = model(x, t, cond)

        # Step 2: Backward
        loss = out.sum()
        loss.backward()

        # Step 3: Optimizer Step
        optimizer.step()
        optimizer.zero_grad()

        peak_reserved = torch.cuda.max_memory_reserved() / (1024 * 1024)
        params_m = sum(p.numel() for p in model.parameters()) / 1e6

        out = loss = x = t = cond = model = backbone = optimizer = None
        torch.cuda.empty_cache()
        return params_m, peak_reserved
    except Exception as e:
        torch.cuda.empty_cache()
        return None, f"OOM: {e}"


if __name__ == "__main__":
    test_cases = [
        # dim, layers, heads, head_dim, batch_size
        (512, 8, 8, 64, 2),
        (512, 12, 8, 64, 1),
        (512, 12, 8, 64, 2),
        (512, 16, 8, 64, 1),
        (768, 8, 12, 64, 1),
        (768, 12, 12, 64, 1),
        (768, 16, 12, 64, 1),
        (1024, 6, 16, 64, 1),
        (1024, 8, 16, 64, 1),
    ]

    print(
        f"{'Dim':<6} {'Layers':<8} {'Batch':<6} {'Params (M)':<12} {'Peak Reserved (MB)':<20} {'Total VRAM (MB)':<16}"
    )
    print("-" * 75)
    for dim, layers, heads, head_dim, batch_size in test_cases:
        params, res = measure_real_training_vram(dim, layers, heads, head_dim, batch_size)
        if params is not None and isinstance(res, (int, float)):
            total_vram = res + 1061  # adding system overhead
            print(
                f"{dim:<6} {layers:<8} {batch_size:<6} {params:<12.2f} {res:<20.2f} {total_vram:<16.2f}"
            )
        else:
            print(f"{dim:<6} {layers:<8} {batch_size:<6} {'-':<12} {res:<20}")
