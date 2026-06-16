import torch

from models.backbones.jamba_2d import DualSpaceJambaFlow, Jamba2DBackbone


def get_model_params(model: torch.nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def measure_memory_and_params(
    dim: int,
    num_layers: int,
    num_heads: int,
    head_dim: int,
    batch_size: int,
    latent_resolution: int = 32,
    precision: str = "bf16",
) -> tuple[int, float | str, float | str] | None:
    # 1. Initialize backbone and model on CPU first to count parameters safely
    x = t = cond = model = backbone = None
    try:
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
        params_count = get_model_params(model)
    except Exception as e:
        print(f"Error initializing model on CPU: {e}")
        return None

    # Clear CUDA memory cache
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    # Move model to CUDA
    try:
        dtype = (
            torch.bfloat16
            if precision == "bf16"
            else torch.float16
            if precision == "fp16"
            else torch.float32
        )
        model = model.to(device="cuda", dtype=dtype)
    except Exception as e:
        print(f"CUDA OOM / Error moving model to device: {e}")
        return params_count, "OOM", "OOM"

    # 2. Simulate forward and backward pass
    model.train()

    # Inputs:
    # latents: (B, C_latent, H, W)
    x = torch.randn(
        batch_size, 16, latent_resolution, latent_resolution, device="cuda", dtype=dtype
    )
    t = torch.randn(batch_size, device="cuda", dtype=dtype)
    cond = torch.randn(batch_size, 77, 1024, device="cuda", dtype=dtype)

    # Measure
    try:
        out = model(x, t, cond)
        loss = out.sum()
        loss.backward()

        peak_memory = torch.cuda.max_memory_allocated() / (1024 * 1024)  # in MB
        peak_reserved = torch.cuda.max_memory_reserved() / (1024 * 1024)  # in MB

        # Clean up
        out = loss = x = t = cond = model = backbone = None
        torch.cuda.empty_cache()

        return params_count, peak_memory, peak_reserved
    except Exception:
        # Clean up
        x = t = cond = model = backbone = None
        torch.cuda.empty_cache()
        return params_count, "OOM", "OOM"


if __name__ == "__main__":
    # Let's test different dimensions, layers, and batch sizes
    test_cases = [
        # dim, num_layers, num_heads, head_dim, batch_size
        (256, 4, 4, 64, 4),
        (256, 8, 4, 64, 4),
        (512, 4, 8, 64, 4),
        (512, 8, 8, 64, 2),
        (512, 8, 8, 64, 4),
        (512, 12, 8, 64, 1),
        (512, 12, 8, 64, 2),
        (768, 8, 12, 64, 1),
        (768, 8, 12, 64, 2),
        (768, 12, 12, 64, 1),
        (1024, 6, 16, 64, 1),
        (1024, 12, 16, 64, 1),
    ]

    print(
        f"{'Dim':<6} {'Layers':<8} {'Heads':<6} {'HDim':<6} {'Batch':<6} {'Params (M)':<12} {'Peak Alloc (MB)':<16} {'Peak Res (MB)':<16}"
    )
    print("-" * 85)
    for dim, num_layers, num_heads, head_dim, batch_size in test_cases:
        res = measure_memory_and_params(dim, num_layers, num_heads, head_dim, batch_size)
        if res is not None:
            params, peak_alloc, peak_res = res
            if isinstance(peak_alloc, str):
                print(
                    f"{dim:<6} {num_layers:<8} {num_heads:<6} {head_dim:<6} {batch_size:<6} {params / 1e6:<12.2f} {peak_alloc:<16} {peak_res:<16}"
                )
            else:
                print(
                    f"{dim:<6} {num_layers:<8} {num_heads:<6} {head_dim:<6} {batch_size:<6} {params / 1e6:<12.2f} {peak_alloc:<16.2f} {peak_res:<16.2f}"
                )
