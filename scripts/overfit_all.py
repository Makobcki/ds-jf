import os

import bitsandbytes as bnb
import torch
import torch.nn as nn
import yaml

from models.backbones.jamba_2d import DualSpaceJambaFlow, Jamba2DBackbone


def main() -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    # 1. Load configuration
    with open("configs/model_config.yaml") as f:
        model_cfg = yaml.safe_load(f)
    m = model_cfg["model"]

    # 2. Build model
    backbone = Jamba2DBackbone(
        dim=m["dimension"],
        num_layers=m["num_layers"],
        block_size=m["block_size"],
        num_heads=m.get("attention", {}).get("num_heads", 4),
        head_dim=m.get("attention", {}).get("head_dim", 64),
        state_dim=m.get("ssm_mixer", {}).get("state_dim", 64),
        scan_directions=m.get("ssm_mixer", {}).get("scan_directions", 4),
    ).to(device)
    backbone.use_checkpoint = False  # type: ignore

    model = DualSpaceJambaFlow(backbone=backbone, latent_channels=16).to(device)

    # 3. Load 6 cached pairs
    names = [
        "reconstructed_cat",
        "reconstructed_alvan-nee-9M0tSjb-cpA-unsplash",
        "reconstructed_alvan-nee-Id1DBHv4fbg-unsplash",
        "reconstructed_alvan-nee-bQaAJCbNq3g-unsplash",
        "reconstructed_alvan-nee-brFsZ7qszSY-unsplash",
        "reconstructed_alvan-nee-eoqnr8ikwFE-unsplash",
    ]

    latents = []
    text_embs = []

    for name in names:
        lat_path = f"data/cache/latents/{name}.pt"
        text_path = f"data/cache/text/{name}.pt"

        lat = torch.load(
            lat_path, map_location="cpu"
        ).float()  # Ensure float for optimizer precision
        text = torch.load(text_path, map_location="cpu").float()

        latents.append(lat)
        text_embs.append(text)

    latents = torch.stack(latents).to(device)  # [6, 16, 64, 64]
    text_embs = torch.stack(text_embs).to(device)  # [6, 77, 1024]
    print(
        f"Loaded datasets into GPU memory: latents shape {latents.shape}, text_embs shape {text_embs.shape}"
    )

    # 4. Training loop
    optimizer = bnb.optim.AdamW8bit(model.parameters(), lr=1e-3, weight_decay=1e-4)  # type: ignore
    mse_loss = nn.MSELoss()
    sigma_min = 1e-4

    model.train()
    num_samples = latents.shape[0]
    batch_size = 2
    num_epochs = 1200

    print(f"Training Jamba Flow model to overfit on 6 samples for {num_epochs} epochs...")

    for epoch in range(num_epochs):
        indices = torch.randperm(num_samples)
        epoch_loss = 0.0

        for i in range(0, num_samples, batch_size):
            optimizer.zero_grad()
            batch_idx = indices[i : i + batch_size]

            x1 = latents[batch_idx]
            cond = text_embs[batch_idx]

            # Sample random times t in [0, 1] for batch
            t = torch.rand(x1.shape[0], device=device)
            t_broadcast = t.view(-1, 1, 1, 1)
            x0 = torch.randn_like(x1)

            xt = t_broadcast * x1 + (1 - (1 - sigma_min) * t_broadcast) * x0
            ut = x1 - (1 - sigma_min) * x0

            vt = model(xt, t, cond)
            loss = mse_loss(vt, ut)

            # Gumbel load balancing router loss if present
            router_loss = 0.0
            for block in model.backbone.blocks:
                if hasattr(block, "router") and hasattr(block.router, "load_balancing_loss"):
                    router_loss += block.router.load_balancing_loss  # type: ignore

            total_loss = loss + 0.01 * router_loss
            total_loss.backward()

            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            epoch_loss += total_loss.item() * x1.shape[0]

        if (epoch + 1) % 100 == 0 or epoch == 0:
            print(f"Epoch {epoch + 1}/{num_epochs} - Loss: {epoch_loss / num_samples:.6f}")

    # Save overfitted model
    os.makedirs("checkpoints", exist_ok=True)
    torch.save(model.state_dict(), "checkpoints/model_epoch_70.pt")
    print("Overfitted checkpoint saved successfully to checkpoints/model_epoch_70.pt")


if __name__ == "__main__":
    main()
