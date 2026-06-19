import gc
import json
from pathlib import Path

import bitsandbytes as bnb
import numpy as np
import torch
import torch.nn as nn
from PIL import Image

from models.backbones.decoder import LatentDecoder
from models.backbones.encoder import UnifiedDualHeadEncoder
from models.backbones.jamba_2d import DualSpaceJambaFlow, Jamba2DBackbone


def main() -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    # 1. Load dataset into memory
    image_dir = Path("data/test_real_dataset/images")
    text_dir = Path("data/test_real_dataset/text")

    with open("data/test_real_dataset/metadata.json") as f:
        metadata = json.load(f)

    images = []
    text_embs = []
    stems = []

    for stem in metadata:
        img_path = None
        for ext in [".jpeg", ".jpg", ".png"]:
            p = image_dir / f"{stem}{ext}"
            if p.exists():
                img_path = p
                break
        text_path = text_dir / f"{stem}.pt"
        if img_path and text_path.exists():
            stems.append(stem)

            # Preprocess image
            img = Image.open(img_path).convert("RGB")
            img = img.resize((256, 256), Image.Resampling.BILINEAR)
            img_np = np.array(img).astype("float32") / 255.0
            img_tensor = torch.from_numpy(img_np).permute(2, 0, 1)  # [3, 256, 256]
            img_normalized = img_tensor * 2.0 - 1.0
            images.append(img_normalized)

            # Load text embedding
            text_emb = torch.load(text_path, map_location="cpu", weights_only=True)
            text_embs.append(text_emb)

    if not images:
        print("Error: No matched image-text pairs found.")
        return

    images = torch.stack(images).to(device)  # [B, 3, 256, 256]
    text_embs = torch.stack(text_embs).to(device=device, dtype=torch.float32)  # [B, 77, 1024]
    print(f"Loaded {len(stems)} pairs into memory: {stems}")

    # 2. Train Autoencoder to overfit (400 epochs, lower lr, gradient clipping)
    print("Training autoencoder...")
    encoder = UnifiedDualHeadEncoder(spatial_dim=16).to(device)
    decoder = LatentDecoder(spatial_dim=16).to(device)
    ae_optimizer = bnb.optim.AdamW8bit(  # pyright: ignore
        list(encoder.parameters()) + list(decoder.parameters()), lr=3e-4
    )  # type: ignore
    mse_loss = nn.MSELoss()

    encoder.train()
    decoder.train()
    num_samples = images.shape[0]

    for epoch in range(400):
        indices = torch.randperm(num_samples)
        epoch_loss = 0.0
        epoch_rec_loss = 0.0

        for i in range(0, num_samples, 2):
            ae_optimizer.zero_grad()
            batch_idx = indices[i : i + 2]
            img_batch = images[batch_idx]

            enc_out = encoder(img_batch)
            spatial_features = enc_out["spatial_features"]
            quant_loss = enc_out["quantization_loss"]

            reconstructed = decoder(spatial_features)
            rec_loss = mse_loss(reconstructed, img_batch)
            loss = rec_loss + 0.02 * quant_loss

            loss.backward()
            nn.utils.clip_grad_norm_(
                list(encoder.parameters()) + list(decoder.parameters()), max_norm=1.0
            )
            ae_optimizer.step()

            epoch_loss += loss.item() * img_batch.shape[0]
            epoch_rec_loss += rec_loss.item() * img_batch.shape[0]

        if (epoch + 1) % 100 == 0:
            print(
                f"AE Epoch {epoch + 1}/400 - Loss: {epoch_loss / num_samples:.6f} (Rec MSE: {epoch_rec_loss / num_samples:.6f})"
            )

    # Save autoencoder checkpoints
    torch.save(encoder.state_dict(), "checkpoints/encoder.pt")
    torch.save(decoder.state_dict(), "checkpoints/decoder.pt")
    print("Autoencoder checkpoints saved.")

    # 3. Extract final latents for Flow training
    encoder.eval()
    with torch.no_grad():
        x1 = encoder(images)["spatial_features"].detach()  # [B, 16, 64, 64]

    # Free autoencoder memory to prevent OOM
    print("Freeing autoencoder GPU memory...")
    del encoder
    del decoder
    del ae_optimizer
    gc.collect()
    torch.cuda.empty_cache()

    # 4. Train Flow Model to overfit on the FIRST image only
    # (Since all images share the same prompt "A cute puppy sitting on the grass",
    # training on multiple images with the exact same prompt confuses the flow model
    # and prevents it from coordinating the spatial structure. Overfitting on a single
    # image isolates if the model coordinates properly.)
    print("Training flow matching model on the first image...")
    import yaml

    with open("configs/test_model_config.yaml") as f:
        model_cfg = yaml.safe_load(f)
    dim = model_cfg["model"]["dimension"]
    num_layers = model_cfg["model"]["num_layers"]
    block_size = model_cfg["model"]["block_size"]
    num_heads = model_cfg["model"]["attention"]["num_heads"]
    head_dim = model_cfg["model"]["attention"]["head_dim"]
    state_dim = model_cfg["model"]["ssm_mixer"]["state_dim"]
    scan_directions = model_cfg["model"]["ssm_mixer"]["scan_directions"]

    backbone = Jamba2DBackbone(
        dim=dim,
        num_layers=num_layers,
        num_heads=num_heads,
        head_dim=head_dim,
        state_dim=state_dim,
        block_size=block_size,
        scan_directions=scan_directions,
    ).to(device)

    backbone.use_checkpoint = False  # type: ignore

    model = DualSpaceJambaFlow(backbone=backbone, latent_channels=16).to(device)
    optimizer = bnb.optim.AdamW8bit(model.parameters(), lr=5e-4)  # type: ignore  # pyright: ignore
    sigma_min = 1e-4

    # We overfit on the first image (index 0)
    target_latent = x1[0:1]  # [1, 16, 64, 64]
    target_text = text_embs[0:1]  # [1, 77, 1024]
    print(f"Targeting single image: {stems[0]}")

    model.train()
    for epoch in range(3200):
        optimizer.zero_grad()

        t = torch.rand(1, device=device)
        t_broadcast = t.view(1, 1, 1, 1)
        x0 = torch.randn_like(target_latent)

        xt = t_broadcast * target_latent + (1 - (1 - sigma_min) * t_broadcast) * x0
        ut = target_latent - (1 - sigma_min) * x0

        vt = model(xt, t, target_text)
        loss = mse_loss(vt, ut)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        if (epoch + 1) % 200 == 0:
            print(f"Flow Epoch {epoch + 1}/1200 - Loss: {loss.item():.6f}")
            gc.collect()
            torch.cuda.empty_cache()

    # Save Flow model checkpoint
    torch.save(model.state_dict(), "checkpoints/model_epoch_35.pt")
    print("Flow model checkpoint saved to checkpoints/model_epoch_35.pt")
    print("Overfitting training finished successfully.")


if __name__ == "__main__":
    main()
