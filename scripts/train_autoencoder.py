import os
from pathlib import Path

import bitsandbytes as bnb
import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from models.backbones.decoder import LatentDecoder
from models.backbones.encoder import UnifiedDualHeadEncoder


class SimpleImageDataset(Dataset):
    def __init__(self, image_dir: str | Path, resolution: int = 256) -> None:
        self.image_dir = Path(image_dir)
        self.resolution = resolution
        self.images = (
            list(self.image_dir.glob("*.jpg"))
            + list(self.image_dir.glob("*.jpeg"))
            + list(self.image_dir.glob("*.png"))
        )

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, idx: int) -> torch.Tensor:
        img = Image.open(self.images[idx]).convert("RGB")
        img = img.resize((self.resolution, self.resolution), Image.Resampling.BILINEAR)
        img_np = np.array(img).astype("float32") / 255.0
        img_tensor = torch.from_numpy(img_np).permute(2, 0, 1)  # [3, H, W] in [0, 1]
        # Normalize to [-1, 1] for Tanh compatibility
        img_normalized = img_tensor * 2.0 - 1.0
        return img_normalized


def main() -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    dataset = SimpleImageDataset("data/test_real_dataset/images", resolution=256)
    if len(dataset) == 0:
        print("Error: No images found to train autoencoder.")
        return

    dataloader = DataLoader(dataset, batch_size=2, shuffle=True)

    encoder = UnifiedDualHeadEncoder(spatial_dim=16)
    decoder = LatentDecoder(spatial_dim=16)

    encoder.to(device)
    decoder.to(device)

    optimizer = bnb.optim.AdamW8bit(  # type: ignore
        list(encoder.parameters()) + list(decoder.parameters()), lr=1e-3
    )  # type: ignore
    mse_loss = nn.MSELoss()

    epochs = 200
    print(f"Training autoencoder for {epochs} epochs on {len(dataset)} images...")
    for epoch in range(epochs):
        encoder.train()
        decoder.train()
        epoch_loss = 0.0
        for batch in dataloader:
            batch = batch.to(device)
            optimizer.zero_grad()

            enc_out = encoder(batch)
            spatial_features = enc_out["spatial_features"]
            quant_loss = enc_out["quantization_loss"]

            reconstructed = decoder(spatial_features)

            rec_loss = mse_loss(reconstructed, batch)
            loss = rec_loss + 0.1 * quant_loss

            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()

        if (epoch + 1) % 25 == 0:
            print(f"Epoch {epoch + 1}/{epochs} - Loss: {epoch_loss / len(dataloader):.4f}")

    # Save checkpoints
    os.makedirs("checkpoints", exist_ok=True)
    torch.save(encoder.state_dict(), "checkpoints/encoder.pt")
    torch.save(decoder.state_dict(), "checkpoints/decoder.pt")
    print("Autoencoder checkpoints saved to checkpoints/encoder.pt and checkpoints/decoder.pt")


if __name__ == "__main__":
    main()
