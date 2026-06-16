"""CLI tool to fine-tune the UnifiedDualHeadEncoder's semantic head using contrastive loss."""

import argparse
import os
import sys
from pathlib import Path

import bitsandbytes as bnb
import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from models.backbones.encoder import UnifiedDualHeadEncoder
from training.logger import setup_logger
from training.losses.contrastive import ContrastiveLoss

logger = setup_logger("train_encoder")


class EncoderTuningDataset(Dataset):
    """Dataset that matches raw images with cached CLIP text embeddings by stem name."""

    def __init__(self, image_dir: str, text_dir: str, resolution: int = 1024) -> None:
        self.image_dir = Path(image_dir)
        self.text_dir = Path(text_dir)
        self.resolution = resolution

        valid_image_exts = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}
        valid_cache_exts = {".pt", ".pth"}

        # Gather image files
        image_files = {}
        if self.image_dir.exists() and self.image_dir.is_dir():
            for root, _, files in os.walk(self.image_dir):
                for f in files:
                    file_path = Path(root) / f
                    if file_path.suffix.lower() in valid_image_exts:
                        image_files[file_path.stem] = file_path

        # Gather text cache files
        text_files = {}
        if self.text_dir.exists() and self.text_dir.is_dir():
            for root, _, files in os.walk(self.text_dir):
                for f in files:
                    file_path = Path(root) / f
                    if file_path.suffix.lower() in valid_cache_exts:
                        text_files[file_path.stem] = file_path

        # Match by stem
        self.pairs = []
        for stem, img_path in image_files.items():
            if stem in text_files:
                self.pairs.append((img_path, text_files[stem]))

        self.pairs.sort(key=lambda x: x[0].name)
        self.size = len(self.pairs)

        if self.size == 0:
            logger.warning(
                "No matched image-text cache pairs found in image_dir '%s' and text_dir '%s'.",
                image_dir,
                text_dir,
            )

    def __len__(self) -> int:
        return self.size

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        img_path, text_path = self.pairs[idx]

        # Load and preprocess raw image
        img = Image.open(img_path).convert("RGB")
        img = img.resize((self.resolution, self.resolution), Image.Resampling.BILINEAR)
        img_np = np.array(img).astype("float32") / 255.0
        img_tensor = torch.from_numpy(img_np).permute(2, 0, 1)  # (3, H, W)

        # Load CLIP text embedding (shape: 77, 1024)
        text_emb = torch.load(text_path, map_location="cpu", weights_only=True)

        return {
            "image": img_tensor,
            "text_embedding": text_emb,
        }


def main() -> None:
    parser = argparse.ArgumentParser(description="DS-JF Encoder Fine-tuning CLI")
    parser.add_argument("--image_dir", type=str, required=True, help="Path to raw training images")
    parser.add_argument(
        "--text_dir", type=str, required=True, help="Path to cached CLIP text embeddings"
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="checkpoints/encoder",
        help="Directory to save checkpoints",
    )
    parser.add_argument(
        "--resolution", type=int, default=1024, help="Image preprocessing resolution"
    )
    parser.add_argument("--batch_size", type=int, default=8, help="Batch size for training")
    parser.add_argument("--lr", type=float, default=5e-5, help="Learning rate")
    parser.add_argument("--epochs", type=int, default=10, help="Number of epochs to train")
    parser.add_argument(
        "--tune_entire_encoder",
        action="store_true",
        help="Tune all encoder params instead of just semantic head",
    )

    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    logger.info("Initializing Encoder Tuning Dataset...")
    dataset = EncoderTuningDataset(args.image_dir, args.text_dir, args.resolution)

    if len(dataset) == 0:
        logger.error("No valid training pairs found. Exiting.")
        sys.exit(1)

    dataloader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, drop_last=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    logger.info("Using device: %s", device)

    # Instantiate encoder (CLIP Vit-H-14 text embed dim is 1024)
    logger.info("Initializing UnifiedDualHeadEncoder with semantic_dim=1024...")
    encoder = UnifiedDualHeadEncoder(semantic_dim=1024)
    encoder.to(device)

    # Loss function
    contrastive_loss_fn = ContrastiveLoss().to(device)

    # Parameter selection
    if args.tune_entire_encoder:
        logger.info("Tuning the entire encoder backbone (trunk + spatial + semantic heads).")
        params_to_optimize = list(encoder.parameters()) + list(contrastive_loss_fn.parameters())
    else:
        logger.info("Tuning the Semantic Head only (freezing trunk and spatial head).")
        # Freeze trunk & spatial head
        for param in encoder.trunk.parameters():
            param.requires_grad = False
        for param in encoder.spatial_head.parameters():
            param.requires_grad = False
        for param in encoder.rvq_layers.parameters():
            param.requires_grad = False

        encoder.semantic_query.requires_grad = True
        for param in encoder.sem_attn.parameters():
            param.requires_grad = True
        for param in encoder.semantic_proj.parameters():
            param.requires_grad = True

        params_to_optimize = (
            [encoder.semantic_query]
            + list(encoder.sem_attn.parameters())
            + list(encoder.semantic_proj.parameters())
            + list(contrastive_loss_fn.parameters())
        )

    optimizer = bnb.optim.AdamW8bit(params_to_optimize, lr=args.lr)  # type: ignore

    logger.info("Starting encoder training loop for %d epochs...", args.epochs)
    for epoch in range(args.epochs):
        encoder.train()
        total_loss = 0.0

        for step, batch in enumerate(dataloader):
            images = batch["image"].to(device)  # (B, 3, H, W)
            text_embs = batch["text_embedding"].to(device)  # (B, 77, 1024)

            optimizer.zero_grad()
            out = encoder(images)
            semantic_features = out["semantic_features"]  # (B, 1024)

            loss = contrastive_loss_fn(semantic_features, text_embs)
            loss.backward()
            optimizer.step()

            total_loss += loss.item()

            if (step + 1) % max(1, len(dataloader) // 5) == 0 or step == len(dataloader) - 1:
                logger.info(
                    "Epoch %d/%d - Step %d/%d - Contrastive Loss: %.4f",
                    epoch + 1,
                    args.epochs,
                    step + 1,
                    len(dataloader),
                    loss.item(),
                )

        avg_loss = total_loss / len(dataloader)
        logger.info("Epoch %d/%d completed. Average Loss: %.4f", epoch + 1, args.epochs, avg_loss)

        # Save checkpoint
        checkpoint_path = os.path.join(args.output_dir, f"encoder_epoch_{epoch + 1}.pt")
        torch.save(encoder.state_dict(), checkpoint_path)
        logger.info("Saved encoder checkpoint to %s", checkpoint_path)

    logger.info("Encoder fine-tuning finished successfully.")


if __name__ == "__main__":
    main()
