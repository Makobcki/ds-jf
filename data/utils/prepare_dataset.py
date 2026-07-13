"""CLI tool to pre-compute and cache image latents using the Spatial Head."""

import argparse
import sys
from typing import Any

import torch

from training.logger import setup_logger

logger = setup_logger("prepare_dataset")


def _process_and_save_batch(
    batch_images: list[torch.Tensor],
    batch_keys: list[str],
    encoder: torch.nn.Module,
    device: str,
    output_dir: Any,
) -> None:
    """Helper to process a batch of images and save their latents."""
    import torch

    batch_tensors = torch.stack(batch_images).to(device)  # (B, 3, H, W)
    with torch.no_grad():
        out = encoder(batch_tensors)
        spatial_features = out["spatial_features"].cpu()  # (B, C_s, H_latent, W_latent)

    for key, latent in zip(batch_keys, spatial_features, strict=False):
        # Save format: shape (C_s, H_latent, W_latent) as bfloat16
        out_path = output_dir / f"{key}.pt"
        torch.save(latent.to(dtype=torch.bfloat16), out_path)
        logger.info("Saved latent cache to %s (shape: %s)", out_path, list(latent.shape))


def main() -> None:
    """Pre-computes and caches image latents."""
    parser = argparse.ArgumentParser(description="DS-JF Latent Preparation CLI")
    parser.add_argument(
        "--image_dir", type=str, default=None, help="Path to input images directory"
    )
    parser.add_argument(
        "--webdataset", type=str, default=None, help="Path to WebDataset tar file(s)"
    )
    parser.add_argument(
        "--output_dir", type=str, required=True, help="Directory to save cached latents"
    )
    parser.add_argument("--resolution", type=int, default=1024, help="Target image resolution")
    parser.add_argument(
        "--batch_size", type=int, default=8, help="Batch size for latent extraction"
    )

    args = parser.parse_args()

    if not args.image_dir and not args.webdataset:
        logger.error("Either --image_dir or --webdataset must be specified.")
        sys.exit(1)

    import os
    from pathlib import Path

    import numpy as np
    import torch
    from PIL import Image

    from models.backbones.encoder import UnifiedDualHeadEncoder

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    logger.info("Using device: %s", device)

    # Initialize the encoder
    encoder = UnifiedDualHeadEncoder(semantic_dim=512)
    if os.path.exists("checkpoints/encoder.pt"):
        logger.info("Loading pre-trained encoder weights from checkpoints/encoder.pt...")
        encoder.load_state_dict(torch.load("checkpoints/encoder.pt", map_location="cpu"))
    encoder.to(device)
    encoder.eval()

    if args.webdataset:
        import webdataset as wds

        logger.info("Streaming from WebDataset: %s", args.webdataset)
        dataset = wds.WebDataset(args.webdataset, shardshuffle=False).decode("pil")  # type: ignore

        batch_images = []
        batch_keys = []

        for sample in dataset:
            key = sample.get("__key__", "unknown")
            img = None
            for ext in ["jpg", "png", "jpeg", "webp", "bmp"]:
                if ext in sample:
                    img = sample[ext]
                    break

            if img is None:
                continue

            try:
                img = img.convert("RGB")
                img = img.resize((args.resolution, args.resolution), Image.Resampling.BILINEAR)
                img_np = (np.array(img).astype("float32") / 255.0) * 2.0 - 1.0
                img_tensor = torch.from_numpy(img_np).permute(2, 0, 1)  # (3, H, W)
                batch_images.append(img_tensor)
                batch_keys.append(key)

                if len(batch_images) == args.batch_size:
                    _process_and_save_batch(batch_images, batch_keys, encoder, device, output_dir)
                    batch_images = []
                    batch_keys = []
            except Exception as e:
                logger.error("Failed to process WebDataset sample %s: %s", key, e)

        if batch_images:
            _process_and_save_batch(batch_images, batch_keys, encoder, device, output_dir)

    else:
        logger.info("Starting latent preparation for images in %s...", args.image_dir)
        image_dir = Path(args.image_dir)
        if not image_dir.exists() or not image_dir.is_dir():
            logger.error("Image directory %s does not exist or is not a directory.", args.image_dir)
            sys.exit(1)

        valid_exts = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}
        image_paths = []
        for root, _, files in os.walk(image_dir):
            for f in files:
                p = Path(root) / f
                if p.suffix.lower() in valid_exts:
                    image_paths.append(p)

        if not image_paths:
            logger.error("No valid images found in %s.", args.image_dir)
            sys.exit(1)

        logger.info("Found %d images to process.", len(image_paths))

        # Process in batches
        for i in range(0, len(image_paths), args.batch_size):
            batch_paths = image_paths[i : i + args.batch_size]
            batch_images = []
            batch_keys = []

            for path in batch_paths:
                try:
                    img = Image.open(path).convert("RGB")
                    img = img.resize((args.resolution, args.resolution), Image.Resampling.BILINEAR)
                    img_np = (np.array(img).astype("float32") / 255.0) * 2.0 - 1.0
                    img_tensor = torch.from_numpy(img_np).permute(2, 0, 1)  # (3, H, W)
                    batch_images.append(img_tensor)
                    batch_keys.append(path.stem)
                except Exception as e:
                    logger.error("Failed to load/preprocess image %s: %s", path, e)

            if not batch_images:
                continue

            _process_and_save_batch(batch_images, batch_keys, encoder, device, output_dir)

    logger.info("Latent cache preparation finished successfully.")
    sys.exit(0)


if __name__ == "__main__":
    main()
