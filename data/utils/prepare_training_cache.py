"""CLI tool to pre-compute and cache combined training states (latents + text embeddings)."""

import argparse
import sys

from training.logger import setup_logger

logger = setup_logger("prepare_training_cache")


def main() -> None:
    """Pre-computes and caches training states."""
    parser = argparse.ArgumentParser(description="DS-JF Training Cache Preparation CLI")
    parser.add_argument(
        "--latent_dir", type=str, required=True, help="Directory containing latent cache"
    )
    parser.add_argument(
        "--text_dir", type=str, required=True, help="Directory containing text embedding cache"
    )
    parser.add_argument(
        "--output_dir", type=str, required=True, help="Directory to save combined training cache"
    )

    args = parser.parse_args()

    import os
    from pathlib import Path

    import torch

    logger.info("Combining latent cache %s and text cache %s...", args.latent_dir, args.text_dir)

    latent_dir = Path(args.latent_dir)
    text_dir = Path(args.text_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if not latent_dir.exists() or not latent_dir.is_dir():
        logger.error("Latent directory %s does not exist.", args.latent_dir)
        sys.exit(1)

    if not text_dir.exists() or not text_dir.is_dir():
        logger.error("Text embedding directory %s does not exist.", args.text_dir)
        sys.exit(1)

    valid_exts = {".pt", ".pth", ".safetensors", ".npy"}

    latent_files = {}
    for root, _, files in os.walk(latent_dir):
        for f in files:
            file_path = Path(root) / f
            if file_path.suffix.lower() in valid_exts:
                latent_files[file_path.stem] = file_path

    text_files = {}
    for root, _, files in os.walk(text_dir):
        for f in files:
            file_path = Path(root) / f
            if file_path.suffix.lower() in valid_exts:
                text_files[file_path.stem] = file_path

    # Match them by stem
    matched_stems = set(latent_files.keys()) & set(text_files.keys())
    logger.info("Found %d matched pairs to combine.", len(matched_stems))

    if not matched_stems:
        logger.warning("No matching stems found between latent and text caches.")
        sys.exit(0)

    for stem in sorted(matched_stems):
        latent_file = latent_files[stem]
        text_file = text_files[stem]

        # Load latent
        latent_suffix = latent_file.suffix.lower()
        if latent_suffix in [".pt", ".pth"]:
            latent = torch.load(latent_file, map_location="cpu", weights_only=True)
        elif latent_suffix == ".safetensors":
            from safetensors.torch import load_file

            latent = load_file(str(latent_file))["tensor"]
        elif latent_suffix == ".npy":
            import numpy as np

            latent = torch.from_numpy(np.load(latent_file))
        else:
            logger.warning("Skipping unsupported latent format: %s", latent_file)
            continue

        # Load text embedding
        text_suffix = text_file.suffix.lower()
        if text_suffix in [".pt", ".pth"]:
            text_emb = torch.load(text_file, map_location="cpu", weights_only=True)
        elif text_suffix == ".safetensors":
            from safetensors.torch import load_file

            text_emb = load_file(str(text_file))["tensor"]
        elif text_suffix == ".npy":
            import numpy as np

            text_emb = torch.from_numpy(np.load(text_file))
        else:
            logger.warning("Skipping unsupported text embedding format: %s", text_file)
            continue

        combined_state = {
            "latents": latent.to(dtype=torch.bfloat16),
            "text_embeddings": text_emb.to(dtype=torch.bfloat16),
        }

        out_path = output_dir / f"{stem}.pt"
        torch.save(combined_state, out_path)
        logger.info("Saved combined training cache for %s to %s", stem, out_path)

    logger.info("Training cache preparation finished successfully.")
    sys.exit(0)


if __name__ == "__main__":
    main()
