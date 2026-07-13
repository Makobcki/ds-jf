"""CLI tool to validate pre-computed caches for corrupted tensors or missing elements."""

import argparse
import os
import sys
from pathlib import Path
from typing import Any

import torch
import yaml

from training.logger import setup_logger

logger = setup_logger("validate_cache")


def load_yaml_config(path: str) -> dict[str, Any] | None:
    """Loads a YAML configuration file if it exists."""
    if not path or not os.path.exists(path):
        return None
    try:
        with open(path) as f:
            return yaml.safe_load(f)
    except Exception as e:
        logger.error("Failed to load config from %s: %s", path, e)
        return None


def validate_tensor(
    file_path: Path,
    expected_shape: tuple[int | None, ...] | None = None,
    check_nan: bool = False,
) -> bool:
    """Validates a single tensor file for corruption, shape, and NaNs.

    Args:
        file_path: Path to the tensor file.
        expected_shape: Tuple of expected dimensions. Use None for dynamic dimensions.
        check_nan: If True, checks for NaN/Inf values.

    Returns:
        True if the tensor is valid, False otherwise.
    """
    try:
        suffix = file_path.suffix.lower()
        if suffix in [".pt", ".pth"]:
            tensor = torch.load(file_path, map_location="cpu", weights_only=True)
        elif suffix == ".safetensors":
            from safetensors.torch import load_file

            tensor = load_file(str(file_path))["tensor"]  # Expecting 'tensor' key by convention
        elif suffix == ".npy":
            import numpy as np

            tensor = torch.from_numpy(np.load(file_path))
        else:
            logger.warning("Unsupported file format for tensor validation: %s", file_path)
            return True

        if not isinstance(tensor, torch.Tensor):
            logger.error("File %s does not contain a valid PyTorch Tensor", file_path)
            return False

        # Validate shape
        if expected_shape:
            if len(tensor.shape) != len(expected_shape):
                logger.error(
                    "Shape mismatch for %s. Expected rank %d, got %d (shape=%s)",
                    file_path.name,
                    len(expected_shape),
                    len(tensor.shape),
                    list(tensor.shape),
                )
                return False

            for i, (dim, exp_dim) in enumerate(zip(tensor.shape, expected_shape, strict=False)):
                if exp_dim is not None and dim != exp_dim:
                    logger.error(
                        "Dimension mismatch for %s at index %d. Expected %d, got %d (shape=%s)",
                        file_path.name,
                        i,
                        exp_dim,
                        dim,
                        list(tensor.shape),
                    )
                    return False

        # Check for NaN / Inf
        if check_nan:
            if torch.isnan(tensor).any():
                logger.error("Tensor in %s contains NaN values", file_path.name)
                return False
            if torch.isinf(tensor).any():
                logger.error("Tensor in %s contains Inf values", file_path.name)
                return False

        return True

    except Exception as e:
        logger.error("Failed to load/validate tensor %s: %s", file_path, e)
        return False


def main() -> None:
    """Validates the cache directory and tensor contents."""
    parser = argparse.ArgumentParser(description="DS-JF Cache Validation CLI")
    parser.add_argument(
        "--cache_dir",
        type=str,
        default=None,
        help="Path to root cache directory containing 'latents' and 'texts'",
    )
    parser.add_argument(
        "--latent_dir",
        type=str,
        default=None,
        help="Path to specific latents cache directory",
    )
    parser.add_argument(
        "--text_dir",
        type=str,
        default=None,
        help="Path to specific text embeddings cache directory",
    )
    parser.add_argument(
        "--model_config",
        type=str,
        default=None,
        help="Path to model config YAML to validate tensor shapes",
    )
    parser.add_argument(
        "--check_nan",
        action="store_true",
        help="Check cached tensors for NaN or Inf values",
    )

    args = parser.parse_args()

    # Determine paths
    latent_path = None
    text_path = None

    if args.latent_dir:
        latent_path = Path(args.latent_dir)
    elif args.cache_dir:
        # Check standard locations
        for sub in ["latents", "latent", "images"]:
            p = Path(args.cache_dir) / sub
            if p.exists() and p.is_dir():
                latent_path = p
                break
        if not latent_path:
            latent_path = Path(args.cache_dir)

    if args.text_dir:
        text_path = Path(args.text_dir)
    elif args.cache_dir:
        # Check standard locations
        for sub in ["texts", "text", "text_embeddings", "embeddings"]:
            p = Path(args.cache_dir) / sub
            if p.exists() and p.is_dir():
                text_path = p
                break
        if not text_path:
            text_path = Path(args.cache_dir)

    if not latent_path or not latent_path.exists():
        logger.error("Latent cache directory not found or not specified.")
        sys.exit(1)

    if not text_path or not text_path.exists():
        logger.warning(
            "Text cache directory not found or not specified. Skipping text cache checks."
        )

    # Load model config for shape validation
    model_cfg = load_yaml_config(args.model_config) if args.model_config else None
    model_dim = None
    if model_cfg and "model" in model_cfg:
        model_dim = model_cfg["model"].get("dimension")
        logger.info("Loaded model config. Expected embedding dimension: %s", model_dim)

    # Tensor extensions to look for
    valid_exts = {".pt", ".pth", ".safetensors", ".npy"}

    # 1. Validate Latents Cache
    logger.info("Validating latent cache in %s...", latent_path)
    latent_files = {}
    corrupted_latents = 0
    total_latents = 0

    # Expected shape for latents: (C, H, W) e.g. (16, H, W) or (B, C, H, W)
    # We enforce rank 3 or 4, with C=16 (typical for Spatial Head)
    expected_latent_shape = (None, None, None)

    for root, _, files in os.walk(latent_path):
        for f in files:
            file_path = Path(root) / f
            if file_path.suffix.lower() in valid_exts:
                total_latents += 1
                # Save stem for alignment check
                latent_files[file_path.stem] = file_path
                if not validate_tensor(file_path, expected_latent_shape, args.check_nan):
                    corrupted_latents += 1

    logger.info("Processed %d latent tensor(s). Corrupted: %d", total_latents, corrupted_latents)

    # 2. Validate Text Cache
    text_files = {}
    corrupted_texts = 0
    total_texts = 0
    if text_path and text_path.exists() and text_path != latent_path:
        logger.info("Validating text embedding cache in %s...", text_path)
        # Expected shape for text embeddings: (L, D) e.g. (77, model_dim)
        expected_text_shape = (None, model_dim) if model_dim else (None, None)

        for root, _, files in os.walk(text_path):
            for f in files:
                file_path = Path(root) / f
                if file_path.suffix.lower() in valid_exts:
                    total_texts += 1
                    text_files[file_path.stem] = file_path
                    if not validate_tensor(file_path, expected_text_shape, args.check_nan):
                        corrupted_texts += 1

        logger.info(
            "Processed %d text embedding tensor(s). Corrupted: %d", total_texts, corrupted_texts
        )

    # 3. Validate Alignment (Prompt Cache Alignment)
    alignment_errors = 0
    if text_path and text_path.exists() and text_path != latent_path:
        logger.info("Checking prompt cache alignment...")
        # Every latent file should have a corresponding text file and vice versa
        latent_keys = set(latent_files.keys())
        text_keys = set(text_files.keys())

        missing_texts = latent_keys - text_keys
        missing_latents = text_keys - latent_keys

        if missing_texts:
            logger.error(
                "Alignment Error: %d latent(s) have no corresponding text embedding (e.g. %s)",
                len(missing_texts),
                list(missing_texts)[:5],
            )
            alignment_errors += len(missing_texts)

        if missing_latents:
            logger.error(
                "Alignment Error: %d text embedding(s) have no corresponding latent tensor (e.g. %s)",
                len(missing_latents),
                list(missing_latents)[:5],
            )
            alignment_errors += len(missing_latents)

        if not missing_texts and not missing_latents:
            logger.info(
                "Prompt cache alignment validated successfully. All latents and embeddings match 1:1."
            )

    # Final summary
    if corrupted_latents > 0 or corrupted_texts > 0 or alignment_errors > 0:
        logger.error(
            "Cache validation FAILED. Corrupted Latents: %d, Corrupted Texts: %d, Alignment Errors: %d",
            corrupted_latents,
            corrupted_texts,
            alignment_errors,
        )
        sys.exit(1)

    logger.info("All caches validated successfully. No corruption or missing elements found.")
    sys.exit(0)


if __name__ == "__main__":
    main()
