"""Unit tests for the encoder fine-tuning pipeline."""

import sys
from pathlib import Path
from unittest.mock import patch

import torch
from PIL import Image

from scripts.train_encoder import main as train_encoder_main


def test_train_encoder_cli(tmp_path: Path) -> None:
    """Tests that train_encoder.py runs successfully and saves checkpoints."""
    torch.set_default_device("cpu")
    image_dir = tmp_path / "images"
    image_dir.mkdir()
    text_dir = tmp_path / "text"
    text_dir.mkdir()
    output_dir = tmp_path / "checkpoints"

    # Create dummy images and text embeddings
    for i in range(3):
        stem = f"sample_{i}"
        # Save image
        img = Image.new("RGB", (32, 32), color=(i * 10, i * 10, i * 10))
        img.save(image_dir / f"{stem}.png")

        # Save text embedding (shape: 77, 1024)
        torch.save(torch.randn(77, 1024), text_dir / f"{stem}.pt")

    # Command line arguments for CLI testing
    test_args = [
        "train_encoder",
        "--image_dir",
        str(image_dir),
        "--text_dir",
        str(text_dir),
        "--output_dir",
        str(output_dir),
        "--resolution",
        "32",
        "--batch_size",
        "2",
        "--epochs",
        "2",
        "--lr",
        "1e-3",
    ]

    with patch.object(sys, "argv", test_args):
        train_encoder_main()

    # Check that checkpoints were saved
    assert output_dir.exists()
    assert (output_dir / "encoder_epoch_1.pt").exists()
    assert (output_dir / "encoder_epoch_2.pt").exists()
