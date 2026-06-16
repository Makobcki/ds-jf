"""Unit tests for WebDataset streaming in prepare_dataset.py."""

import sys
import tarfile
from io import BytesIO
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
import torch
from PIL import Image

from data.utils.prepare_dataset import main


def create_dummy_webdataset(tar_path: Path) -> None:
    """Creates a temporary tar archive containing dummy WebDataset samples."""
    with tarfile.open(tar_path, "w") as tar:
        for i in range(3):
            # Create a dummy image
            img_data = np.random.randint(0, 255, (64, 64, 3), dtype=np.uint8)
            img = Image.fromarray(img_data)

            # Save to BytesIO
            img_io = BytesIO()
            img.save(img_io, format="JPEG")
            img_bytes = img_io.getvalue()

            # Create tar info for the image file
            tarinfo_img = tarfile.TarInfo(name=f"sample_{i}.jpg")
            tarinfo_img.size = len(img_bytes)
            tar.addfile(tarinfo_img, BytesIO(img_bytes))

            # Create tar info for the text file
            txt_bytes = f"This is caption {i}".encode()
            tarinfo_txt = tarfile.TarInfo(name=f"sample_{i}.txt")
            tarinfo_txt.size = len(txt_bytes)
            tar.addfile(tarinfo_txt, BytesIO(txt_bytes))


def test_prepare_dataset_webdataset(tmp_path: Path) -> None:
    """Verifies prepare_dataset.py correctly processes a WebDataset input."""
    tar_path = tmp_path / "dataset.tar"
    create_dummy_webdataset(tar_path)

    output_dir = tmp_path / "latents"

    # We mock out UnifiedDualHeadEncoder forward pass to avoid loading large weights
    # or failing due to checkpoint mismatch
    mock_encoder_instance = torch.nn.Module()
    # UnifiedDualHeadEncoder returns a dict with 'spatial_features'
    # For batch size B, C_s=64, H=8, W=8
    mock_encoder_instance.forward = lambda x: {
        "spatial_features": torch.randn(x.shape[0], 64, 8, 8)
    }
    mock_encoder_instance.load_state_dict = lambda *args, **kwargs: None

    # Call main with the mocked CLI arguments and mocked encoder
    test_args = [
        "prepare_dataset",
        "--webdataset",
        str(tar_path),
        "--output_dir",
        str(output_dir),
        "--resolution",
        "64",
        "--batch_size",
        "2",
    ]

    with (
        patch.object(sys, "argv", test_args),
        patch(
            "models.backbones.encoder.UnifiedDualHeadEncoder", return_value=mock_encoder_instance
        ),
    ):
        with pytest.raises(SystemExit) as excinfo:
            main()
        assert excinfo.value.code == 0

    # Verify output latent files exist and have the correct name stems
    for i in range(3):
        latent_file = output_dir / f"sample_{i}.pt"
        assert latent_file.exists()
        latent_data = torch.load(latent_file, map_location="cpu", weights_only=True)
        assert latent_data.shape == (64, 8, 8)
        assert latent_data.dtype == torch.bfloat16
