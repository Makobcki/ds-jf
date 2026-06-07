"""Unit tests for cache validation."""

import sys
from pathlib import Path
from unittest.mock import patch

import pytest
import torch

from data.utils.validate_cache import main, validate_tensor


def test_validate_tensor_pt(tmp_path: Path) -> None:
    """Verifies validation of PyTorch tensor files."""
    file_path = tmp_path / "tensor.pt"

    # Valid tensor
    tensor = torch.randn(16, 128, 128)
    torch.save(tensor, file_path)
    assert validate_tensor(file_path, expected_shape=(16, 128, 128)) is True
    assert validate_tensor(file_path, expected_shape=(None, None, None)) is True

    # Shape mismatch
    assert validate_tensor(file_path, expected_shape=(16, 64, 64)) is False
    assert validate_tensor(file_path, expected_shape=(16, 128)) is False

    # NaN / Inf detection
    tensor_nan = tensor.clone()
    tensor_nan[0, 0, 0] = float("nan")
    torch.save(tensor_nan, file_path)
    assert validate_tensor(file_path, expected_shape=(16, 128, 128), check_nan=True) is False
    assert validate_tensor(file_path, expected_shape=(16, 128, 128), check_nan=False) is True


def test_validate_cache_cli_success(tmp_path: Path) -> None:
    """Tests the full CLI validation on a valid cache directory structure."""
    latents_dir = tmp_path / "latents"
    texts_dir = tmp_path / "texts"
    latents_dir.mkdir()
    texts_dir.mkdir()

    # Create matching files
    latent_data = torch.randn(16, 64, 64)
    text_data = torch.randn(77, 1024)

    for i in range(3):
        name = f"sample_{i}"
        torch.save(latent_data, latents_dir / f"{name}.pt")
        torch.save(text_data, texts_dir / f"{name}.pt")

    # Call main via CLI emulation
    test_args = [
        "validate_cache",
        "--latent_dir",
        str(latents_dir),
        "--text_dir",
        str(texts_dir),
    ]

    with patch.object(sys, "argv", test_args):
        with pytest.raises(SystemExit) as excinfo:
            main()
        assert excinfo.value.code == 0


def test_validate_cache_cli_alignment_failure(tmp_path: Path) -> None:
    """Tests that missing elements in cache triggers exit code 1 (failure)."""
    latents_dir = tmp_path / "latents"
    texts_dir = tmp_path / "texts"
    latents_dir.mkdir()
    texts_dir.mkdir()

    # Create unaligned files
    torch.save(torch.randn(16, 64, 64), latents_dir / "sample_0.pt")
    torch.save(torch.randn(77, 1024), texts_dir / "sample_1.pt")

    test_args = [
        "validate_cache",
        "--latent_dir",
        str(latents_dir),
        "--text_dir",
        str(texts_dir),
    ]

    with patch.object(sys, "argv", test_args):
        with pytest.raises(SystemExit) as excinfo:
            main()
        assert excinfo.value.code == 1


def test_validate_cache_cli_shape_failure(tmp_path: Path) -> None:
    """Tests that dimension mismatch triggers exit code 1 (failure)."""
    latents_dir = tmp_path / "latents"
    texts_dir = tmp_path / "texts"
    latents_dir.mkdir()
    texts_dir.mkdir()

    # Create config file
    config_file = tmp_path / "model_config.yaml"
    with open(config_file, "w") as f:
        f.write("model:\n  dimension: 1024\n")

    torch.save(torch.randn(16, 64, 64), latents_dir / "sample.pt")
    # Text dimension is 512, but model expects 1024
    torch.save(torch.randn(77, 512), texts_dir / "sample.pt")

    test_args = [
        "validate_cache",
        "--latent_dir",
        str(latents_dir),
        "--text_dir",
        str(texts_dir),
        "--model_config",
        str(config_file),
    ]

    with patch.object(sys, "argv", test_args):
        with pytest.raises(SystemExit) as excinfo:
            main()
        assert excinfo.value.code == 1
