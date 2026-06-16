"""Unit tests for cache preparation and dataset loading pipeline."""

import json
import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
import torch
from PIL import Image

from data.dataloader import DualSpaceDataset
from data.utils.prepare_dataset import main as prepare_dataset_main
from data.utils.prepare_text_cache import main as prepare_text_cache_main
from data.utils.prepare_training_cache import main as prepare_training_cache_main


def test_prepare_dataset_cli(tmp_path: Path) -> None:
    """Tests that prepare_dataset extracts latents and saves them."""
    image_dir = tmp_path / "images"
    image_dir.mkdir()
    output_dir = tmp_path / "latents"

    # Create dummy images
    for i in range(3):
        img = Image.new("RGB", (128, 128), color=(i * 10, i * 10, i * 10))
        img.save(image_dir / f"image_{i}.png")

    # Mock UnifiedDualHeadEncoder
    mock_encoder_instance = MagicMock()
    mock_encoder_instance.return_value = {
        "spatial_features": torch.randn(3, 16, 32, 32),
        "semantic_features": torch.randn(3, 512),
        "quantization_loss": torch.tensor(0.0),
    }

    test_args = [
        "ds-prepare-latents",
        "--image_dir",
        str(image_dir),
        "--output_dir",
        str(output_dir),
        "--resolution",
        "128",
        "--batch_size",
        "8",
    ]

    with (
        patch(
            "models.backbones.encoder.UnifiedDualHeadEncoder", return_value=mock_encoder_instance
        ),
        patch.object(sys, "argv", test_args),
    ):
        with pytest.raises(SystemExit) as excinfo:
            prepare_dataset_main()
        assert excinfo.value.code == 0

    # Verify output files
    assert output_dir.exists()
    for i in range(3):
        out_file = output_dir / f"image_{i}.pt"
        assert out_file.exists()
        loaded = torch.load(out_file, map_location="cpu", weights_only=True)
        assert loaded.shape == (16, 32, 32)
        assert loaded.dtype == torch.bfloat16


def test_prepare_text_cache_cli_json(tmp_path: Path) -> None:
    """Tests that prepare_text_cache parses JSON metadata and saves CLIP embeddings."""
    metadata_file = tmp_path / "metadata.json"
    output_dir = tmp_path / "text"

    # Create metadata
    metadata_data = {
        "image_0": "A beautiful sunset over the mountains",
        "image_1": "A cute cat playing with yarn",
        "image_2": "A sleek sports car on a racetrack",
    }
    with open(metadata_file, "w") as f:
        json.dump(metadata_data, f)

    # Mock AutoTokenizer and CLIPTextModel
    mock_tokenizer = MagicMock()
    mock_tokenizer.return_value = {
        "input_ids": torch.ones(1, 77, dtype=torch.long),
        "attention_mask": torch.ones(1, 77, dtype=torch.long),
    }
    mock_model = MagicMock()
    mock_output = MagicMock()
    mock_output.last_hidden_state = torch.randn(1, 77, 1024)
    mock_model.return_value = mock_output

    test_args = [
        "ds-prepare-text-cache",
        "--metadata_path",
        str(metadata_file),
        "--output_dir",
        str(output_dir),
        "--model_name",
        "mock-clip-vit",
    ]

    with (
        patch("transformers.AutoTokenizer.from_pretrained", return_value=mock_tokenizer),
        patch("transformers.CLIPTextModel.from_pretrained", return_value=mock_model),
        patch.object(sys, "argv", test_args),
    ):
        with pytest.raises(SystemExit) as excinfo:
            prepare_text_cache_main()
        assert excinfo.value.code == 0

    # Verify output files
    assert output_dir.exists()
    for i in range(3):
        out_file = output_dir / f"image_{i}.pt"
        assert out_file.exists()
        loaded = torch.load(out_file, map_location="cpu", weights_only=True)
        assert loaded.shape == (77, 1024)
        assert loaded.dtype == torch.bfloat16


def test_dual_space_dataset_loading(tmp_path: Path) -> None:
    """Verifies that DualSpaceDataset aligns and loads matched pairs correctly."""
    latent_dir = tmp_path / "latents"
    text_dir = tmp_path / "text"
    latent_dir.mkdir()
    text_dir.mkdir()

    # Create matching and unmatching files
    latent_data = torch.randn(16, 32, 32)
    text_data = torch.randn(77, 1024)

    # 1:1 Matched
    torch.save(latent_data, latent_dir / "sample_0.pt")
    torch.save(text_data, text_dir / "sample_0.pt")

    # Unmatched
    torch.save(latent_data, latent_dir / "only_latent.pt")
    torch.save(text_data, text_dir / "only_text.pt")

    # Initialize Dataset
    dataset = DualSpaceDataset(
        latent_dir=str(latent_dir),
        text_cache_path=str(text_dir),
        resolution=256,
    )

    # Should only match "sample_0"
    assert len(dataset) == 1

    item = dataset[0]
    assert "latents" in item
    assert "text_embeddings" in item
    assert "metadata" in item

    assert item["latents"].shape == (16, 32, 32)
    assert item["latents"].dtype == torch.bfloat16
    assert item["text_embeddings"].shape == (77, 1024)
    assert item["text_embeddings"].dtype == torch.bfloat16
    assert item["metadata"]["idx"] == 0
    assert item["metadata"]["resolution"] == 256
    assert "sample_0" in item["metadata"]["latent_file"]


def test_prepare_training_cache_cli(tmp_path: Path) -> None:
    """Tests that prepare_training_cache combines latent and text caches."""
    latent_dir = tmp_path / "latents"
    text_dir = tmp_path / "text"
    output_dir = tmp_path / "combined"
    latent_dir.mkdir()
    text_dir.mkdir()

    # Create dummy data
    latent_data = torch.randn(16, 32, 32)
    text_data = torch.randn(77, 1024)

    # Save matching files
    torch.save(latent_data, latent_dir / "sample_0.pt")
    torch.save(text_data, text_dir / "sample_0.pt")

    # Save mismatching files
    torch.save(latent_data, latent_dir / "only_latent.pt")
    torch.save(text_data, text_dir / "only_text.pt")

    test_args = [
        "ds-prepare-training-cache",
        "--latent_dir",
        str(latent_dir),
        "--text_dir",
        str(text_dir),
        "--output_dir",
        str(output_dir),
    ]

    with patch.object(sys, "argv", test_args):
        with pytest.raises(SystemExit) as excinfo:
            prepare_training_cache_main()
        assert excinfo.value.code == 0

    # Verify combined files
    assert output_dir.exists()
    out_file = output_dir / "sample_0.pt"
    assert out_file.exists()

    # Load combined
    loaded = torch.load(out_file, map_location="cpu", weights_only=True)
    assert "latents" in loaded
    assert "text_embeddings" in loaded
    assert loaded["latents"].shape == (16, 32, 32)
    assert loaded["latents"].dtype == torch.bfloat16
    assert loaded["text_embeddings"].shape == (77, 1024)
    assert loaded["text_embeddings"].dtype == torch.bfloat16

    # Verify that unmatched stems are not combined
    assert not (output_dir / "only_latent.pt").exists()
    assert not (output_dir / "only_text.pt").exists()
