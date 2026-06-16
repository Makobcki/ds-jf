"""Unit tests for DistributedSampler integration in DualSpaceDataLoader."""

from pathlib import Path
from unittest.mock import patch

import torch
from torch.utils.data.distributed import DistributedSampler

from data.dataloader import DualSpaceDataLoader, DualSpaceDataset


def test_dataloader_sampler_resolution(tmp_path: Path) -> None:
    """Verifies that DistributedSampler is instantiated when torch.distributed is initialized."""
    latent_dir = tmp_path / "latents"
    text_dir = tmp_path / "texts"
    latent_dir.mkdir()
    text_dir.mkdir()

    # Save a dummy data pair
    torch.save(torch.randn(4, 8, 8), latent_dir / "sample_0.pt")
    torch.save(torch.randn(10, 128), text_dir / "sample_0.pt")
    torch.save(torch.randn(4, 8, 8), latent_dir / "sample_1.pt")
    torch.save(torch.randn(10, 128), text_dir / "sample_1.pt")

    dataset = DualSpaceDataset(str(latent_dir), str(text_dir))

    # Case 1: Non-distributed environment
    with patch("torch.distributed.is_initialized", return_value=False):
        loader_non_dist = DualSpaceDataLoader(dataset, batch_size=1, shuffle=True)
        assert not isinstance(loader_non_dist.sampler, DistributedSampler)

    # Case 2: Distributed environment
    with (
        patch("torch.distributed.is_initialized", return_value=True),
        patch("torch.distributed.get_world_size", return_value=2),
        patch("torch.distributed.get_rank", return_value=0),
    ):
        loader_dist = DualSpaceDataLoader(dataset, batch_size=1, shuffle=True)
        assert isinstance(loader_dist.sampler, DistributedSampler)
        assert loader_dist.sampler.num_replicas == 2
        assert loader_dist.sampler.rank == 0
        assert loader_dist.sampler.shuffle is True
