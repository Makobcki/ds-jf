import os
import typing
from pathlib import Path

import torch
import torch.distributed as dist
from torch.utils.data import DataLoader, Dataset
from torch.utils.data.distributed import DistributedSampler


class DualSpaceDataset(Dataset):
    def __init__(
        self, latent_dir: str, text_cache_path: str, dtype: torch.dtype = torch.float32
    ) -> None:
        self.latent_dir = Path(latent_dir)
        self.text_dir = Path(text_cache_path)
        self.dtype = dtype

        # Get all .pt files in latent dir
        self.samples = sorted([f.name for f in self.latent_dir.glob("*.pt")])
        if not self.samples:
            # Maybe there are no .pt files, let's just use what's there
            self.samples = sorted(os.listdir(latent_dir))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        sample_name = self.samples[idx]

        latent_path = self.latent_dir / sample_name
        text_path = self.text_dir / sample_name

        try:
            latents = torch.load(latent_path, map_location="cpu").to(self.dtype)
            text_embeddings = torch.load(text_path, map_location="cpu").to(self.dtype)
        except Exception:
            # Fallback for robustness if file missing or corrupted
            latents = torch.zeros((16, 128, 128), dtype=self.dtype)
            text_embeddings = torch.zeros((77, 1024), dtype=self.dtype)

        # Add a dimension if needed, or assume they are pre-processed
        if latents.ndim == 4:
            latents = latents.squeeze(0)
        if text_embeddings.ndim == 3:
            text_embeddings = text_embeddings.squeeze(0)

        return {"latents": latents, "text_embeddings": text_embeddings}


class DualSpaceDataLoader(DataLoader):
    def __init__(
        self,
        dataset: Dataset,
        batch_size: int = 1,
        num_workers: int = 0,
        pin_memory: bool = False,
        shuffle: bool = True,
    ) -> None:
        self.dataset = dataset
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.pin_memory = pin_memory

        if dist.is_initialized():
            self.sampler = DistributedSampler(
                dataset, num_replicas=dist.get_world_size(), rank=dist.get_rank(), shuffle=shuffle
            )
            super().__init__(
                dataset,
                batch_size=batch_size,
                sampler=self.sampler,
                num_workers=num_workers,
                pin_memory=pin_memory,
            )
        else:
            self.sampler = None  # type: ignore
            super().__init__(
                dataset,
                batch_size=batch_size,
                shuffle=shuffle,
                num_workers=num_workers,
                pin_memory=pin_memory,
            )


class SingleBatchDataLoader:
    def __init__(self, batch: typing.Any, total_steps: int) -> None:
        self.batch = batch
        self.total_steps = total_steps
        self.current_step = 0

    def __iter__(self) -> typing.Self:
        self.current_step = 0
        return self

    def __next__(self) -> typing.Any:
        if self.current_step >= self.total_steps:
            raise StopIteration
        self.current_step += 1
        return self.batch

    def __len__(self) -> int:
        return self.total_steps
