"""Unit tests for FSDP integration in BaseFlowTrainer and DistillationTrainer."""

from unittest.mock import MagicMock, patch

import pytest
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from training.trainers.base_trainer import BaseFlowTrainer
from training.trainers.distillation_trainer import DistillationTrainer


class DummyDataset(Dataset):
    def __len__(self) -> int:
        return 4

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        return {
            "latents": torch.randn(4, 8, 8),
            "text_embeddings": torch.randn(10, 128),
        }


@pytest.fixture
def dummy_dataloader() -> DataLoader:
    return DataLoader(DummyDataset(), batch_size=2)


@patch("torch.distributed.is_initialized", return_value=True)
def test_base_trainer_fsdp_wrapping(mock_is_init, dummy_dataloader) -> None:
    """Verifies that BaseFlowTrainer wraps the model in FSDP when distributed is initialized."""
    model = nn.Linear(10, 10)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    cfm = MagicMock()

    # Mock FSDP to avoid real distributed dependency errors
    with patch("torch.distributed.fsdp.FullyShardedDataParallel") as mock_fsdp:
        mock_wrapped_model = MagicMock(spec=nn.Module)
        mock_wrapped_model.parameters.return_value = [torch.nn.Parameter(torch.randn(5))]
        mock_fsdp.return_value = mock_wrapped_model

        trainer = BaseFlowTrainer(
            model=model,
            dataloader=dummy_dataloader,
            optimizer=optimizer,
            cfm=cfm,
        )

        # Ensure FSDP was called
        mock_fsdp.assert_called_once()
        assert trainer.model == mock_wrapped_model
        # Ensure optimizer is updated to use FSDP wrapped parameters
        assert trainer.optimizer != optimizer
        assert trainer.optimizer.__class__ == torch.optim.Adam


@patch("torch.distributed.is_initialized", return_value=True)
def test_distillation_trainer_fsdp_wrapping(mock_is_init, dummy_dataloader) -> None:
    """Verifies that DistillationTrainer wraps student and discriminator in FSDP."""
    student = nn.Linear(10, 10)
    teacher = nn.Linear(10, 10)
    discriminator = nn.Linear(10, 10)

    opt_g = torch.optim.Adam(student.parameters(), lr=0.01)
    opt_d = torch.optim.Adam(discriminator.parameters(), lr=0.01)

    perceptual = MagicMock()
    adversarial = MagicMock()
    reward = MagicMock()

    # Mock FSDP
    with patch("torch.distributed.fsdp.FullyShardedDataParallel") as mock_fsdp:
        mock_wrapped_student = MagicMock(spec=nn.Module)
        mock_wrapped_student.parameters.return_value = [torch.nn.Parameter(torch.randn(5))]

        mock_wrapped_disc = MagicMock(spec=nn.Module)
        mock_wrapped_disc.parameters.return_value = [torch.nn.Parameter(torch.randn(5))]

        # Return student then discriminator wrapped instances
        mock_fsdp.side_effect = [mock_wrapped_student, mock_wrapped_disc]

        trainer = DistillationTrainer(
            student_model=student,
            teacher_model=teacher,
            discriminator=discriminator,
            dataloader=dummy_dataloader,
            optimizer_g=opt_g,
            optimizer_d=opt_d,
            perceptual_loss_fn=perceptual,
            adversarial_loss_fn=adversarial,
            reward_loss_fn=reward,
        )

        assert mock_fsdp.call_count == 2
        assert trainer.student == mock_wrapped_student
        assert trainer.discriminator == mock_wrapped_disc
        assert trainer.optimizer_g != opt_g
        assert trainer.optimizer_d != opt_d
