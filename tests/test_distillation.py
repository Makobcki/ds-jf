"""Unit tests for adversarial distillation and preference reward tuning."""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from training.losses.adversarial import PatchDiscriminator, PatchDiscriminatorLoss
from training.losses.reward import RewardLoss
from training.trainers.distillation_trainer import DistillationTrainer


class MockDataset(Dataset):
    """Simple dataset for testing DistillationTrainer."""

    def __init__(self, size: int = 10, channels: int = 16, h: int = 32, w: int = 32) -> None:
        self.size = size
        self.latents = torch.randn(size, channels, h, w)
        self.text_embeddings = torch.randn(size, 77, 1024)

    def __len__(self) -> int:
        return self.size

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        return {
            "latents": self.latents[idx],
            "text_embeddings": self.text_embeddings[idx],
        }


class MockStudentTeacher(nn.Module):
    """Simple mock student/teacher model."""

    def __init__(self, in_channels: int = 16) -> None:
        super().__init__()
        self.conv = nn.Conv2d(in_channels, in_channels, kernel_size=3, padding=1)

    def forward(self, x: torch.Tensor, t: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        # Simple velocity field prediction simulation
        return self.conv(x)


def test_reward_loss_forward_backward() -> None:
    """Verifies that RewardLoss computes loss and correctly propagates gradients."""
    batch_size = 2
    c, h, w = 16, 32, 32
    generated_latents = torch.randn(batch_size, c, h, w, requires_grad=True)
    text_embeddings = torch.randn(batch_size, 77, 1024)

    reward_loss_fn = RewardLoss()
    loss = reward_loss_fn(generated_latents, text_embeddings)

    assert loss.ndim == 0, "Loss should be a scalar tensor"
    assert not torch.isnan(loss), "Reward loss is NaN"

    loss.backward()
    assert generated_latents.grad is not None, "Gradient was not backpropagated to inputs"
    assert not torch.isnan(generated_latents.grad).any(), "NaN detected in gradients"


def test_patch_discriminator_and_hinge_loss() -> None:
    """Tests PatchDiscriminator forward pass and its hinge loss computations."""
    batch_size = 2
    c, h, w = 16, 32, 32
    real = torch.randn(batch_size, c, h, w)
    fake = torch.randn(batch_size, c, h, w, requires_grad=True)

    discriminator = PatchDiscriminator(in_channels=c, ndf=32)
    adv_loss_fn = PatchDiscriminatorLoss()

    # Compute discriminator loss
    d_loss = adv_loss_fn.compute_d_loss(discriminator, real, fake)
    assert d_loss.ndim == 0
    assert not torch.isnan(d_loss)

    # Compute generator loss
    g_loss = adv_loss_fn.compute_g_loss(discriminator, fake)
    assert g_loss.ndim == 0
    assert not torch.isnan(g_loss)


def test_distillation_trainer_epoch() -> None:
    """Tests a single training epoch execution of the DistillationTrainer."""
    batch_size = 2
    c, h, w = 16, 32, 32

    dataset = MockDataset(size=4, channels=c, h=h, w=w)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=False)

    student = MockStudentTeacher(in_channels=c)
    teacher = MockStudentTeacher(in_channels=c)
    discriminator = PatchDiscriminator(in_channels=c, ndf=32)

    optimizer_g = torch.optim.Adam(student.parameters(), lr=1e-4)
    optimizer_d = torch.optim.Adam(discriminator.parameters(), lr=1e-4)

    perceptual_loss_fn = nn.MSELoss()
    adv_loss_fn = PatchDiscriminatorLoss()
    reward_loss_fn = RewardLoss()

    import os

    device = "cuda" if torch.cuda.is_available() and not os.environ.get("TEST_ON_CPU") else "cpu"

    trainer = DistillationTrainer(
        student_model=student,
        teacher_model=teacher,
        discriminator=discriminator,
        dataloader=dataloader,
        optimizer_g=optimizer_g,
        optimizer_d=optimizer_d,
        perceptual_loss_fn=perceptual_loss_fn,
        adversarial_loss_fn=adv_loss_fn,
        reward_loss_fn=reward_loss_fn,
        device=device,
    )

    losses = trainer.train_epoch()

    assert "d_loss" in losses
    assert "g_loss" in losses

    for k, v in losses.items():
        assert not torch.isnan(torch.tensor(v)), f"Loss {k} is NaN"


def test_contrastive_loss_forward_backward() -> None:
    """Verifies that ContrastiveLoss computes InfoNCE loss and propagates gradients."""
    from training.losses.contrastive import ContrastiveLoss

    batch_size = 4
    dim = 256
    image_features = torch.randn(batch_size, dim, requires_grad=True)
    text_features = torch.randn(batch_size, 77, dim)

    loss_fn = ContrastiveLoss()
    loss = loss_fn(image_features, text_features)

    assert loss.ndim == 0, "Loss should be a scalar tensor"
    assert not torch.isnan(loss), "Contrastive loss is NaN"

    loss.backward()
    assert image_features.grad is not None, "Gradient was not backpropagated"
    assert not torch.isnan(image_features.grad).any()


def test_vgg_perceptual_loss_forward() -> None:
    """Verifies that VGGPerceptualLoss computes loss correctly."""
    from training.losses.perceptual import VGGPerceptualLoss

    # Test fallback with latents
    batch_size = 2
    c, h, w = 16, 32, 32
    input_latents = torch.randn(batch_size, c, h, w, requires_grad=True)
    target_latents = torch.randn(batch_size, c, h, w)

    loss_fn = VGGPerceptualLoss(decoder=None)
    loss = loss_fn(input_latents, target_latents)

    assert loss.ndim == 0, "Loss should be a scalar tensor"
    assert not torch.isnan(loss), "Perceptual loss is NaN"

    loss.backward()
    assert input_latents.grad is not None, "Gradient was not backpropagated"
    assert not torch.isnan(input_latents.grad).any()

    # Test with 3 channel inputs (actual images)
    c, h, w = 3, 224, 224
    input_images = torch.randn(batch_size, c, h, w, requires_grad=True)
    target_images = torch.randn(batch_size, c, h, w)

    loss_fn = VGGPerceptualLoss(decoder=None)
    loss = loss_fn(input_images, target_images)

    assert loss.ndim == 0, "Loss should be a scalar tensor"
    assert not torch.isnan(loss), "Perceptual loss is NaN"

    loss.backward()
    assert input_images.grad is not None, "Gradient was not backpropagated"
    assert not torch.isnan(input_images.grad).any()
