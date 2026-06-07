"""Patch-based Discriminator loss for adversarial distillation."""

import torch
import torch.nn as nn


class PatchDiscriminator(nn.Module):
    """Convolutional discriminator that evaluates patches of an image."""

    def __init__(self, in_channels: int = 16, ndf: int = 64) -> None:
        """Initializes PatchDiscriminator.

        Args:
            in_channels: Input channels (usually latent spatial dimension).
            ndf: Number of discriminator features in the first layer.
        """
        super().__init__()
        # 3-layer PatchGAN structure
        self.model = nn.Sequential(
            nn.Conv2d(in_channels, ndf, kernel_size=4, stride=2, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(ndf, ndf * 2, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(ndf * 2),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(ndf * 2, ndf * 4, kernel_size=4, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(ndf * 4),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(ndf * 4, 1, kernel_size=4, stride=1, padding=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass of PatchDiscriminator.

        Args:
            x: Input image/latent tensor of shape (B, C, H, W).

        Returns:
            Logits grid.
        """
        return self.model(x)


class PatchDiscriminatorLoss:
    """Hinge GAN loss calculator for Patch Discriminator."""

    def compute_d_loss(
        self, discriminator: nn.Module, real: torch.Tensor, fake: torch.Tensor
    ) -> torch.Tensor:
        """Computes Hinge loss for Discriminator optimization.

        Args:
            discriminator: PatchDiscriminator instance.
            real: Real latents tensor.
            fake: Generated/student latents tensor.

        Returns:
            Discriminator hinge loss.
        """
        pred_real = discriminator(real)
        pred_fake = discriminator(fake.detach())

        # Hinge loss: relu(1 - D(x)) + relu(1 + D(G(z)))
        loss_real = torch.mean(nn.functional.relu(1.0 - pred_real))
        loss_fake = torch.mean(nn.functional.relu(1.0 + pred_fake))

        return 0.5 * (loss_real + loss_fake)

    def compute_g_loss(self, discriminator: nn.Module, fake: torch.Tensor) -> torch.Tensor:
        """Computes Hinge loss for Generator (student) optimization.

        Args:
            discriminator: PatchDiscriminator instance.
            fake: Generated/student latents tensor.

        Returns:
            Generator adversarial loss.
        """
        pred_fake = discriminator(fake)
        # Hinge loss: -D(G(z))
        return -torch.mean(pred_fake)
