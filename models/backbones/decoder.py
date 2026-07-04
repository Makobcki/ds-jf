"""Latent Decoder architecture for image reconstruction."""

import typing

import torch
import torch.nn as nn


class SmoothedConvTranspose2d(nn.ConvTranspose2d):
    """ConvTranspose2d with built-in parameter-free smoothing.

    Prevents checkerboard artifacts without altering state_dict keys,
    maintaining compatibility with pre-trained checkpoints.
    """

    def forward(self, input: torch.Tensor, output_size: typing.Any = None) -> torch.Tensor:
        out = super().forward(input, output_size)
        # Apply parameter-free smoothing to mitigate checkerboard artifacts
        return torch.nn.functional.avg_pool2d(
            out, kernel_size=3, stride=1, padding=1, count_include_pad=False
        )


class LatentDecoder(nn.Module):
    """Decodes spatial latents back to image pixel space.

    Processes quantized discrete representations and reconstructs images.
    """

    def __init__(
        self,
        spatial_dim: int = 16,
        base_dim: int = 128,
        out_channels: int = 3,
    ) -> None:
        """Initializes the LatentDecoder.

        Args:
            spatial_dim: Input channel dimension from Spatial Head.
            base_dim: Core feature dimension of decoder blocks.
            out_channels: Reconstructed image channels (RGB = 3).
        """
        super().__init__()
        self.spatial_dim = spatial_dim
        self.base_dim = base_dim
        self.out_channels = out_channels

        # Up-sampling blocks to reconstruct high resolution pixels
        self.decoder = nn.Sequential(
            nn.Conv2d(spatial_dim, base_dim * 4, kernel_size=3, padding=1),
            nn.SiLU(),
            # Upsample 2x
            SmoothedConvTranspose2d(base_dim * 4, base_dim * 2, kernel_size=4, stride=2, padding=1),
            nn.SiLU(),
            # Upsample 4x
            SmoothedConvTranspose2d(base_dim * 2, base_dim, kernel_size=4, stride=2, padding=1),
            nn.SiLU(),
            nn.Conv2d(base_dim, out_channels, kernel_size=3, padding=1),
            nn.Tanh(),  # Project to [-1, 1] range
        )

    def forward(self, spatial_latents: torch.Tensor) -> torch.Tensor:
        """Forward pass of the decoder.

        Args:
            spatial_latents: Latent features of shape (B, C_s, H_latent, W_latent).

        Returns:
            Reconstructed images of shape (B, 3, H, W).
        """
        return self.decoder(spatial_latents)
