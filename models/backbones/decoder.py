"""Latent Decoder architecture for image reconstruction."""

import torch
import torch.nn as nn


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
            nn.Upsample(scale_factor=2.0, mode='bilinear', align_corners=False),
            nn.Conv2d(base_dim * 4, base_dim * 2, kernel_size=3, padding=1),
            nn.SiLU(),
            # Upsample 4x
            nn.Upsample(scale_factor=2.0, mode='bilinear', align_corners=False),
            nn.Conv2d(base_dim * 2, base_dim, kernel_size=3, padding=1),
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
        out = self.decoder(spatial_latents)
        return out
