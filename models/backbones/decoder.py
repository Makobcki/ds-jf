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
            nn.ConvTranspose2d(base_dim * 4, base_dim * 2, kernel_size=4, stride=2, padding=1),
            nn.SiLU(),
            # Upsample 4x
            nn.ConvTranspose2d(base_dim * 2, base_dim, kernel_size=4, stride=2, padding=1),
            nn.SiLU(),
            nn.Conv2d(base_dim, out_channels, kernel_size=3, padding=1),
        )

    def forward(self, spatial_latents: torch.Tensor) -> torch.Tensor:
        """Forward pass of the decoder.

        Args:
            spatial_latents: Latent features of shape (B, C_s, H_latent, W_latent).

        Returns:
            Reconstructed images of shape (B, 3, H, W).
        """
        out = self.decoder(spatial_latents)

        # Apply parameter-free mild anti-checkerboard filter to the final RGB output
        # to remove high-frequency grid artifacts without excessive blurring.
        # Kernel [1, 2, 1] / 4 perfectly zeroes out the Nyquist frequency.
        if out.shape[-1] > 4:
            kernel_1d = torch.tensor([1.0, 2.0, 1.0], dtype=out.dtype, device=out.device) / 4.0
            kernel_2d = (kernel_1d.unsqueeze(1) @ kernel_1d.unsqueeze(0)).view(1, 1, 3, 3)
            kernel_2d = kernel_2d.repeat(self.out_channels, 1, 1, 1)
            # Use groups=out_channels for per-channel filtering
            out_filtered = torch.nn.functional.conv2d(
                out, kernel_2d, padding=1, groups=self.out_channels
            )
            # Apply Tanh to project to [-1, 1] range safely AFTER filtering
            out = torch.tanh(out_filtered)
        else:
            out = torch.tanh(out)

        return out
