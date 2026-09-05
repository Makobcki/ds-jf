"""Hugging Face wrappers for Dual-Space Jamba Flow (DS-JF).

Replaces the custom UnifiedDualHeadEncoder and LatentDecoder with
pretrained models from Hugging Face (e.g., TAESD3 for spatial compression
and CLIP for global semantic extraction).
"""

from typing import Any

import torch
import torch.nn as nn
from diffusers import AutoencoderTiny  # type: ignore
from torchvision.transforms import functional as TF
from transformers import CLIPVisionModelWithProjection


class HFDualHeadEncoder(nn.Module):
    """Wraps HF AutoencoderTiny (for spatial) and CLIP (for semantic)."""

    def __init__(
        self,
        vae_path: str = "madebyollin/taesd3",
        clip_path: str = "openai/clip-vit-large-patch14",
    ) -> None:
        super().__init__()
        # Load the VAE for spatial compression (e.g. TAESD3)
        self.vae = AutoencoderTiny.from_pretrained(vae_path)

        # Load CLIP for semantic extraction
        self.clip = CLIPVisionModelWithProjection.from_pretrained(clip_path)

        # Freeze both models
        self.vae.requires_grad_(False)
        self.clip.requires_grad_(False)

        # Dimensions
        self.spatial_dim = self.vae.config.latent_channels  # type: ignore
        self.semantic_dim = self.clip.config.projection_dim

    def forward(self, img: torch.Tensor, use_warp_specialization: bool = False) -> dict[str, Any]:
        """Forward pass.

        Args:
            img: Tensor of shape (B, 3, H, W) in range [-1, 1].
            use_warp_specialization: Whether to use TMA warp-specialized kernel.

        Returns:
            Dictionary matching the old UnifiedDualHeadEncoder interface.
        """
        # 1. Spatial Features via VAE
        # The AutoencoderTiny expects inputs in range [-1, 1] just like our pipeline.
        # Ensure we scale by the VAE scaling factor if needed. TAESD3 scaling factor is usually 1.0 or internal.
        # Actually diffusers `AutoencoderTiny.encode` returns the unscaled latents, we can scale them if we want,
        # but let's just use what `encode` provides.
        latents = self.vae.encode(img).latents  # type: ignore

        # Multiply by VAE scaling factor for stable variance (TAESD3 scaling is often ~1.5305 for SDXL, but for SD3 it's 1.5305)
        # Actually TAESD3 has no config.scaling_factor. Let's just use it as is.
        spatial_features = latents

        # 2. Semantic Features via CLIP
        # CLIP expects images to be [0, 1], resized to 224x224, and normalized.
        # Since input is [-1, 1], convert to [0, 1]
        img_01 = (img + 1.0) / 2.0

        # Resize to 224x224
        img_resized = TF.resize(
            img_01, [224, 224], interpolation=TF.InterpolationMode.BICUBIC, antialias=True
        )

        # Normalize
        mean = torch.tensor([0.48145466, 0.4578275, 0.40821073], device=img.device).view(1, 3, 1, 1)
        std = torch.tensor([0.26862954, 0.26130258, 0.27577711], device=img.device).view(1, 3, 1, 1)
        img_norm = (img_resized - mean) / std

        # Extract projection
        clip_out = self.clip(pixel_values=img_norm)
        semantic_features = clip_out.image_embeds

        quantization_loss = torch.tensor(0.0, device=img.device, dtype=img.dtype)

        return {
            "spatial_features": spatial_features,
            "semantic_features": semantic_features,
            "quantization_loss": quantization_loss,
        }


class HFDecoder(nn.Module):
    """Wraps HF AutoencoderTiny to decode latents back to pixels."""

    def __init__(self, vae_path: str = "madebyollin/taesd3") -> None:
        super().__init__()
        self.vae = AutoencoderTiny.from_pretrained(vae_path)
        self.vae.requires_grad_(False)
        self.spatial_dim = self.vae.config.latent_channels  # type: ignore

    def forward(self, latents: torch.Tensor) -> torch.Tensor:
        """Decodes spatial latents back to image space.

        Args:
            latents: Tensor of shape (B, C, H, W).

        Returns:
            Images in range [-1, 1].
        """
        # Diffusers VAE decode method expects latents.
        # AutoencoderTiny.decode returns a DecoderOutput with 'sample' which is the image in range [-1, 1].
        images = self.vae.decode(latents).sample  # type: ignore

        # Clamp to strictly ensure [-1, 1] range for stability if needed
        images = torch.clamp(images, min=-1.0, max=1.0)
        return images
