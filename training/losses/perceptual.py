"""Perceptual loss module based on VGG16 features."""

import typing

import torch
import torch.nn as nn
import torchvision.models as models


class VGGPerceptualLoss(nn.Module):
    """Computes perceptual loss using VGG16 feature maps."""

    def __init__(self, resize: bool = True, decoder: nn.Module | None = None) -> None:
        """Initializes VGGPerceptualLoss.

        Args:
            resize: Whether to resize input to 224x224.
            decoder: Optional decoder to decode latents to images before VGG.
        """
        super().__init__()
        blocks = []
        # Load pre-trained VGG16 features
        vgg = typing.cast(
            nn.Sequential, models.vgg16(weights=models.VGG16_Weights.IMAGENET1K_V1).features
        )
        vgg.eval()
        for param in vgg.parameters():
            param.requires_grad = False

        blocks.append(vgg[:4])  # relu1_2
        blocks.append(vgg[4:9])  # relu2_2
        blocks.append(vgg[9:16])  # relu3_3
        blocks.append(vgg[16:23])  # relu4_3

        self.blocks = nn.ModuleList(blocks)
        self.transform = torch.nn.functional.interpolate
        self.resize = resize
        self.decoder = decoder
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, input: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """Computes the perceptual loss between input and target.

        If inputs are latents (channels != 3), they are decoded if a decoder
        is provided, otherwise MSE is returned.
        """
        if input.shape[1] != 3:
            if self.decoder is not None:
                input = self.decoder(input)
                target = self.decoder(target)
            else:
                # Fallback if no decoder and inputs are latents
                return torch.nn.functional.mse_loss(input, target)

        # Assumes inputs are in [-1, 1]
        input = (input + 1.0) / 2.0
        target = (target + 1.0) / 2.0

        mean = typing.cast(torch.Tensor, self.mean)
        std = typing.cast(torch.Tensor, self.std)
        input = (input - mean) / std
        target = (target - mean) / std

        if self.resize:
            input = self.transform(input, mode="bilinear", size=(224, 224), align_corners=False)
            target = self.transform(target, mode="bilinear", size=(224, 224), align_corners=False)

        loss = torch.tensor(0.0, device=input.device)
        x = input
        y = target
        for block in self.blocks:
            x = block(x)
            y = block(y)
            loss += torch.nn.functional.l1_loss(x, y)

        return loss
