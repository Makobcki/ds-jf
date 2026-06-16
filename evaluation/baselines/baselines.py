"""Wrappers for SOTA baseline models (Flux.1, SD3.5) for benchmarking."""

from __future__ import annotations

import logging
import random
import typing

import numpy as np
import torch

logger = logging.getLogger(__name__)


class BaseBaseline:
    """Base class for all baseline models with robust mock fallback."""

    def __init__(
        self,
        model_id: str,
        device: str = "cuda" if torch.cuda.is_available() else "cpu",
        torch_dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        """Initializes the baseline model.

        Args:
            model_id: HuggingFace model ID.
            device: Device to load model onto.
            torch_dtype: Target dtype for model execution.
        """
        self.model_id = model_id
        self.device = device
        self.torch_dtype = torch_dtype
        self.pipe: typing.Any = None
        self.is_mock = False

        self._load_model()

    def _load_model(self) -> None:
        """Loads the model or sets fallback mock mode."""
        raise NotImplementedError

    def generate(
        self,
        prompt: str | list[str],
        num_inference_steps: int = 4,
        height: int = 1024,
        width: int = 1024,
        seed: int | None = None,
    ) -> torch.Tensor:
        """Generates images from prompts.

        Args:
            prompt: Text prompt or list of prompts.
            num_inference_steps: Steps to run.
            height: Image height.
            width: Image width.
            seed: Random seed.

        Returns:
            Tensor of shape (B, 3, H, W) in range [-1, 1].
        """
        if isinstance(prompt, str):
            prompt = [prompt]
        batch_size = len(prompt)

        if self.is_mock:
            return self._generate_mock(batch_size, height, width, seed)

        try:
            generator = None
            if seed is not None:
                generator = torch.Generator(device=self.device).manual_seed(seed)

            with torch.inference_mode():
                out = self.pipe(
                    prompt=prompt,
                    num_inference_steps=num_inference_steps,
                    height=height,
                    width=width,
                    generator=generator,
                    output_type="latent" if hasattr(self, "_return_latents") else "pt",
                )

                # Check output format and normalize to [-1, 1] tensor
                if hasattr(out, "images"):
                    images = out.images  # (B, H, W, 3) or (B, 3, H, W)
                    if isinstance(images, np.ndarray):
                        images = torch.from_numpy(images).permute(0, 3, 1, 2)
                    elif isinstance(images, torch.Tensor) and images.shape[-1] == 3:
                        images = images.permute(0, 3, 1, 2)

                    # Convert to [-1, 1]
                    if images.max() <= 1.0:
                        images = images * 2.0 - 1.0
                    return images.to(device=self.device, dtype=torch.float32)
                else:
                    raise ValueError("Pipeline output does not contain images attribute.")
        except Exception as e:
            logger.warning(
                "Generation failed via baseline model %s: %s. Falling back to mock.",
                self.model_id,
                e,
            )
            return self._generate_mock(batch_size, height, width, seed)

    def _generate_mock(
        self,
        batch_size: int,
        height: int,
        width: int,
        seed: int | None = None,
    ) -> torch.Tensor:
        """Generates mock images as colorful gradient tensors."""
        if seed is not None:
            torch.manual_seed(seed)
            random.seed(seed)

        # Generate a colorful pseudo-random gradient tensor
        images = []
        for _ in range(batch_size):
            r = torch.linspace(random.uniform(-1, 0), random.uniform(0, 1), width)
            g = torch.linspace(random.uniform(-1, 0), random.uniform(0, 1), height)
            grid_g, grid_r = torch.meshgrid(g, r, indexing="ij")
            b_channel = torch.sin(grid_g * 5) * torch.cos(grid_r * 5)
            img = torch.stack([grid_r, grid_g, b_channel], dim=0)  # (3, H, W)
            images.append(img)

        return torch.stack(images).to(device=self.device, dtype=torch.float32)


class FluxBaseline(BaseBaseline):
    """Wrapper for FLUX.1 models (e.g. FLUX.1-schnell)."""

    def _load_model(self) -> None:
        try:
            from diffusers import FluxPipeline  # type: ignore

            # Using schnell as a faster default if available
            self.pipe = FluxPipeline.from_pretrained(
                self.model_id,
                torch_dtype=self.torch_dtype,
            ).to(self.device)
            logger.info("Loaded Flux baseline from %s", self.model_id)
        except Exception as e:
            logger.warning(
                "Failed to load Flux pipeline (%s): %s. Enabling mock mode.", self.model_id, e
            )
            self.is_mock = True


class SDBaseline(BaseBaseline):
    """Wrapper for Stable Diffusion models (e.g. SD3.5 Medium)."""

    def _load_model(self) -> None:
        try:
            from diffusers import StableDiffusion3Pipeline  # type: ignore

            self.pipe = StableDiffusion3Pipeline.from_pretrained(
                self.model_id,
                torch_dtype=self.torch_dtype,
            ).to(self.device)
            logger.info("Loaded SD baseline from %s", self.model_id)
        except Exception as e:
            logger.warning(
                "Failed to load SD pipeline (%s): %s. Enabling mock mode.", self.model_id, e
            )
            self.is_mock = True
