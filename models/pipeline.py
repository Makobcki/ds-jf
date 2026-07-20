"""Unified End-to-End Pipeline for the Dual-Space Jamba Flow (DS-JF) engine.

Assembles Encoder, Backbone, ODE Solver, and Decoder into a single coherent
pipeline supporting:

1. **Generation**: noise → ODE solve → decoder → image
2. **Encoding**: image → encoder → spatial latents + semantic features
3. **Reconstruction**: image → encode → decode (autoencoder round-trip)
4. **Training forward**: image → encode → noise interpolation → velocity prediction → loss
5. **Img2Img editing**: source image → ODE inversion → re-generate with new prompt

This replaces the scattered pipeline logic in scripts/sample.py and
scripts/train_overfit.py with a single reusable class.
"""

from __future__ import annotations

import typing
from typing import Any

import torch
import torch.nn as nn

from models.backbones.decoder import LatentDecoder
from models.backbones.encoder import UnifiedDualHeadEncoder
from models.backbones.hf_wrappers import HFDecoder, HFDualHeadEncoder
from models.backbones.jamba_2d import DualSpaceJambaFlow, Jamba2DBackbone
from models.flow.flow_matching import (
    ContinuousFlowMatching,
    EulerODESolver,
    HeunODESolver,
)
from models.modules.kv_cache import KVCache
from models.quantization import apply_quantization
from training.losses.contrastive import ContrastiveLoss


class DSJFPipeline(nn.Module):
    """Unified end-to-end pipeline for the DS-JF generative engine.

    Connects all architectural components into a single module:
    - Encoder (Unified Dual-Head with RVQ)
    - Flow backbone (DualSpaceJambaFlow with Jamba-2D blocks)
    - ODE solvers (Euler, Heun predictor-corrector)
    - Decoder (ConvTranspose upsampler)
    - Flow Matching loss (CFM)

    Example usage::

        pipeline = DSJFPipeline.from_config("configs/model_config.yaml")

        # Generation: noise → image
        images = pipeline.generate(text_embeddings, num_steps=4)

        # Reconstruction: image → latent → image
        result = pipeline.reconstruct(images)

        # Training loss computation
        loss = pipeline.compute_loss(images, text_embeddings)

        # Img2Img editing: source image + new prompt → edited image
        edited = pipeline.img2img(source_images, target_text_embeddings)
    """

    def __init__(
        self,
        encoder: UnifiedDualHeadEncoder | HFDualHeadEncoder,
        backbone: DualSpaceJambaFlow,
        decoder: LatentDecoder | HFDecoder,
        cfm: ContinuousFlowMatching | None = None,
        latent_channels: int = 16,
        latent_size: int = 128,
        compile_backbone: bool = False,
        compile_mode: str = "default",
        compile_dynamic: bool = False,
        kv_cache_precision: str = "BF16",
    ) -> None:
        """Initializes the DSJFPipeline.

        Args:
            encoder: Unified Dual-Head Encoder with RVQ.
            backbone: DualSpaceJambaFlow velocity prediction model.
            decoder: Latent-to-pixel decoder.
            cfm: Continuous Flow Matching module for loss computation.
                If None, a default CFM instance is created.
            latent_channels: Number of latent channels (spatial_dim).
            latent_size: Spatial size of latent grid (H_latent = W_latent).
            compile_backbone: Whether to compile the backbone with torch.compile.
            compile_mode: Torch compile mode to use (e.g. 'default', 'max-autotune').
            compile_dynamic: Whether to compile the backbone with dynamic shapes.
            kv_cache_precision: Precision format for KV caching during inference.
        """
        super().__init__()
        self.encoder = encoder
        self.backbone = backbone
        self.decoder = decoder
        self.cfm = cfm or ContinuousFlowMatching()
        self.latent_channels = latent_channels
        self.latent_size = latent_size
        self.compile_backbone = compile_backbone
        self.kv_cache_precision = kv_cache_precision
        self.contrastive_loss_module = ContrastiveLoss(temperature=0.07)
        # Default text_embed_dim to 1024 (CLIP ViT-H default)
        self.sem_align_proj = nn.Linear(encoder.semantic_dim, 1024)

        # Trainable weights for auxiliary losses (Kendall et al.)
        self.log_var_quant = nn.Parameter(torch.tensor(0.0))
        self.log_var_router = nn.Parameter(torch.tensor(0.0))
        self.log_var_sem = nn.Parameter(torch.tensor(0.0))

        if self.compile_backbone:
            # Compile the entire Jamba2DBackbone (which contains blocks, global_attn, and normalizations)
            # to maximize cross-layer operator fusion and minimize CUDA graphs overhead.
            self.backbone.backbone = typing.cast(
                typing.Any,
                torch.compile(self.backbone.backbone, mode=compile_mode, dynamic=compile_dynamic),
            )

    @classmethod
    def from_config(
        cls,
        model_config_path: str | None,
        training_config_path: str | None = None,
        compile_backbone: bool = False,
        compile_mode: str = "default",
        compile_dynamic: bool = False,
        _model_cfg: dict | None = None,
        _train_cfg: dict | None = None,
    ) -> DSJFPipeline:
        """Constructs a pipeline from YAML configuration files.

        Args:
            model_config_path: Path to model configuration YAML.
            training_config_path: Optional path to training configuration YAML.
            compile_backbone: Whether to apply torch.compile to the backbone for SRAM residency.
            compile_mode: Torch compile mode to use (e.g. 'default', 'max-autotune').
            compile_dynamic: Whether to compile the backbone with dynamic shapes.

        Returns:
            Initialized DSJFPipeline instance.
        """
        import yaml

        train_cfg = None
        if _model_cfg is not None:
            model_cfg = _model_cfg
        else:
            assert model_config_path is not None, (
                "model_config_path must be provided if _model_cfg is None"
            )
            with open(model_config_path) as f:
                model_cfg = yaml.safe_load(f)

        from training.config_validation import ValidationError, validate_model_config

        try:
            validate_model_config(model_cfg)
        except ValidationError as e:
            raise ValueError(f"Invalid model configuration: {e}") from e

        m = model_cfg["model"]
        dim = m["dimension"]
        num_layers = m["num_layers"]
        block_size = m["block_size"]
        num_heads = m["attention"]["num_heads"]
        head_dim = m["attention"]["head_dim"]
        state_dim = m["ssm_mixer"]["state_dim"]
        scan_directions = m["ssm_mixer"]["scan_directions"]
        patch_size = m.get("patch_size", 2)  # Default patch_size to 2 for VRAM savings

        # Latent channels from quantization config or default
        latent_channels = 16  # Matching encoder spatial_dim default

        import logging
        import os

        logger = logging.getLogger(__name__)

        encoder_semantic_dim = dim
        encoder_state_dict = None
        if os.path.exists("checkpoints/encoder.pt"):
            try:
                # Use weights_only=False because of some potential backward compatibility issues,
                # but standard practice is weights_only=True.
                encoder_state_dict = torch.load("checkpoints/encoder.pt", map_location="cpu")
                if "semantic_proj.weight" in encoder_state_dict:
                    encoder_semantic_dim = encoder_state_dict["semantic_proj.weight"].shape[0]
            except Exception as e:
                logger.warning(f"Failed to read encoder checkpoint for semantic_dim: {e}")

        # Build components
        autoencoder_cfg = m.get("autoencoder")
        if autoencoder_cfg is not None:
            logger.info("Using Hugging Face pretrained Autoencoder and CLIP")
            vae_path = autoencoder_cfg.get("vae_path", "madebyollin/taesd3")
            clip_path = autoencoder_cfg.get("clip_path", "openai/clip-vit-large-patch14")
            encoder = HFDualHeadEncoder(vae_path=vae_path, clip_path=clip_path)
            # HF Encoder doesn't need state_dict from checkpoints/encoder.pt
        else:
            encoder = UnifiedDualHeadEncoder(
                spatial_dim=latent_channels, semantic_dim=encoder_semantic_dim
            )

            if encoder_state_dict is not None:
                logger.info("Loading pretrained encoder weights from checkpoints/encoder.pt")
                try:
                    encoder.load_state_dict(encoder_state_dict)
                except Exception as e:
                    logger.warning(f"Failed to load encoder: {e}")

        # Parse regularization config
        reg_cfg = m.get("regularization", {})
        drop_path_rate = reg_cfg.get("drop_path_rate", 0.0)
        drop_path_mode = reg_cfg.get("drop_path_mode", "none")

        jamba_backbone = Jamba2DBackbone(
            dim=dim,
            num_layers=num_layers,
            num_heads=num_heads,
            head_dim=head_dim,
            state_dim=state_dim,
            block_size=block_size,
            scan_directions=scan_directions,
            drop_path_rate=drop_path_rate,
            drop_path_mode=drop_path_mode,
        )
        backbone = DualSpaceJambaFlow(
            backbone=jamba_backbone,
            latent_channels=latent_channels,
            patch_size=patch_size,
        )

        if autoencoder_cfg is not None:
            decoder = HFDecoder(vae_path=autoencoder_cfg.get("vae_path", "madebyollin/taesd3"))
        else:
            decoder = LatentDecoder(spatial_dim=latent_channels)
            if os.path.exists("checkpoints/decoder.pt"):
                logger.info("Loading pretrained decoder weights from checkpoints/decoder.pt")
                try:
                    decoder.load_state_dict(
                        torch.load("checkpoints/decoder.pt", map_location="cpu")
                    )
                except Exception as e:
                    logger.warning(f"Failed to load decoder: {e}")

        # Parse CFM config if training config provided
        cfm = ContinuousFlowMatching()
        if _train_cfg is not None:
            train_cfg = _train_cfg
        elif training_config_path is not None:
            with open(training_config_path) as f:
                train_cfg = yaml.safe_load(f)

        if train_cfg is not None:
            fm_cfg = train_cfg.get("training", {}).get("flow_matching", {})
            time_sampling = fm_cfg.get("time_sampling", "logit-normal")
            sigma_min = float(fm_cfg.get("sigma_min", 0.0))
            cfm = ContinuousFlowMatching(time_sampling=time_sampling, sigma_min=sigma_min)

        latent_size = model_cfg.get("encoder", {}).get("latent_size", 64)

        compile_mode = "default"
        compile_dynamic = False
        if train_cfg is not None:
            compile_mode = train_cfg.get("training", {}).get("compile_mode", "default")
            compile_dynamic = train_cfg.get("training", {}).get("compile_dynamic", False)

        pipeline = cls(
            encoder=encoder,
            backbone=backbone,
            decoder=decoder,
            cfm=cfm,
            latent_channels=latent_channels,
            latent_size=latent_size,
            compile_backbone=compile_backbone,
            compile_mode=compile_mode,
            compile_dynamic=compile_dynamic,
        )

        if train_cfg is not None and train_cfg.get("training", {}).get(
            "gradient_checkpointing", False
        ):
            logger.info("Enabling gradient checkpointing for memory savings.")
            pipeline.backbone.backbone.gradient_checkpointing = True  # type: ignore

        # Phase 3.2: Critical Layer Isolation (Dynamic Precision Routing)
        # Quantization config lives inside model: in the YAML, fallback to top-level for compat
        kv_cache_precision = "BF16"
        activation_precision = "BF16"
        quant_cfg = m.get("quantization", model_cfg.get("quantization"))
        if quant_cfg is not None:
            pipeline = typing.cast("DSJFPipeline", apply_quantization(pipeline, quant_cfg))
            kv_cache_precision = quant_cfg.get("kv_cache_precision", "BF16")
            activation_precision = quant_cfg.get("activation_precision", "BF16")

        pipeline.kv_cache_precision = kv_cache_precision
        pipeline.backbone.backbone.activation_precision = activation_precision

        return pipeline

    @staticmethod
    def _make_dummy_text_embeddings(
        batch_size: int,
        device: torch.device | str = "cpu",
        dtype: torch.dtype = torch.float32,
        seq_len: int = 77,
        embed_dim: int = 1024,
    ) -> torch.Tensor:
        """Creates dummy text embeddings for unconditional or test usage.

        Args:
            batch_size: Number of samples.
            device: Target device.
            dtype: Target dtype.
            seq_len: Sequence length of text embeddings (CLIP default: 77).
            embed_dim: Embedding dimension (CLIP ViT-H: 1024).

        Returns:
            Zero text embeddings of shape (batch_size, seq_len, embed_dim).
        """
        return torch.zeros(batch_size, seq_len, embed_dim, device=device, dtype=dtype)

    def _create_kv_caches(self) -> list[KVCache]:
        """Creates KV Caches for the backbone layers.

        Returns:
            List of KVCache instances initialized with the correct precision.
        """
        module = self.backbone
        if hasattr(module, "_orig_mod"):
            module = module._orig_mod

        if hasattr(module, "backbone"):
            num_layers = module.backbone.num_layers  # type: ignore
        else:
            num_layers = module.num_layers  # type: ignore

        return [
            KVCache(precision=self.kv_cache_precision) for _ in range(typing.cast(int, num_layers))
        ]

    def encode(self, images: torch.Tensor) -> dict[str, Any]:
        """Encodes images to latent space via the Unified Dual-Head Encoder.

        Args:
            images: Image tensor of shape (B, 3, H, W) in range [-1, 1].

        Returns:
            Dictionary with keys:
                - 'spatial_features': Quantized latents (B, C_s, H_lat, W_lat).
                - 'semantic_features': Semantic vector (B, C_sem).
                - 'quantization_loss': RVQ commitment loss scalar.
        """
        return self.encoder(images)

    def decode(self, latents: torch.Tensor) -> torch.Tensor:
        """Decodes latent representations back to pixel space.

        Args:
            latents: Spatial latent tensor of shape (B, C_s, H_lat, W_lat).

        Returns:
            Reconstructed images of shape (B, 3, H, W) in range [-1, 1].
        """
        return self.decoder(latents)

    def reconstruct(self, images: torch.Tensor) -> dict[str, Any]:
        """Performs an autoencoder round-trip: encode → decode.

        Useful for validating encoder/decoder quality before flow training.

        Args:
            images: Image tensor of shape (B, 3, H, W) in range [-1, 1].

        Returns:
            Dictionary with keys:
                - 'reconstructed': Reconstructed images (B, 3, H, W).
                - 'spatial_features': Encoded latents (B, C_s, H_lat, W_lat).
                - 'semantic_features': Semantic vector (B, C_sem).
                - 'quantization_loss': RVQ commitment loss scalar.
                - 'reconstruction_loss': MSE between input and reconstruction.
        """
        enc_out = self.encode(images)
        reconstructed = self.decode(enc_out["spatial_features"])

        rec_loss = nn.functional.mse_loss(reconstructed, images)

        return {
            "reconstructed": reconstructed,
            "spatial_features": enc_out["spatial_features"],
            "semantic_features": enc_out["semantic_features"],
            "quantization_loss": enc_out["quantization_loss"],
            "reconstruction_loss": rec_loss,
        }

    @torch.no_grad()
    def generate(
        self,
        text_embeddings: torch.Tensor | None = None,
        batch_size: int = 1,
        num_steps: int = 4,
        solver_type: str = "heun",
        latent_size: int | None = None,
        generator: torch.Generator | None = None,
        cfg_scale: float = 1.0,
    ) -> torch.Tensor:
        """Generates images from noise using ODE trajectory integration.

        Full pipeline: sample noise z₀ → ODE solve → z_T → decode → image.

        When ``cfg_scale > 1.0``, Classifier-Free Guidance (CFG) is applied:
        the backbone is called with both conditional and unconditional
        (zero) embeddings, and the velocity predictions are interpolated as
        ``v = v_uncond + cfg_scale * (v_cond - v_uncond)``.

        Args:
            text_embeddings: Text conditioning.
            seed: Optional seed for deterministic noise sampling.of shape (B, L, D).
                If None, uses zero embeddings (unconditional generation).
            batch_size: Number of images to generate (used when text_embeddings is None).
            num_steps: Number of ODE solver steps (4-8 recommended).
            solver_type: ODE solver type: "heun" (predictor-corrector) or "euler".
            latent_size: Override spatial size of latent grid. Defaults to self.latent_size.
            generator: Optional random generator for reproducibility.
            cfg_scale: Classifier-Free Guidance scale. Values > 1.0 amplify
                the prompt conditioning effect. Default 1.0 (no CFG).

        Returns:
            Generated images of shape (B, 3, H, W) in range [-1, 1].
        """
        backbone_param = next(self.backbone.parameters(), None)
        model_dtype = backbone_param.dtype if backbone_param is not None else torch.float32

        if text_embeddings is not None:
            batch_size = text_embeddings.shape[0]
            device = text_embeddings.device
            text_embeddings = text_embeddings.to(dtype=model_dtype)
        else:
            device = next(self.parameters()).device
            text_embeddings = self._make_dummy_text_embeddings(
                batch_size, device=device, dtype=model_dtype
            )
        dtype = model_dtype

        lat_size = latent_size or self.latent_size

        # Sample initial noise
        z0 = torch.randn(
            batch_size,
            self.latent_channels,
            lat_size,
            lat_size,
            device=device,
            dtype=dtype,
            generator=generator,
        )

        # Select solver
        if solver_type == "heun":
            solver = HeunODESolver(steps=num_steps)
        elif solver_type == "euler":
            solver = EulerODESolver(steps=num_steps)
        else:
            raise ValueError(f"Unknown solver type: {solver_type}. Use 'heun' or 'euler'.")

        # Do not use KV caches for Flow Matching generation as sequence is fully evaluated at each step
        # and accumulating it across ODE steps breaks sequence lengths.

        if cfg_scale > 1.0:
            # CFG: create unconditional baseline using zeroed conditioning
            uncond_embeddings = torch.zeros_like(text_embeddings)

            def cfg_backbone(
                z: torch.Tensor, t: torch.Tensor, cond: torch.Tensor, **kwargs: Any
            ) -> torch.Tensor:
                # Concatenate conditional and unconditional along batch dim
                z_double = torch.cat([z, z], dim=0)
                cond_double = torch.cat([cond, uncond_embeddings], dim=0)
                v_double = self.backbone(
                    z_double, t.expand(z_double.shape[0]), cond_double, **kwargs
                )
                if isinstance(v_double, tuple):
                    v_double = v_double[0]
                v_cond, v_uncond = v_double.chunk(2, dim=0)
                return v_uncond + cfg_scale * (v_cond - v_uncond)

            z_final = solver.solve(cfg_backbone, z0, cond=text_embeddings)
        else:
            z_final = solver.solve(self.backbone, z0, cond=text_embeddings)

        # Decode latents to pixel space
        images = self.decode(z_final)

        return images

    def compute_loss(
        self,
        images: torch.Tensor,
        text_embeddings: torch.Tensor | None = None,
        seed: int | None = None,
    ) -> dict[str, torch.Tensor]:
        """Computes the full training loss: encoder loss + flow matching loss.

        End-to-end training path:
        1. Encode images to spatial latents (x₁)
        2. Sample noise x₀ and time t
        3. Interpolate xₜ along straight-line path
        4. Predict velocity vₜ via backbone
        5. Compute MSE loss ||vₜ - uₜ||²

        Args:
            images: Image tensor of shape (B, 3, H, W) in range [-1, 1].
            text_embeddings: Text conditioning.
            seed: Optional seed for deterministic noise sampling.of shape (B, L, D).
                If None, uses zero embeddings.

        Returns:
            Dictionary with keys:
                - 'total_loss': Combined loss for backpropagation.
                - 'flow_loss': Flow matching MSE loss.
                - 'quantization_loss': RVQ commitment loss.
        """
        batch_size = images.shape[0]

        backbone_param = next(self.backbone.parameters(), None)
        model_dtype = backbone_param.dtype if backbone_param is not None else torch.float32

        if text_embeddings is None:
            device = images.device
            text_embeddings = self._make_dummy_text_embeddings(
                batch_size, device=device, dtype=model_dtype
            )
        else:
            text_embeddings = text_embeddings.to(dtype=model_dtype)

        # 1. Encode
        if images.shape[1] == 3:
            enc_out = self.encode(images)
            x1 = enc_out["spatial_features"]  # (B, C_s, H_lat, W_lat)
            quant_loss = enc_out["quantization_loss"]
            sem_feats = enc_out["semantic_features"]  # (B, C_sem)
        else:
            # Input is already latents
            x1 = images
            quant_loss = torch.zeros((), device=images.device, dtype=images.dtype)
            sem_feats = None

        # 2. Sample noise
        # Collect Load Balancing Loss from routers

        # Let CFM handle x0 sampling with the given seed
        # We don't pass router_losses to CFM because it's now returned by the backbone
        flow_loss, router_losses = self.cfm.compute_loss(
            self.backbone, x1, None, text_embeddings, seed=seed
        )

        # 4. Semantic Alignment Loss (Contrastive CLIP loss)
        assert text_embeddings is not None

        if sem_feats is not None:
            # Use learned projection if dimensions mismatch
            if sem_feats.shape[-1] != text_embeddings.shape[-1]:
                if (
                    hasattr(self, "sem_align_proj")
                    and self.sem_align_proj.in_features == sem_feats.shape[-1]
                    and self.sem_align_proj.out_features == text_embeddings.shape[-1]
                ):
                    sem_feats = self.sem_align_proj(sem_feats)
                else:
                    # Fallback dynamic padding if needed for safety
                    sem_feats = torch.nn.functional.pad(
                        sem_feats, (0, text_embeddings.shape[-1] - sem_feats.shape[-1])
                    )
            contrastive_loss = self.contrastive_loss_module(sem_feats, text_embeddings)
        else:
            contrastive_loss = torch.zeros((), device=images.device, dtype=images.dtype)

        router_loss = torch.zeros((), device=x1.device, dtype=x1.dtype)
        for r_loss in router_losses:
            router_loss = router_loss + r_loss

        # 5. Combined loss
        total_loss = flow_loss
        total_loss = total_loss + (quant_loss * torch.exp(-self.log_var_quant) + self.log_var_quant)
        total_loss = total_loss + (
            contrastive_loss * torch.exp(-self.log_var_sem) + self.log_var_sem
        )
        total_loss = total_loss + (
            router_loss * torch.exp(-self.log_var_router) + self.log_var_router
        )

        return {
            "total_loss": total_loss,
            "flow_loss": flow_loss,
            "quantization_loss": quant_loss,
            "semantic_loss": contrastive_loss,
            "router_loss": router_loss,
        }

    @torch.no_grad()
    def invert(
        self,
        images: torch.Tensor,
        text_embeddings: torch.Tensor | None = None,
        num_steps: int = 50,
        solver_type: str = "heun",
        strength: float = 1.0,
    ) -> dict[str, Any]:
        """Inverts images to noise-space via deterministic ODE inversion.

        Deterministic ODE inversion from
        clean latent z₀ to noise z_T using reverse-time integration.
        The predictor-corrector Heun scheme is required for stability
        to control truncation error during inversion.

        Args:
            images: Source images of shape (B, 3, H, W) in range [-1, 1].
            text_embeddings: Source text conditioning of shape (B, L, D).
                Use the original caption for faithful inversion.
                If None, uses zero embeddings (unconditional inversion).
            num_steps: Number of ODE solver steps. Higher = more accurate
                inversion but slower. 50 recommended for high-fidelity.
            solver_type: ODE solver type. "heun" strongly recommended
                for predictor-corrector truncation error control.
            strength: Inversion strength in [0, 1]. Controls how far along
                the ODE trajectory to invert:
                - 1.0: Full inversion to pure noise (maximum editability)
                - 0.5: Partial inversion (preserves more structure)
                - 0.0: No inversion (returns encoded latents as-is)

        Returns:
            Dictionary with keys:
                - 'z_T': Inverted noise tensor (B, C_s, H_lat, W_lat).
                - 'spatial_features': Encoded latents before inversion.
                - 'num_inversion_steps': Actual steps used (strength-adjusted).
        """
        batch_size = images.shape[0]

        backbone_param = next(self.backbone.parameters(), None)
        model_dtype = backbone_param.dtype if backbone_param is not None else torch.float32

        if text_embeddings is None:
            text_embeddings = self._make_dummy_text_embeddings(
                batch_size, device=images.device, dtype=model_dtype
            )
        else:
            text_embeddings = text_embeddings.to(dtype=model_dtype)

        # Encode source image to latent space
        enc_out = self.encode(images)
        z0 = enc_out["spatial_features"]  # (B, C_s, H_lat, W_lat)

        # Clamp strength to valid range
        strength = max(0.0, min(1.0, strength))

        if strength == 0.0:
            # No inversion: return encoded latents directly
            return {
                "z_T": z0,
                "spatial_features": z0,
                "num_inversion_steps": 0,
            }

        # Compute actual number of inversion steps based on strength
        actual_steps = max(1, int(num_steps * strength))

        # Select solver (Heun recommended for inversion stability)
        if solver_type == "heun":
            solver = HeunODESolver(steps=actual_steps)
        elif solver_type == "euler":
            solver = EulerODESolver(steps=actual_steps)
        else:
            raise ValueError(f"Unknown solver type: {solver_type}. Use 'heun' or 'euler'.")

        # Forward ODE inversion: z₀ → z_T (reverse=True integrates t=0→1 backward)
        z_T = solver.solve(self.backbone, z0, cond=text_embeddings, reverse=True)

        return {
            "z_T": z_T,
            "spatial_features": z0,
            "num_inversion_steps": actual_steps,
        }

    @torch.no_grad()
    def img2img(
        self,
        source_images: torch.Tensor,
        target_text_embeddings: torch.Tensor,
        source_text_embeddings: torch.Tensor | None = None,
        num_inversion_steps: int = 50,
        num_generation_steps: int = 4,
        inversion_solver: str = "heun",
        generation_solver: str = "heun",
        strength: float = 0.8,
    ) -> dict[str, Any]:
        """Performs image-to-image editing via ODE inversion and re-generation.

        Specifications:
        1. **Forward Phase (Inversion):** Source image → encode → ODE inversion
           to noise z_T. Uses Heun predictor-corrector for truncation error control.
        2. **Reverse Phase (Generation):** z_T + target text prompt → ODE solve
           → decode → edited image. The deterministic ODE ensures structural
           characteristics (composition, contours) are preserved from the source.

        Args:
            source_images: Source images of shape (B, 3, H, W) in range [-1, 1].
            target_text_embeddings: Target text conditioning (B, L, D) describing
                the desired output. This is the new prompt for editing.
            source_text_embeddings: Optional source text conditioning (B, L, D).
                The original caption of the source image. Improves inversion
                fidelity when available. If None, uses unconditional inversion.
            num_inversion_steps: Steps for ODE inversion (higher = more accurate).
                50 recommended for high-fidelity inversion.
            num_generation_steps: Steps for ODE generation (4-8 recommended).
            inversion_solver: Solver for inversion. "heun" strongly recommended.
            generation_solver: Solver for generation. "heun" or "euler".
            strength: Controls edit intensity via inversion depth [0, 1]:
                - 1.0: Full inversion → maximum editability, less structure
                - 0.5: Partial inversion → balanced edit/structure preservation
                - 0.0: No edit → returns decoded source latents

        Returns:
            Dictionary with keys:
                - 'edited_images': Edited output images (B, 3, H, W).
                - 'z_T': Inverted noise representation.
                - 'source_latents': Encoded source latents.
                - 'num_inversion_steps': Actual inversion steps used.
        """
        backbone_param = next(self.backbone.parameters(), None)
        model_dtype = backbone_param.dtype if backbone_param is not None else torch.float32

        target_text_embeddings = target_text_embeddings.to(dtype=model_dtype)
        if source_text_embeddings is not None:
            source_text_embeddings = source_text_embeddings.to(dtype=model_dtype)

        # Phase 1: Forward — ODE inversion of source image
        inv_result = self.invert(
            images=source_images,
            text_embeddings=source_text_embeddings,
            num_steps=num_inversion_steps,
            solver_type=inversion_solver,
            strength=strength,
        )
        z_T = inv_result["z_T"]

        # Phase 2: Reverse — Re-generate from z_T with target conditioning
        if generation_solver == "heun":
            gen_solver = HeunODESolver(steps=num_generation_steps)
        elif generation_solver == "euler":
            gen_solver = EulerODESolver(steps=num_generation_steps)
        else:
            raise ValueError(
                f"Unknown generation solver: {generation_solver}. Use 'heun' or 'euler'."
            )

        z_final = gen_solver.solve(self.backbone, z_T, cond=target_text_embeddings)

        # Decode to pixel space
        edited_images = self.decode(z_final)

        return {
            "edited_images": edited_images,
            "z_T": z_T,
            "source_latents": inv_result["spatial_features"],
            "num_inversion_steps": inv_result["num_inversion_steps"],
        }

    def forward(
        self,
        images: torch.Tensor,
        text_embeddings: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Default forward pass computes training losses.

        Alias for compute_loss() to support standard PyTorch training loops.

        Args:
            images: Image tensor of shape (B, 3, H, W).
            text_embeddings: Optional text conditioning of shape (B, L, D).

        Returns:
            Loss dictionary from compute_loss().
        """
        return self.compute_loss(images, text_embeddings)
