"""Unified Dual-Head Encoder implementation with Spatial and Semantic heads."""

from typing import Any

import torch
import torch.nn as nn


class UnifiedDualHeadEncoder(nn.Module):
    """Unified encoder that processes images and splits into two heads.

    Eliminates redundant memory read-backs by executing Spatial and Semantic heads
    in a single pass.
    """

    def __init__(
        self,
        in_channels: int = 3,
        base_dim: int = 128,
        spatial_dim: int = 16,
        semantic_dim: int = 1024,
        num_quantizers: int = 4,
        codebook_size: int = 1024,
    ) -> None:
        """Initializes the UnifiedDualHeadEncoder.

        Args:
            in_channels: Number of image channels (RGB = 3).
            base_dim: Core feature dimension.
            spatial_dim: Output dimension for Spatial Head.
            semantic_dim: Target dimension for Semantic Head (matching CLIP space).
            num_quantizers: Number of quantizers for Residual Vector Quantization.
            codebook_size: Vocabulary size for RVQ codebooks.
        """
        super().__init__()
        self.in_channels = in_channels
        self.base_dim = base_dim
        self.spatial_dim = spatial_dim
        self.semantic_dim = semantic_dim

        # Shared trunk
        self.trunk = nn.Sequential(
            nn.Conv2d(in_channels, base_dim, kernel_size=3, padding=1),
            nn.SiLU(),
            nn.Conv2d(base_dim, base_dim * 2, kernel_size=4, stride=2, padding=1),  # Downsample 2x
            nn.SiLU(),
            nn.Conv2d(
                base_dim * 2, base_dim * 4, kernel_size=4, stride=2, padding=1
            ),  # Downsample 4x
            nn.SiLU(),
        )

        # Spatial Head (Phi_S): outputs high-resolution spatial feature map
        self.spatial_head = nn.Sequential(
            nn.Conv2d(base_dim * 4, spatial_dim, kernel_size=3, padding=1),
            nn.SiLU(),
        )

        # Residual Vector Quantization (RVQ) placeholders for Phi_S
        self.num_quantizers = num_quantizers
        self.codebook_size = codebook_size
        self.rvq_layers = nn.ModuleList(
            [nn.Embedding(codebook_size, spatial_dim) for _ in range(num_quantizers)]
        )

        # Semantic Head (Phi_Sem): extracts low-dimensional global semantic representation
        # via Attention Pooling (Q-projection is learnable query, KV are shared trunk outputs)
        self.semantic_query = nn.Parameter(torch.randn(1, 1, base_dim * 4))
        self.sem_attn = nn.MultiheadAttention(embed_dim=base_dim * 4, num_heads=8, batch_first=True)
        self.semantic_proj = nn.Linear(base_dim * 4, semantic_dim)

        self.stream_sem = None

    def _quantize_rvq(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Performs Residual Vector Quantization on spatial features.

        Args:
            x: Unquantized spatial features of shape (B, C_s, H, W).

        Returns:
            A tuple of:
                - quantized: Quantized features of shape (B, C_s, H, W).
                - commit_loss: Quantization commitment loss.
        """
        # x shape: (B, C, H, W)
        b, c, h, w = x.shape
        flat_x = x.permute(0, 2, 3, 1).contiguous().view(-1, c)  # (B*H*W, C)

        residual = flat_x.clone()
        quantized_flat = torch.zeros_like(flat_x)
        commit_loss = torch.tensor(0.0, device=x.device, dtype=x.dtype)

        for i in range(self.num_quantizers):
            # Compute distance between residual and codebook using mm trick
            # ||x - c||^2 = ||x||^2 - 2xc^T + ||c||^2
            # For argmin over c, ||x||^2 is constant and can be omitted.
            import typing

            emb_layer = typing.cast(nn.Embedding, self.rvq_layers[i])
            codebook = emb_layer.weight  # (Codebook_size, C)
            c_sq = (codebook**2).sum(dim=1)  # (Codebook_size,)
            dot = torch.matmul(residual, codebook.T)  # (B*H*W, Codebook_size)

            dists_fast = c_sq - 2 * dot
            indices = torch.argmin(dists_fast, dim=-1)

            # Retrieve quantized vectors
            q_vectors = self.rvq_layers[i](indices)
            quantized_flat += q_vectors

            # Commit loss: ||z_e - sg(z_q)||^2
            commit_loss += nn.functional.mse_loss(residual, q_vectors.detach())
            # Codebook loss: ||sg(z_e) - z_q||^2
            commit_loss += nn.functional.mse_loss(residual.detach(), q_vectors)

            # Update residual for the next quantizer step
            residual = residual - q_vectors

        # Straight-through estimator to propagate gradients to the unquantized encoder output
        quantized_flat_ste = flat_x + (quantized_flat - flat_x).detach()
        quantized = quantized_flat_ste.view(b, h, w, c).permute(0, 3, 1, 2).contiguous()
        return quantized, commit_loss / self.num_quantizers

    def forward(self, img: torch.Tensor, use_warp_specialization: bool = False) -> dict[str, Any]:
        """Forward pass of the Unified Encoder.

        Args:
            img: Image tensor of shape (B, 3, H, W).
            use_warp_specialization: Whether to use TMA warp-specialized kernel.

        Returns:
            A dictionary containing:
                - 'spatial_features': Quantized tensor of shape (B, C_s, H_latent, W_latent).
                - 'semantic_features': Semantic vector of shape (B, C_sem).
                - 'quantization_loss': Commit loss scalar.
        """
        # Shared computation trunk
        shared_feats = self.trunk(img)  # (B, C_trunk, H_t, W_t)
        b, c, h, w = shared_feats.shape

        if img.device.type == "cuda":
            if use_warp_specialization:
                from kernels.warp_specialized_encoder import warp_specialized_encoder_forward

                return warp_specialized_encoder_forward(self, img, shared_feats)

            if self.stream_sem is None or self.stream_sem.device != img.device:
                self.stream_sem = torch.cuda.Stream(device=img.device, priority=-1)

            # Ensure Semantic stream waits for trunk features to be ready in the default stream
            curr_stream = torch.cuda.current_stream(device=img.device)
            self.stream_sem.wait_stream(curr_stream)

            # 1. Spatial Head & RVQ (Executes in default Stream 0)
            spatial_unquantized = self.spatial_head(shared_feats)  # (B, C_s, H_t, W_t)
            spatial_quantized, quant_loss = self._quantize_rvq(spatial_unquantized)

            with torch.cuda.stream(self.stream_sem):
                # Ensure shared_feats is not freed by the default stream before Semantic Head uses it
                shared_feats.record_stream(self.stream_sem)

                # 2. Semantic Head (Attention Pooling)
                # Removed detach() to allow gradients to flow back to the shared trunk
                detached_shared = shared_feats
                # Flatten shared features for attention: (B, H*W, C_trunk)
                flat_shared = detached_shared.flatten(2).transpose(1, 2)
                # Expand query: (B, 1, C_trunk)
                query = self.semantic_query.expand(b, -1, -1)
                # Attention pooling: Query attends to flattened features
                attn_out, _ = self.sem_attn(query, flat_shared, flat_shared)  # (B, 1, C_trunk)
                semantic_features = self.semantic_proj(attn_out.squeeze(1))  # (B, C_sem)

            # Synchronize default stream with the Semantic stream
            curr_stream.wait_stream(self.stream_sem)

            # Prevent PyTorch's caching allocator from freeing semantic_features prematurely
            semantic_features.record_stream(curr_stream)
        else:
            # CPU fallback (sequential execution)
            # 1. Spatial Head & RVQ
            spatial_unquantized = self.spatial_head(shared_feats)  # (B, C_s, H_t, W_t)
            spatial_quantized, quant_loss = self._quantize_rvq(spatial_unquantized)

            # 2. Semantic Head (Attention Pooling)
            detached_shared = shared_feats
            flat_shared = detached_shared.flatten(2).transpose(1, 2)
            query = self.semantic_query.expand(b, -1, -1)
            attn_out, _ = self.sem_attn(query, flat_shared, flat_shared)  # (B, 1, C_trunk)
            semantic_features = self.semantic_proj(attn_out.squeeze(1))  # (B, C_sem)

        return {
            "spatial_features": spatial_quantized,
            "semantic_features": semantic_features,
            "quantization_loss": quant_loss,
        }
