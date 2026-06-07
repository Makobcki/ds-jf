"""Jamba-2D Block-level Backbone utilizing Dense Attention, Inter-block SSM, and Spatial AdaLN-Zero."""

import torch
import torch.nn as nn

from models.modules.attention import SparseGlobalAttention
from models.modules.ssm_mixer import Mamba2DMixer


class SpatialAdaLNZero(nn.Module):
    """Spatial Adaptive Layer Normalization (AdaLN-Zero) with coordinate density mapping.

    Injects spatial coordinates (x, y) into the block layers using weight modulation.
    """

    def __init__(self, dim: int) -> None:
        """Initializes SpatialAdaLNZero.

        Args:
            dim: Input channel dimension.
        """
        super().__init__()
        self.dim = dim
        # Linear layer to map coordinate density map to scale/shift/gating parameters
        self.modulation_proj = nn.Sequential(
            nn.Linear(2, dim),
            nn.SiLU(),
            nn.Linear(dim, 6 * dim),  # scale/shift/gate for 2 modules (Attention and SSM)
        )
        self.norm = nn.LayerNorm(dim, elementwise_affine=False)

    def forward(
        self, x: torch.Tensor, coords: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Forward pass for the Spatial AdaLN-Zero normalization.

        Args:
            x: Input tensor of shape (B, N, C).
            coords: Coordinate maps of shape (B, N, 2) where each coordinate is (x, y).

        Returns:
            Tuple containing modulated scale/shift/gate parameters.
        """
        # Map coordinates to AdaLN parameters
        # coords shape: (B, N, 2) -> average/pool or per-token modulation
        params = self.modulation_proj(coords)  # (B, N, 6 * dim)
        scale_a, shift_a, gate_a, scale_s, shift_s, gate_s = params.chunk(6, dim=-1)

        # Normalize input
        x_norm = self.norm(x)

        return x_norm, scale_a, shift_a, gate_a, scale_s, shift_s, gate_s


class Jamba2DBlock(nn.Module):
    """Jamba-2D block combining local Dense Attention, Inter-block SSM, and Spatial AdaLN-Zero."""

    def __init__(
        self,
        dim: int,
        num_heads: int = 8,
        head_dim: int = 64,
        state_dim: int = 64,
        block_size: int = 16,  # 16x16 tokens = 256 tokens per block
    ) -> None:
        """Initializes the Jamba-2D block.

        Args:
            dim: Input channel dimension.
            num_heads: Number of attention heads.
            head_dim: Dimensionality of each head.
            state_dim: SSM state dimension.
            block_size: Spatial block size for dense attention.
        """
        super().__init__()
        self.dim = dim
        self.block_size = block_size
        self.tokens_per_block = block_size * block_size

        # Spatial AdaLN-Zero for weight modulation and conditioning
        self.spatial_norm = SpatialAdaLNZero(dim)

        # Local Dense Attention inside the block (FlashAttention / dense dot-product)
        self.local_attn = nn.MultiheadAttention(
            embed_dim=dim, num_heads=num_heads, batch_first=True
        )

        # Inter-block SSM for global sequence and boundary crossing state transitions
        self.ssm_mixer = Mamba2DMixer(dim=dim, state_dim=state_dim)

    def _block_segment(self, x: torch.Tensor) -> tuple[torch.Tensor, int, int]:
        """Segments input grid sequence into blocks of size (block_size x block_size).

        Args:
            x: Input tensor of shape (B, H*W, C).

        Returns:
            Tuple: (segmented blocks of shape (B * Num_Blocks, block_size^2, C), original_H, original_W)
        """
        batch_size, seq_len, dim = x.shape
        grid_dim = int(seq_len**0.5)  # Assuming square grids
        h, w = grid_dim, grid_dim

        # Reshape to 2D grid: (B, H, W, C)
        x_grid = x.view(batch_size, h, w, dim)

        # Pad if dimensions are not divisible by block_size
        pad_h = (self.block_size - h % self.block_size) % self.block_size
        pad_w = (self.block_size - w % self.block_size) % self.block_size
        if pad_h > 0 or pad_w > 0:
            x_grid = nn.functional.pad(x_grid, (0, 0, 0, pad_w, 0, pad_h))

        h_padded, w_padded = x_grid.shape[1], x_grid.shape[2]

        # Partition into blocks
        # (B, H/B_s, B_s, W/B_s, B_s, C) -> permute to (B, H/B_s, W/B_s, B_s, B_s, C)
        # -> reshape to (B * Num_Blocks, B_s^2, C)
        blocks = x_grid.view(
            batch_size,
            h_padded // self.block_size,
            self.block_size,
            w_padded // self.block_size,
            self.block_size,
            dim,
        )
        blocks = blocks.permute(0, 1, 3, 2, 4, 5).contiguous()
        flat_blocks = blocks.view(-1, self.tokens_per_block, dim)

        return flat_blocks, h_padded, w_padded

    def _block_assemble(
        self, flat_blocks: torch.Tensor, batch_size: int, h: int, w: int
    ) -> torch.Tensor:
        """Reassembles segmented blocks back into the global sequence layout.

        Args:
            flat_blocks: Segmented blocks of shape (B * Num_Blocks, block_size^2, C).
            batch_size: Original batch size.
            h: Padded height.
            w: Padded width.

        Returns:
            Reassembled tensor of shape (B, H*W, C).
        """
        dim = flat_blocks.shape[-1]
        num_blocks_h = h // self.block_size
        num_blocks_w = w // self.block_size

        # Reshape flat_blocks back to grid representation
        blocks = flat_blocks.view(
            batch_size,
            num_blocks_h,
            num_blocks_w,
            self.block_size,
            self.block_size,
            dim,
        )
        blocks = blocks.permute(0, 1, 3, 2, 4, 5).contiguous()
        grid = blocks.view(batch_size, h, w, dim)

        # Flatten grid back to sequence
        return grid.view(batch_size, h * w, dim)

    def forward(self, x: torch.Tensor, coords: torch.Tensor) -> torch.Tensor:
        """Forward pass of the Jamba-2D block.

        Args:
            x: Input tensor of shape (B, N, C).
            coords: Coordinate maps of shape (B, N, 2).

        Returns:
            Output tensor of shape (B, N, C).
        """
        batch_size, seq_len, dim = x.shape

        # 1. Normalization & Spatial Modulation using AdaLN-Zero
        x_norm, scale_a, shift_a, gate_a, scale_s, shift_s, gate_s = self.spatial_norm(x, coords)

        # 2. Local Dense Attention within blocks
        # First, modulate norm output for Attention input
        x_attn_in = x_norm * (1 + scale_a) + shift_a
        # Segment into blocks
        blocks, h_padded, w_padded = self._block_segment(x_attn_in)
        # Execute self-attention inside blocks
        blocks_attn, _ = self.local_attn(blocks, blocks, blocks)
        # Reassemble to full sequence
        assembled_attn = self._block_assemble(blocks_attn, batch_size, h_padded, w_padded)
        # Gate and add residual
        # Handle padding truncation if necessary
        assembled_attn = assembled_attn[:, :seq_len, :]
        x = x + gate_a * assembled_attn

        # 3. Inter-block SSM scanning
        # Modulate norm output for SSM input
        x_ssm_in = x_norm * (1 + scale_s) + shift_s
        # SSM mixer expects (B, C, H, W)
        grid_dim = int(seq_len**0.5)
        x_ssm_grid = (
            x_ssm_in.view(batch_size, grid_dim, grid_dim, dim).permute(0, 3, 1, 2).contiguous()
        )
        ssm_out_grid = self.ssm_mixer(x_ssm_grid)  # (B, C, H, W)
        ssm_out = ssm_out_grid.permute(0, 2, 3, 1).contiguous().view(batch_size, seq_len, dim)

        # Gate and add residual
        x = x + gate_s * ssm_out

        return x


class Jamba2DBackbone(nn.Module):
    """Full Jamba-2D encoder/decoder backbone assembly."""

    def __init__(
        self,
        dim: int = 1024,
        num_layers: int = 12,
        num_heads: int = 16,
        head_dim: int = 64,
        state_dim: int = 64,
        block_size: int = 16,
    ) -> None:
        """Initializes the Backbone assembly.

        Args:
            dim: Input and hidden feature dimension.
            num_layers: Number of Jamba-2D Blocks.
            num_heads: Number of attention heads.
            head_dim: Dimensionality of each attention head.
            state_dim: SSM state dimension.
            block_size: Block size for local attention segment.
        """
        super().__init__()
        self.dim = dim
        self.num_layers = num_layers

        # List of block-level blocks
        self.blocks = nn.ModuleList(
            [
                Jamba2DBlock(
                    dim=dim,
                    num_heads=num_heads,
                    head_dim=head_dim,
                    state_dim=state_dim,
                    block_size=block_size,
                )
                for _ in range(num_layers)
            ]
        )

        # Bottleneck stage: Global attention to capture long-range coherence
        self.global_attn = SparseGlobalAttention(
            dim=dim,
            num_heads=num_heads,
            head_dim=head_dim,
        )
        self.norm = nn.LayerNorm(dim)

    def forward(self, x: torch.Tensor, coords: torch.Tensor | None = None) -> torch.Tensor:
        """Forward pass of the full Jamba-2D backbone.

        Args:
            x: Input latent sequence of shape (B, N, C).
            coords: Coordinate maps of shape (B, N, 2). If None, generated dynamically.

        Returns:
            Latent tensor of shape (B, N, C) after processing.
        """
        batch_size, seq_len, dim = x.shape

        if coords is None:
            # Generate dummy 2D grid coordinates scaled to [-1, 1]
            grid_dim = int(seq_len**0.5)
            xs = torch.linspace(-1, 1, grid_dim, device=x.device, dtype=x.dtype)
            ys = torch.linspace(-1, 1, grid_dim, device=x.device, dtype=x.dtype)
            grid_y, grid_x = torch.meshgrid(ys, xs, indexing="ij")
            coords = torch.stack([grid_x, grid_y], dim=-1)  # (H, W, 2)
            coords = coords.view(1, seq_len, 2).expand(batch_size, -1, -1)

        # Process through the stacked Jamba-2D blocks
        for block in self.blocks:
            x = block(x, coords)

        # Final global bottleneck attention block
        x_norm = self.norm(x)
        global_context = self.global_attn(x_norm)
        x = x + global_context

        return x
