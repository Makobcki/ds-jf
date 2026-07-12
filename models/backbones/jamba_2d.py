"""Jamba-2D Block-level Backbone utilizing Dense Attention, Inter-block SSM, and Spatial AdaLN-Zero."""

import contextlib
import typing

import torch
import torch.nn as nn

from models.modules.attention import (
    CrossAttention,
    FlashDenseAttention,
    RingAttention,
    SparseGlobalAttention,
)
from models.modules.controller import LearnedScanRouter
from models.modules.kv_cache import KVCache
from models.modules.ssm_mixer import Mamba2DMixer

try:
    from kernels.fp8_quantize import compress_weight_to_fp8, dequantize_from_fp8

    HAS_FP8 = True
except ImportError:
    HAS_FP8 = False


@contextlib.contextmanager
def mxfp8_activation_checkpointing(enabled: bool) -> typing.Iterator[None]:
    """Context manager to compress saved tensors to MXFP8 during forward pass."""
    if not enabled or not HAS_FP8:
        yield
        return

    # torch.compile (Dynamo) does not support tracing through saved_tensors_hooks
    if torch.compiler.is_compiling():
        yield
        return

    def pack(x: torch.Tensor) -> typing.Any:
        if x.dtype in (torch.float16, torch.bfloat16, torch.float32) and x.numel() > 1024:
            x_fp8, scale = compress_weight_to_fp8(x)
            return (True, x_fp8, scale, x.dtype)
        return (False, x)

    def unpack(packed: typing.Any) -> torch.Tensor:
        if packed[0]:
            _, x_fp8, scale, dtype = packed
            return dequantize_from_fp8(x_fp8, scale, out_dtype=dtype)
        return packed[1]

    with torch.autograd.graph.saved_tensors_hooks(pack, unpack):
        yield


class CPAllGather(torch.autograd.Function):
    """Differentiable All-Gather for Context Parallelism."""

    @staticmethod
    def forward(ctx: typing.Any, x_local: torch.Tensor, group: typing.Any) -> torch.Tensor:
        ctx.group = group
        import torch.distributed as dist

        world_size = dist.get_world_size(group)
        batch_size, local_seq_len, dim = x_local.shape
        out_tensor = torch.empty(
            batch_size, local_seq_len * world_size, dim, dtype=x_local.dtype, device=x_local.device
        )
        dist.all_gather_into_tensor(out_tensor, x_local, group=group)
        return out_tensor

    @staticmethod
    def backward(ctx: typing.Any, grad_output: torch.Tensor) -> tuple[torch.Tensor, None]:
        group = ctx.group
        import torch.distributed as dist

        rank = dist.get_rank(group)
        world_size = dist.get_world_size(group)
        chunk_size = grad_output.shape[1] // world_size
        grad_input = grad_output[:, rank * chunk_size : (rank + 1) * chunk_size, :]
        return grad_input, None


class AdaLNZero(nn.Module):
    """Adaptive Layer Normalization (AdaLN-Zero) with global conditioning.

    Injects global time/text conditioning into the block layers using weight modulation.
    """

    def __init__(self, dim: int) -> None:
        """Initializes AdaLNZero.

        Args:
            dim: Input channel dimension.
        """
        super().__init__()
        self.dim = dim
        # Projection layer for global conditioning embedding
        self.cond_proj = nn.Sequential(
            nn.SiLU(),
            nn.Linear(dim, 9 * dim),
        )

        # Zero-initialize the last linear layer for identity mapping at initialization
        nn.init.zeros_(self.cond_proj[-1].weight)  # type: ignore
        nn.init.zeros_(self.cond_proj[-1].bias)  # type: ignore

    def forward(
        self, cond_emb: torch.Tensor | None = None, batch_size: int = 1
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
        """Forward pass for the AdaLN-Zero normalization.

        Args:
            cond_emb: Optional joint conditioning embedding of shape (B, C).
            batch_size: Explicit batch size to use when cond_emb is None.

        Returns:
            Tuple containing modulated scale/shift/gate parameters.
        """
        # Incorporate global time/text conditioning if present
        if cond_emb is not None:
            params = self.cond_proj(cond_emb).unsqueeze(1)  # (B, 1, 9 * dim)
        else:
            params = torch.zeros(
                batch_size,
                1,
                9 * self.dim,
                device=self.cond_proj[-1].weight.device,  # type: ignore
                dtype=self.cond_proj[-1].weight.dtype,  # type: ignore
            )

        scale_a, shift_a, gate_a, scale_c, shift_c, gate_c, scale_s, shift_s, gate_s = [
            p.contiguous() for p in params.chunk(9, dim=-1)
        ]

        return scale_a, shift_a, gate_a, scale_c, shift_c, gate_c, scale_s, shift_s, gate_s


def fused_adaln_proj(
    x: torch.Tensor,
    scale_a: torch.Tensor,
    shift_a: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
) -> torch.Tensor:
    """Fuses AdaLN-Zero parameter application and first linear projection.

    Reduces memory bandwidth by applying AdaLN-Zero maps
    jointly with the input linear projection via a custom Triton kernel.
    """
    from kernels.fused_ops import fused_adaln_zero_mamba_first_layer

    scale_a_exp = scale_a
    shift_a_exp = shift_a

    qkv = typing.cast(typing.Callable[..., torch.Tensor], fused_adaln_zero_mamba_first_layer)(
        x,
        scale_a_exp,
        shift_a_exp,
        None,
        weight,
        bias,
    )

    return qkv


class Jamba2DBlock(nn.Module):
    """Jamba-2D block combining local Dense Attention, Inter-block SSM, and Spatial AdaLN-Zero."""

    def __init__(
        self,
        dim: int,
        num_heads: int = 8,
        head_dim: int = 64,
        state_dim: int = 64,
        block_size: int = 16,  # 16x16 tokens = 256 tokens per block
        scan_directions: int = 4,
        shift_size: int = 0,
        drop_path_rate: float = 0.0,
        drop_path_mode: str = "none",
    ) -> None:
        """Initializes the Jamba-2D block.

        Args:
            dim: Input channel dimension.
            num_heads: Number of attention heads.
            head_dim: Dimensionality of each head.
            state_dim: SSM state dimension.
            block_size: Spatial block size for dense attention.
            scan_directions: Number of scanning directions.
            shift_size: Number of pixels to shift the grid for cyclic block attention.
            drop_path_rate: Drop path probability.
            drop_path_mode: Mode of drop path, one of 'none', 'layer', 'standard', 'packing'.
        """
        super().__init__()
        self.dim = dim
        self.block_size = block_size
        self.tokens_per_block = block_size * block_size
        self.scan_directions = scan_directions
        self.shift_size = shift_size
        self.drop_path_rate = drop_path_rate
        self.drop_path_mode = drop_path_mode
        self._attn_masks = {}  # Cache for Swin-style cyclic shift masks

        # AdaLN-Zero for weight modulation and conditioning
        self.adaln = AdaLNZero(dim)

        # Local Dense Attention inside the block (SDPA → FlashAttention-2/3 on CUDA)
        self.cross_attn = CrossAttention(
            dim=dim,
            context_dim=1024,
            num_heads=num_heads,
            head_dim=head_dim,
        )

        # Local Dense Attention inside the block (SDPA → FlashAttention-2/3 on CUDA)
        self.local_attn = FlashDenseAttention(
            dim=dim,
            num_heads=num_heads,
            head_dim=head_dim,
        )

        # Inter-block SSM for global sequence and boundary crossing state transitions
        self.ssm_mixer = Mamba2DMixer(
            dim=dim, state_dim=state_dim, scan_directions=scan_directions, ssm_version="ssd"
        )

        # Learned Scan Router for content-dependent dynamic scanning path routing
        self.router = LearnedScanRouter(in_channels=dim, num_routes=scan_directions)

    def _block_segment(self, x: torch.Tensor, h: int, w: int) -> tuple[torch.Tensor, int, int]:
        """Segments input grid sequence into blocks of size (block_size x block_size).

        Args:
            x: Input tensor of shape (B, H*W, C) or (B, H, W, C).
            h: Height dimension of the grid.
            w: Width dimension of the grid.

        Returns:
            Tuple: (segmented blocks of shape (B * Num_Blocks, block_size^2, C), padded_H, padded_W)
        """
        if x.is_cuda:
            try:
                from kernels.fused_layout import fused_block_segment

                return fused_block_segment(x, h, w, self.block_size, self.shift_size)
            except ImportError:
                pass

        batch_size = x.shape[0]
        dim = x.shape[-1]

        # Reshape to 2D grid: (B, H, W, C)
        x_grid = x.view(batch_size, h, w, dim)

        # Pad if dimensions are not divisible by block_size
        # Avoid modulo operator (%) on dynamic shapes (h, w) to prevent PyTorch Inductor
        # SymPy bounds evaluation bugs involving negative exponents.
        h_padded = ((h + self.block_size - 1) // self.block_size) * self.block_size
        w_padded = ((w + self.block_size - 1) // self.block_size) * self.block_size
        pad_h = h_padded - h
        pad_w = w_padded - w
        if pad_h > 0 or pad_w > 0:
            x_grid = nn.functional.pad(x_grid, (0, 0, 0, pad_w, 0, pad_h))

        # Shift grid
        if self.shift_size > 0:
            x_grid = torch.roll(x_grid, shifts=(-self.shift_size, -self.shift_size), dims=(1, 2))

        h_padded, w_padded = x_grid.shape[1], x_grid.shape[2]

        # Partition into blocks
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
        self,
        flat_blocks: torch.Tensor,
        batch_size: int,
        h_padded: int,
        w_padded: int,
        h_orig: int,
        w_orig: int,
    ) -> torch.Tensor:
        """Reassembles segmented blocks back into the global sequence layout.

        Args:
            flat_blocks: Segmented blocks of shape (B * Num_Blocks, block_size^2, C).
            batch_size: Original batch size.
            h_padded: Padded height.
            w_padded: Padded width.
            h_orig: Original height.
            w_orig: Original width.

        Returns:
            Reassembled tensor of shape (B, H*W, C).
        """
        if flat_blocks.is_cuda:
            try:
                from kernels.fused_layout import fused_block_assemble

                return fused_block_assemble(
                    flat_blocks,
                    batch_size,
                    h_padded,
                    w_padded,
                    h_orig,
                    w_orig,
                    self.block_size,
                    self.shift_size,
                )
            except ImportError:
                pass

        dim = flat_blocks.shape[-1]
        num_blocks_h = h_padded // self.block_size
        num_blocks_w = w_padded // self.block_size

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
        grid = blocks.view(batch_size, h_padded, w_padded, dim)

        if self.shift_size > 0:
            grid = torch.roll(grid, shifts=(self.shift_size, self.shift_size), dims=(1, 2))

        # Crop the padded area in 2D space to prevent sequence scrambling
        grid_cropped = grid[:, :h_orig, :w_orig, :]

        # Flatten grid back to sequence
        return grid_cropped.reshape(batch_size, h_orig * w_orig, dim)

    def forward(
        self,
        x: torch.Tensor,
        coords: torch.Tensor,
        cond_emb: torch.Tensor | None = None,
        text_cond: torch.Tensor | None = None,
        h: int | None = None,
        w: int | None = None,
        kv_cache: KVCache | None = None,
        router_losses: list[torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Forward pass of the Jamba-2D block.

        Args:
            x: Input grid of shape (B, h_orig, w_orig, dim).
            coords: Unused compatibility arg.
            cond_emb: Optional conditioning embedding.
            text_cond: Optional text conditioning sequence.
            h: Height.
            w: Width.
            kv_cache: Optional kv cache dict.
            router_losses: Optional list to append routing losses.

        Returns:
            Output tensor of shape (B, N, C).
        """
        batch_size, seq_len, dim = x.shape

        if h is None or w is None:
            import math

            h = w = math.isqrt(seq_len)

        # Removed router loss reset to avoid side effects

        from models.modules.droppath import apply_droppath

        drop_prob = self.drop_path_rate if self.training else 0.0

        scale_a, shift_a, gate_a, scale_c, shift_c, gate_c, scale_s, shift_s, gate_s = self.adaln(
            cond_emb, batch_size=batch_size
        )

        # 1. Normalization parameters using AdaLN-Zero and Local Dense Attention
        def local_attn_fn(
            x_in: torch.Tensor,
            coords_in: torch.Tensor,
            scale_a_in: torch.Tensor,
            shift_a_in: torch.Tensor,
            gate_a_in: torch.Tensor,
        ) -> torch.Tensor:
            qkv = fused_adaln_proj(
                x_in,
                scale_a_in,
                shift_a_in,
                self.local_attn.in_proj.weight,
                self.local_attn.in_proj.bias,
            )
            blocks, h_padded, w_padded = self._block_segment(qkv, h, w)
            coords_blocks, _, _ = self._block_segment(coords_in, h, w)

            attn_mask = None
            if self.shift_size > 0:
                mask_key = (h_padded, w_padded, x_in.shape[0], x_in.dtype, x_in.device)
                if mask_key in self._attn_masks:
                    attn_mask = self._attn_masks[mask_key]
                else:
                    img_mask = torch.zeros((1, h_padded, w_padded, 1), device=x_in.device)
                    h_slices = (
                        slice(0, -self.block_size),
                        slice(-self.block_size, -self.shift_size),
                        slice(-self.shift_size, None),
                    )
                    w_slices = (
                        slice(0, -self.block_size),
                        slice(-self.block_size, -self.shift_size),
                        slice(-self.shift_size, None),
                    )
                    cnt = 0
                    for h_s in h_slices:
                        for w_s in w_slices:
                            img_mask[:, h_s, w_s, :] = cnt
                            cnt += 1
                    img_mask = torch.roll(
                        img_mask, shifts=(-self.shift_size, -self.shift_size), dims=(1, 2)
                    )
                    mask_windows = (
                        img_mask.view(
                            1,
                            h_padded // self.block_size,
                            self.block_size,
                            w_padded // self.block_size,
                            self.block_size,
                            1,
                        )
                        .permute(0, 1, 3, 2, 4, 5)
                        .contiguous()
                        .view(-1, self.block_size * self.block_size)
                    )
                    diff = mask_windows.unsqueeze(1) - mask_windows.unsqueeze(2)
                    mask = diff == 0
                    attn_mask = mask.unsqueeze(1).repeat(x_in.shape[0], 1, 1, 1)
                    attn_mask = attn_mask.expand(-1, self.local_attn.num_heads, -1, -1)
                    self._attn_masks[mask_key] = attn_mask
                    if len(self._attn_masks) > 16:
                        # Prevent memory leak for dynamic shapes
                        self._attn_masks.pop(next(iter(self._attn_masks)))

            blocks_attn = self.local_attn(
                blocks,
                coords=coords_blocks,
                kv_cache=kv_cache,
                pre_projected=True,
                attn_mask=attn_mask,
                grid_dim=(h, w),
            )
            assembled_attn = self._block_assemble(
                blocks_attn, x_in.shape[0], h_padded, w_padded, h, w
            )
            return gate_a_in * assembled_attn

        x = apply_droppath(
            x,
            drop_prob,
            self.drop_path_mode,
            local_attn_fn,
            batch_kwargs={
                "coords_in": coords,
                "scale_a_in": scale_a,
                "shift_a_in": shift_a,
                "gate_a_in": gate_a,
            },
            static_kwargs={},
        )

        # 2. Cross Attention
        if text_cond is not None:

            def cross_attn_fn(
                x_in: torch.Tensor,
                text_cond_in: torch.Tensor,
                scale_c_in: torch.Tensor,
                shift_c_in: torch.Tensor,
                gate_c_in: torch.Tensor,
            ) -> torch.Tensor:
                from kernels.fused_adaln import fused_adaln

                if x_in.is_cuda:
                    x_cross_mod = fused_adaln(x_in, scale_c_in, shift_c_in)  # pyright: ignore[reportCallIssue]
                else:
                    x_norm = torch.nn.functional.layer_norm(x_in, (x_in.shape[-1],))
                    x_cross_mod = x_norm * (1 + scale_c_in) + shift_c_in
                cross_out = self.cross_attn(x_cross_mod, text_cond_in)
                return gate_c_in * cross_out

            x = apply_droppath(
                x,
                drop_prob,
                self.drop_path_mode,
                cross_attn_fn,
                batch_kwargs={
                    "text_cond_in": text_cond,
                    "scale_c_in": scale_c,
                    "shift_c_in": shift_c,
                    "gate_c_in": gate_c,
                },
                static_kwargs={},
            )

        # 3. Inter-block SSM
        router_loss_container = [None]

        def ssm_fn(
            x_in: torch.Tensor,
            scale_s_in: torch.Tensor,
            shift_s_in: torch.Tensor,
            gate_s_in: torch.Tensor,
        ) -> torch.Tensor:
            scale_s_exp = scale_s_in
            shift_s_exp = shift_s_in

            import typing

            from kernels.fused_ops import fused_adaln_zero_mamba_first_layer

            x_ssm_in = typing.cast(
                typing.Callable[..., torch.Tensor], fused_adaln_zero_mamba_first_layer
            )(x_in, scale_s_exp, shift_s_exp, None)
            x_ssm_grid = x_ssm_in.view(x_in.shape[0], h, w, dim).permute(0, 3, 1, 2).contiguous()
            # Learnable Content-dependent Scan Routing
            routing_weights = None
            if hasattr(self, "router"):
                routing_weights, r_loss = self.router(x_ssm_grid)
                if router_loss_container is not None:
                    router_loss_container[0] = r_loss

            # Mamba-2D Mixer
            ssm_out_grid = self.ssm_mixer(x_ssm_grid, routing_weights=routing_weights)
            ssm_out = (
                ssm_out_grid.permute(0, 2, 3, 1).contiguous().reshape(x_in.shape[0], h * w, dim)
            )
            return gate_s_in * ssm_out

        x = apply_droppath(
            x,
            drop_prob,
            self.drop_path_mode,
            ssm_fn,
            batch_kwargs={
                "scale_s_in": scale_s,
                "shift_s_in": shift_s,
                "gate_s_in": gate_s,
            },
            static_kwargs={},
        )

        return x, router_loss_container[0]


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
        scan_directions: int = 4,
        drop_path_rate: float = 0.0,
        drop_path_mode: str = "none",
    ) -> None:
        """Initializes the Backbone assembly.

        Args:
            dim: Input and hidden feature dimension.
            num_layers: Number of Jamba-2D Blocks.
            num_heads: Number of attention heads.
            head_dim: Dimensionality of each attention head.
            state_dim: SSM state dimension.
            block_size: Block size for local attention segment.
            scan_directions: Number of scanning directions.
            drop_path_rate: Maximum Drop path probability.
            drop_path_mode: Mode of drop path, one of 'none', 'layer', 'standard', 'packing'.
        """
        super().__init__()
        self.dim = dim
        self.num_layers = num_layers
        self.activation_precision = "BF16"

        # List of block-level blocks
        self.blocks = nn.ModuleList(
            [
                Jamba2DBlock(
                    dim=dim,
                    num_heads=num_heads,
                    head_dim=head_dim,
                    state_dim=state_dim,
                    block_size=block_size,
                    scan_directions=scan_directions,
                    shift_size=0 if (i % 2 == 0) else block_size // 2,
                    drop_path_rate=drop_path_rate * (i / max(1, num_layers - 1)),
                    drop_path_mode=drop_path_mode,
                )
                for i in range(num_layers)
            ]
        )

        # Bottleneck stage: Global attention to capture long-range coherence
        self.global_attn = SparseGlobalAttention(
            dim=dim,
            num_heads=num_heads,
            head_dim=head_dim,
        )
        self.ring_attn = RingAttention(
            dim=dim,
            num_heads=num_heads,
            head_dim=head_dim,
        )
        self.norm = nn.LayerNorm(dim)

    def forward(
        self,
        x: torch.Tensor,
        coords: torch.Tensor | None = None,
        cond_emb: torch.Tensor | None = None,
        text_cond: torch.Tensor | None = None,
        h: int | None = None,
        w: int | None = None,
        kv_caches: list[KVCache] | None = None,
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        """Forward pass of the full Jamba-2D backbone.

        Args:
            x: Input latent sequence of shape (B, N, C).
            coords: Coordinate maps of shape (B, N, 2). If None, generated dynamically.
            cond_emb: Optional joint conditioning embedding of shape (B, C).
            text_cond: Optional text conditioning embeddings.
            h: Optional height dimension of the grid.
            w: Optional width dimension of the grid.
            kv_caches: Optional list of KVCache objects per layer.

        Returns:
            Tuple of:
              - Latent tensor of shape (B, N, C) after processing.
              - List of router loss tensors.
        """
        batch_size, seq_len, dim = x.shape

        if h is None or w is None:
            import math

            grid_dim = math.isqrt(seq_len)
            h = w = grid_dim

        if coords is None:
            # Generate dummy 2D grid coordinates scaled to [-1, 1]
            xs = torch.linspace(-1, 1, w, device=x.device, dtype=x.dtype)
            ys = torch.linspace(-1, 1, h, device=x.device, dtype=x.dtype)
            grid_y, grid_x = torch.meshgrid(ys, xs, indexing="ij")
            coords = torch.stack([grid_x, grid_y], dim=-1)  # (H, W, 2)
            coords = (
                torch.stack([grid_x, grid_y], dim=-1).view(1, seq_len, 2).expand(batch_size, -1, -1)
            )

        router_losses = []
        # Process through the stacked Jamba-2D blocks
        for i, block in enumerate(self.blocks):
            layer_cache = kv_caches[i] if kv_caches is not None else None

            # Skip block if packing drop_path triggers
            if (
                self.training
                and block.drop_path_mode == "packing"
                and torch.rand(1).item() < block.drop_path_rate  # pyright: ignore
            ):  # type: ignore
                continue

            # Disable checkpointing if kv_cache is used to prevent state mutation during recomputation
            if (
                self.training
                and getattr(self, "gradient_checkpointing", False)
                and layer_cache is None
            ):
                from torch.utils.checkpoint import checkpoint

                use_mxfp8 = getattr(self, "activation_precision", "BF16") in (
                    "MXFP8",
                    "FP8",
                    "NVFP8",
                )

                with mxfp8_activation_checkpointing(use_mxfp8):
                    x, r_loss = checkpoint(  # type: ignore
                        block,
                        x,
                        coords,
                        cond_emb,
                        text_cond,
                        h,
                        w,
                        None,
                        None,
                        use_reentrant=False,
                    )
                    if r_loss is not None:
                        router_losses.append(r_loss)
            else:
                x, r_loss = block(
                    x,
                    coords=coords,
                    cond_emb=cond_emb,
                    text_cond=text_cond,
                    h=h,
                    w=w,
                    kv_cache=layer_cache,
                    router_losses=None,
                )
                if r_loss is not None:
                    router_losses.append(r_loss)

        # Final global bottleneck attention block
        x_norm = self.norm(x)

        import torch.distributed as dist

        cp_group = None
        try:
            from training.utils.topology import get_cp_group

            cp_group = get_cp_group()
        except ImportError:
            pass

        if cp_group is not None and dist.is_initialized() and dist.get_world_size(cp_group) > 1:
            rank = dist.get_rank(cp_group)
            world_size = dist.get_world_size(cp_group)

            # Shard sequence for Context Parallelism
            chunk_size = seq_len // world_size
            if seq_len % world_size != 0:
                raise ValueError(
                    f"Sequence length {seq_len} not divisible by CP world size {world_size}"
                )

            x_local = x_norm[:, rank * chunk_size : (rank + 1) * chunk_size, :]

            # Compute exact global attention via Ring Attention
            local_context = self.ring_attn(x_local, group=cp_group)

            # All-gather the results back to the full sequence (differentiable)
            global_context = CPAllGather.apply(local_context, cp_group)
        else:
            global_context = self.global_attn(x_norm, grid_dim=(h, w))

        x = x + global_context

        return x, router_losses


class TimeStepEmbedding(nn.Module):
    """Sinusoidal time-step embedding projected via MLP."""

    def __init__(self, dim: int) -> None:
        """Initializes the TimeStepEmbedding module.

        Args:
            dim: Dimension of embedding.
        """
        super().__init__()
        self.dim = dim
        self.mlp = nn.Sequential(
            nn.Linear(dim, dim),
            nn.SiLU(),
            nn.Linear(dim, dim),
        )

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        """Forward pass projecting time steps to embeddings.

        Args:
            t: Time steps of shape (B,).

        Returns:
            Time step embeddings of shape (B, dim).
        """
        import math

        half_dim = self.dim // 2
        # frequency factor:
        emb = math.log(10000) / (half_dim - 1)
        emb = torch.exp(torch.arange(half_dim, device=t.device) * -emb)
        emb = t.unsqueeze(1) * 1000.0 * emb.unsqueeze(0)
        emb = torch.cat([torch.sin(emb), torch.cos(emb)], dim=-1)
        if emb.shape[-1] < self.dim:
            emb = nn.functional.pad(emb, (0, self.dim - emb.shape[-1]))
        emb = emb.to(dtype=t.dtype)
        return self.mlp(emb)


class DualSpaceJambaFlow(nn.Module):
    """Wrapper model class that embeds input latents, integrates time step and text conditioning, runs the Jamba-2D backbone, and projects back."""

    def __init__(
        self, backbone: Jamba2DBackbone, latent_channels: int = 16, patch_size: int = 2
    ) -> None:
        """Initializes the wrapper.

        Args:
            backbone: The Jamba2DBackbone instance.
            latent_channels: Dimensionality of latent channels.
            patch_size: Patch size to reduce sequence length (default: 2).
        """
        super().__init__()
        self.backbone = backbone
        self.dim = backbone.dim
        self.latent_channels = latent_channels
        self.patch_size = patch_size

        # Input projection: projects patches to dim
        self.input_proj = nn.Conv2d(
            latent_channels, self.dim, kernel_size=patch_size, stride=patch_size
        )

        # Time embedding
        self.time_embed = TimeStepEmbedding(self.dim)

        # Text conditioning embedding projection
        self.text_proj = nn.Linear(1024, self.dim)

        # Output projection: projects dim back to patches
        self.output_proj = nn.Sequential(
            nn.ConvTranspose2d(
                self.dim, latent_channels, kernel_size=patch_size, stride=patch_size
            ),
            nn.Conv2d(latent_channels, latent_channels, kernel_size=3, padding=1),
        )

        # Zero-initialize the final output layer for Continuous Flow Matching
        final_layer = typing.cast(nn.Conv2d, self.output_proj[-1])
        nn.init.zeros_(final_layer.weight)
        if final_layer.bias is not None:
            nn.init.zeros_(final_layer.bias)

    def forward(
        self,
        x: torch.Tensor,
        t: torch.Tensor,
        cond: torch.Tensor,
        kv_caches: list[KVCache] | None = None,
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        """Forward pass of the wrapper model.

        Args:
            x: Input latent tensor of shape (B, C_latent, H, W).
            t: Time steps tensor of shape (B,).
            cond: Conditioning tensor of shape (B, L, D_cond).
            kv_caches: Optional list of KVCache objects per layer.

        Returns:
            Tuple of Predicted velocity tensor of shape (B, C_latent, H, W) and router losses.
        """
        # 1. Handle input shape: x must be (B, C, H, W)
        if x.ndim != 4:
            raise ValueError(f"DualSpaceJambaFlow expects 4D input (B, C, H, W), got {x.ndim}D")

        b, c, h, w = x.shape
        p = self.patch_size

        # Ensure divisibility
        if h % p != 0 or w % p != 0:
            raise ValueError(f"Input dimensions ({h}, {w}) must be divisible by patch_size {p}")

        h_p, w_p = h // p, w // p

        # Patchify and project input to model dimension
        x_proj = self.input_proj(x)  # (B, dim, H/p, W/p)
        x_proj = x_proj.flatten(2).transpose(1, 2).contiguous()  # (B, H/p*W/p, dim)

        # 3. Compute conditioning embedding
        # Time step embedding
        time_emb = self.time_embed(t)  # (B, dim)

        # Text embedding average pool and projection
        # We compute pool before padding the seq_len to preserve exact means
        text_pooled = cond.mean(dim=1)  # (B, D_cond)
        text_emb = self.text_proj(text_pooled)  # (B, dim)
        # Joint conditioning embedding
        cond_emb = time_emb + text_emb  # (B, dim)

        # 4. Pass through backbone
        # 6. Run backbone
        out, r_losses = self.backbone(
            x_proj,
            cond_emb=cond_emb,
            text_cond=cond,
            h=h_p,
            w=w_p,
            kv_caches=kv_caches,
        )

        # 7. Output projection: project back to patches
        out = out.transpose(1, 2).contiguous().view(b, self.dim, h_p, w_p)
        out = self.output_proj(out)  # (B, C, H, W)

        return out, r_losses
