"""State-Space Model (SSM) 2D mixer implementation for spatial feature processing."""

import torch
import torch.nn as nn

from models.modules.quantized_linear import QuantizedLinear


class Mamba2DMixer(nn.Module):
    """Mamba-2D State-Space Model Mixer for processing 2D token grids.

    It maps 2D spatial features to sequence dimensions, executing bidirectional
    parallel scans across horizontal and vertical axes.
    """

    def __init__(
        self,
        dim: int,
        state_dim: int = 64,
        d_conv: int = 4,
        expand: int = 2,
        scan_directions: int = 4,
        ssm_version: str = "v1",
        dt_rank: int | str = "auto",
        n_heads: int | str = "auto",
    ) -> None:
        """Initializes the Mamba-2D Mixer.

        Args:
            dim: Input channel dimension.
            state_dim: State dimension for the discrete SSM.
            d_conv: 1D convolution kernel size for local feature mixing.
            expand: Expansion factor for inner dimension projection.
            scan_directions: Number of scan directions (2 or 4).
            ssm_version: SSM formulation version ("v1" or "ssd").
            dt_rank: Rank of the delta projection for SSD.
            n_heads: Number of heads for SSD multi-head structured matrix.
        """
        super().__init__()
        self.dim = dim
        self.state_dim = state_dim
        self.d_conv = d_conv
        self.expand = expand
        self.inner_dim = int(self.expand * self.dim)
        self.scan_directions = scan_directions
        self.ssm_version = ssm_version

        # Input projection
        self.in_proj = QuantizedLinear(dim, self.inner_dim * 2, bias=False)

        # Local spatial convolutions (depthwise)
        self.conv2d = nn.Conv2d(
            in_channels=self.inner_dim,
            out_channels=self.inner_dim,
            kernel_size=d_conv,
            padding="same",
            groups=self.inner_dim,
            bias=True,
        )

        if self.ssm_version == "ssd":
            import math

            self.dt_rank = math.ceil(self.dim / 16) if dt_rank == "auto" else dt_rank
            self.n_heads: int = (
                self.inner_dim // self.state_dim if n_heads == "auto" else int(n_heads)
            )
            self.head_dim = self.inner_dim // self.n_heads
            assert self.inner_dim % self.n_heads == 0, "inner_dim must be divisible by n_heads"

            # Multi-head structured matrix (A_log is per-head scalar)
            self.A_log = nn.Parameter(torch.empty(self.n_heads))
            nn.init.uniform_(self.A_log, -2.0, -1.0)

            # Fused Discretization weights
            self.W_B = nn.Parameter(torch.empty(self.n_heads, self.state_dim, self.inner_dim))
            self.W_C = nn.Parameter(torch.empty(self.n_heads, self.state_dim, self.inner_dim))
            self.W_dt = nn.Parameter(torch.empty(self.n_heads, self.inner_dim))
            self.dt_bias = nn.Parameter(torch.empty(self.n_heads))

            nn.init.kaiming_uniform_(self.W_B, a=math.sqrt(5))
            nn.init.kaiming_uniform_(self.W_C, a=math.sqrt(5))
            nn.init.kaiming_uniform_(self.W_dt, a=math.sqrt(5))
            nn.init.zeros_(self.dt_bias)
        else:
            # State-Space parameters projection
            self.x_proj = QuantizedLinear(
                self.inner_dim, self.state_dim * 2 + self.inner_dim, bias=False
            )
            self.dt_proj = QuantizedLinear(self.inner_dim, self.inner_dim, bias=True)

            # A parameter (State transition matrix)
            self.A_log = nn.Parameter(
                torch.log(
                    torch.arange(1, self.state_dim + 1)
                    .float()
                    .unsqueeze(0)
                    .repeat(self.inner_dim, 1)
                )
            )

        # Output projection
        self.out_proj = QuantizedLinear(self.inner_dim, dim, bias=False)

    def _run_scan(self, x_flat: torch.Tensor) -> torch.Tensor:
        """Helper to run v1 parallel scan."""
        b, l1, l2, d = x_flat.shape
        x_batched = x_flat.view(b * l1, l2, d)

        proj = self.x_proj(x_batched)
        dt = self.dt_proj(x_batched)
        out_batched = self._associative_scan_1d(x_batched, dt, self.A_log, proj, proj)

        return out_batched.view(b, l1, l2, d)

    def _associative_scan_1d(
        self, x: torch.Tensor, dt: torch.Tensor, A: torch.Tensor, B: torch.Tensor, C: torch.Tensor
    ) -> torch.Tensor:
        """Performs a parallel associative scan over a 1D sequence using a fused Triton kernel.

        Args:
            x: Input tensor of shape (B, L, D).
            dt: Time steps of shape (B, L, D).
            A: Transition matrix of shape (D, N).
            B: Input matrix of shape (B, L, N) or (B, L, 2*N + D).
            C: Output matrix of shape (B, L, N) or (B, L, 2*N + D).

        Returns:
            Output tensor of shape (B, L, D) after scan.
        """
        from kernels.parallel_scan import fused_mamba_scan_1d

        # Parse B, C and x_ssm from B and C if they are the full projection tensor
        if B.shape[-1] == self.state_dim * 2 + self.inner_dim:
            B_parsed, C_parsed, x_ssm = torch.split(
                B, [self.state_dim, self.state_dim, self.inner_dim], dim=-1
            )
        else:
            B_parsed, C_parsed, x_ssm = B, C, x

        # The Triton kernel expects raw inputs and will compute softplus(dt) and -exp(A) internally.
        y = fused_mamba_scan_1d(x_ssm, dt, A, B_parsed, C_parsed)
        return y

    def _shift_grid(self, x: torch.Tensor, direction: str = "right") -> torch.Tensor:
        """Shifts each row of the grid by its index to allow diagonal scans via column operations.

        Args:
            x: Tensor of shape (B, C, H, W).
            direction: "right" for anti-diagonal, "left" for diagonal.

        Returns:
            Shifted grid of shape (B, C, H, W).
        """
        B, C, H, W = x.shape
        shifts = torch.arange(H, device=x.device).unsqueeze(-1)
        if direction == "left":
            shifts = -shifts

        indices = (torch.arange(W, device=x.device) - shifts) % W
        indices = indices.view(1, 1, H, W).expand(B, C, H, W)
        return torch.gather(x, dim=-1, index=indices)

    def _unshift_grid(self, x: torch.Tensor, direction: str = "right") -> torch.Tensor:
        """Reverses the grid row shifting operation.

        Args:
            x: Tensor of shape (B, C, H, W).
            direction: "right" or "left".

        Returns:
            Unshifted grid of shape (B, C, H, W).
        """
        B, C, H, W = x.shape
        shifts = torch.arange(H, device=x.device).unsqueeze(-1)
        if direction == "left":
            shifts = -shifts

        indices = (torch.arange(W, device=x.device) + shifts) % W
        indices = indices.view(1, 1, H, W).expand(B, C, H, W)
        return torch.gather(x, dim=-1, index=indices)

    def forward(
        self,
        x: torch.Tensor,
        routing_weights: torch.Tensor | None = None,
        pre_projected: bool = False,
    ) -> torch.Tensor:
        """Forward pass for the 2D-SSM Mixer.

        Args:
            x: Input tensor of shape (B, C, H, W) or (B, 2*inner_dim, H, W) if pre_projected=True.
            routing_weights: Optional dynamic scanning routing weights of shape (B, D).
            pre_projected: If True, skips the input projection.

        Returns:
            Output tensor of shape (B, C, H, W).
        """
        batch_size, channels, h, w = x.shape
        # Reshape to channels last
        x_perm = x.permute(0, 2, 3, 1).contiguous()  # (B, H, W, C)

        # 1. Input projection
        projected = x_perm if pre_projected else self.in_proj(x_perm)  # (B, H, W, 2 * inner_dim)

        x_inner, gate = projected.chunk(2, dim=-1)

        # 2. Local 2D Convolution for high-frequency features
        x_conv_in = x_inner.permute(0, 3, 1, 2).contiguous()  # (B, inner_dim, H, W)
        x_conv_out = self.conv2d(x_conv_in)
        x_conv_out = nn.functional.silu(x_conv_out)  # Activation

        # 3. Parallel Scans (Horizontal, Vertical, and optionally Diagonal/Anti-Diagonal)
        if self.ssm_version == "ssd":
            from kernels.fused_scan_2d import fused_2d_scan

            x_grid = x_conv_out.permute(0, 2, 3, 1).contiguous()

            # Fused discretization scan
            fused = fused_2d_scan(
                x=x_grid,
                A=self.A_log,
                W_B=self.W_B,
                W_C=self.W_C,
                W_dt=self.W_dt,
                dt_bias=self.dt_bias,
                head_dim=self.head_dim,
            )
            fused = fused.view(batch_size, h, w, self.inner_dim)
        else:
            # Horizontal scan: (B, H, W, D) -> sequence length is W
            x_flat_h = x_conv_out.permute(0, 2, 3, 1).contiguous()  # (B, H, W, inner_dim)
            h_out = self._run_scan(x_flat_h)

            # Vertical scan: (B, W, H, D) -> sequence length is H
            x_flat_v = x_conv_out.permute(0, 3, 2, 1).contiguous()  # (B, W, H, inner_dim)
            v_out = self._run_scan(x_flat_v)

            # Diagonal and Anti-Diagonal scans if enabled
            if self.scan_directions == 4:
                # Diagonal scan: Shift left, then scan columns (sequence length is H)
                x_flat_d = (
                    self._shift_grid(x_conv_out, "left").permute(0, 3, 2, 1).contiguous()
                )  # (B, W, H, inner_dim)
                d_out_flat = self._run_scan(x_flat_d)
                d_out_grid = d_out_flat.permute(0, 3, 2, 1).contiguous()  # (B, C, H, W)
                d_out = (
                    self._unshift_grid(d_out_grid, "left").permute(0, 2, 3, 1).contiguous()
                )  # (B, H, W, C)

                # Anti-Diagonal scan: Shift right, then scan columns (sequence length is H)
                x_flat_ad = (
                    self._shift_grid(x_conv_out, "right").permute(0, 3, 2, 1).contiguous()
                )  # (B, W, H, inner_dim)
                ad_out_flat = self._run_scan(x_flat_ad)
                ad_out_grid = ad_out_flat.permute(0, 3, 2, 1).contiguous()  # (B, C, H, W)
                ad_out = (
                    self._unshift_grid(ad_out_grid, "right").permute(0, 2, 3, 1).contiguous()
                )  # (B, H, W, C)

            # 4. Combine scans based on routing weights
            if routing_weights is not None:
                num_routes = routing_weights.shape[-1]
                if num_routes == 4 and self.scan_directions == 4:
                    h_out = h_out * routing_weights[:, 0].view(-1, 1, 1, 1)
                    v_out = v_out.permute(0, 2, 1, 3).contiguous() * routing_weights[:, 1].view(
                        -1, 1, 1, 1
                    )
                    d_out = d_out * routing_weights[:, 2].view(-1, 1, 1, 1)
                    ad_out = ad_out * routing_weights[:, 3].view(-1, 1, 1, 1)
                    fused = h_out + v_out + d_out + ad_out
                else:
                    # Fallback if routing weights has fewer routes
                    h_out = h_out * routing_weights[:, 0].view(-1, 1, 1, 1)
                    v_out = v_out.permute(0, 2, 1, 3).contiguous() * routing_weights[:, 1].view(
                        -1, 1, 1, 1
                    )
                    fused = h_out + v_out
                    if self.scan_directions == 4:
                        fused = fused + d_out + ad_out
            else:
                if self.scan_directions == 4:
                    fused = h_out + v_out.permute(0, 2, 1, 3).contiguous() + d_out + ad_out
                else:
                    fused = h_out + v_out.permute(0, 2, 1, 3).contiguous()

        # Apply gate and output projection
        fused = fused * nn.functional.silu(gate)
        output = self.out_proj(fused)  # (B, H, W, dim)

        # Back to (B, C, H, W)
        return output.permute(0, 3, 1, 2).contiguous()
