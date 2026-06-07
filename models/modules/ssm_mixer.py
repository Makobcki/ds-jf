"""State-Space Model (SSM) 2D mixer implementation for spatial feature processing."""

import torch
import torch.nn as nn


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
    ) -> None:
        """Initializes the Mamba-2D Mixer.

        Args:
            dim: Input channel dimension.
            state_dim: State dimension for the discrete SSM.
            d_conv: 1D convolution kernel size for local feature mixing.
            expand: Expansion factor for inner dimension projection.
        """
        super().__init__()
        self.dim = dim
        self.state_dim = state_dim
        self.d_conv = d_conv
        self.expand = expand
        self.inner_dim = int(self.expand * self.dim)

        # Input projection
        self.in_proj = nn.Linear(dim, self.inner_dim * 2, bias=False)

        # Local spatial convolutions (depthwise)
        self.conv2d = nn.Conv2d(
            in_channels=self.inner_dim,
            out_channels=self.inner_dim,
            kernel_size=d_conv,
            padding="same",
            groups=self.inner_dim,
            bias=True,
        )

        # State-Space parameters projection
        # We need projections for delta, B, C parameters
        self.x_proj = nn.Linear(self.inner_dim, self.state_dim * 2 + self.inner_dim, bias=False)
        self.dt_proj = nn.Linear(self.inner_dim, self.inner_dim, bias=True)

        # A parameter (State transition matrix)
        self.A_log = nn.Parameter(
            torch.log(
                torch.arange(1, self.state_dim + 1).float().unsqueeze(0).repeat(self.inner_dim, 1)
            )
        )

        # Output projection
        self.out_proj = nn.Linear(self.inner_dim, dim, bias=False)

    def _associative_scan_1d(
        self, x: torch.Tensor, dt: torch.Tensor, A: torch.Tensor, B: torch.Tensor, C: torch.Tensor
    ) -> torch.Tensor:
        """Performs a parallel associative scan over a 1D sequence.

        Args:
            x: Input tensor of shape (B, L, D).
            dt: Time steps of shape (B, L, D).
            A: Transition matrix of shape (D, N).
            B: Input matrix of shape (B, L, N) or (B, L, 2*N + D).
            C: Output matrix of shape (B, L, N) or (B, L, 2*N + D).

        Returns:
            Output tensor of shape (B, L, D) after scan.
        """
        batch_size, seq_len, dim = x.shape

        # Parse B, C and x_ssm from B and C if they are the full projection tensor
        if B.shape[-1] == self.state_dim * 2 + self.inner_dim:
            B_parsed, C_parsed, x_ssm = torch.split(
                B, [self.state_dim, self.state_dim, self.inner_dim], dim=-1
            )
        else:
            B_parsed, C_parsed, x_ssm = B, C, x

        # Ensure dt is positive and compute transition matrices
        dt_soft = nn.functional.softplus(dt)  # (B, L, D)
        A_neg = -torch.exp(A)  # (D, N)

        # Discretize: dA = exp(dt * A), dB = dt * B, dB_x = dB * x
        # dt_expanded: (B, L, D, 1)
        dt_expanded = dt_soft.unsqueeze(-1)
        # A_expanded: (1, 1, D, N)
        A_expanded = A_neg.unsqueeze(0).unsqueeze(0)
        dA = torch.exp(dt_expanded * A_expanded)  # (B, L, D, N)

        # B_expanded: (B, L, 1, N)
        B_expanded = B_parsed.unsqueeze(-2)
        dB = dt_expanded * B_expanded  # (B, L, D, N)

        # x_ssm_expanded: (B, L, D, 1)
        x_ssm_expanded = x_ssm.unsqueeze(-1)
        dB_x = dB * x_ssm_expanded  # (B, L, D, N)

        # Run recurrence
        h = torch.zeros(batch_size, self.inner_dim, self.state_dim, device=x.device, dtype=x.dtype)
        y = torch.zeros(batch_size, seq_len, self.inner_dim, device=x.device, dtype=x.dtype)

        # C_expanded: (B, L, 1, N)
        C_expanded = C_parsed.unsqueeze(-2)

        for t in range(seq_len):
            h = dA[:, t] * h + dB_x[:, t]
            y[:, t, :] = torch.sum(h * C_expanded[:, t], dim=-1)

        return y

    def forward(self, x: torch.Tensor, routing_weights: torch.Tensor | None = None) -> torch.Tensor:
        """Forward pass for the 2D-SSM Mixer.

        Args:
            x: Input tensor of shape (B, C, H, W).
            routing_weights: Optional dynamic scanning routing weights of shape (B, D).

        Returns:
            Output tensor of shape (B, C, H, W).
        """
        batch_size, channels, h, w = x.shape
        # Reshape to channels last
        x_perm = x.permute(0, 2, 3, 1).contiguous()  # (B, H, W, C)

        # 1. Input projection
        projected = self.in_proj(x_perm)  # (B, H, W, 2 * inner_dim)
        x_inner, gate = projected.chunk(2, dim=-1)

        # 2. Local 2D Convolution for high-frequency features
        x_conv_in = x_inner.permute(0, 3, 1, 2).contiguous()  # (B, inner_dim, H, W)
        x_conv_out = self.conv2d(x_conv_in)
        x_conv_out = nn.functional.silu(x_conv_out)  # Activation

        # 3. Horizontal and Vertical scans
        # We flatten spatial dimensions for scans
        # Horizontal scan: (B, H, W, D) -> sequence length is W
        # Vertical scan: (B, W, H, D) -> sequence length is H
        x_flat_h = x_conv_out.permute(0, 2, 3, 1).contiguous()  # (B, H, W, inner_dim)
        x_flat_v = x_conv_out.permute(0, 3, 2, 1).contiguous()  # (B, W, H, inner_dim)

        # Compute SSM parameters for horizontal scan
        # Note: In a real Jamba-2D block, parameters are generated dynamically
        h_out = torch.zeros_like(x_flat_h)
        for i in range(x_flat_h.shape[1]):
            row = x_flat_h[:, i, :, :]  # (B, W, inner_dim)
            # Project row
            proj_row = self.x_proj(row)
            # dt, B, C parsing...
            dt = self.dt_proj(row)
            # associative scan
            h_out[:, i, :, :] = self._associative_scan_1d(row, dt, self.A_log, proj_row, proj_row)

        v_out = torch.zeros_like(x_flat_v)
        for j in range(x_flat_v.shape[1]):
            col = x_flat_v[:, j, :, :]  # (B, H, inner_dim)
            dt = self.dt_proj(col)
            proj_col = self.x_proj(col)
            v_out[:, j, :, :] = self._associative_scan_1d(col, dt, self.A_log, proj_col, proj_col)

        # Combine scans (if routing weights are present, they dynamic scale the paths)
        # Otherwise, simple average or summation
        if routing_weights is not None:
            # routing_weights scales the two paths
            h_out = h_out * routing_weights[:, 0].view(-1, 1, 1, 1)
            v_out = v_out.permute(0, 2, 1, 3) * routing_weights[:, 1].view(-1, 1, 1, 1)
            fused = h_out + v_out
        else:
            fused = h_out + v_out.permute(0, 2, 1, 3).contiguous()

        # Apply gate and output projection
        fused = fused * nn.functional.silu(gate)
        output = self.out_proj(fused)  # (B, H, W, dim)

        # Back to (B, C, H, W)
        return output.permute(0, 3, 1, 2).contiguous()
