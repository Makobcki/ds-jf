"""Linearized and compressed attention module for global context integration."""

import math

import torch
import torch.nn as nn


class SparseGlobalAttention(nn.Module):
    """Linearized key-value pooling attention (Linformer-style).

    Reduces the complexity of self-attention from O(N^2) to O(N * K) where K
    is the projected sequence length (rank). Suitable for global context.
    """

    def __init__(
        self,
        dim: int,
        num_heads: int = 8,
        head_dim: int = 64,
        proj_seq_len: int = 256,  # The fixed rank K
    ) -> None:
        """Initializes the SparseGlobalAttention module.

        Args:
            dim: Input channel dimension.
            num_heads: Number of attention heads.
            head_dim: Dimensionality of each head.
            proj_seq_len: Target sequence length (rank K) to project Key and Value tensors.
        """
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.proj_seq_len = proj_seq_len
        self.inner_dim = num_heads * head_dim

        self.q_proj = nn.Linear(dim, self.inner_dim, bias=False)
        self.k_proj = nn.Linear(dim, self.inner_dim, bias=False)
        self.v_proj = nn.Linear(dim, self.inner_dim, bias=False)

        # Key-Value projection matrices for sequence dimension reduction (Linformer-style)
        # Assuming maximum spatial sequence length (e.g. 4096 tokens)
        self.max_seq_len = 4096
        self.e_proj = nn.Parameter(
            torch.randn(self.proj_seq_len, self.max_seq_len) / math.sqrt(self.proj_seq_len)
        )
        self.f_proj = nn.Parameter(
            torch.randn(self.proj_seq_len, self.max_seq_len) / math.sqrt(self.proj_seq_len)
        )

        self.out_proj = nn.Linear(self.inner_dim, dim, bias=False)
        self.scale = 1.0 / math.sqrt(self.head_dim)

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        """Forward pass of the SparseGlobalAttention.

        Args:
            x: Input tensor of shape (B, N, C), where N is sequence length (H * W).
            mask: Optional attention mask.

        Returns:
            Output tensor of shape (B, N, C).
        """
        batch_size, seq_len, dim = x.shape
        h = self.num_heads

        # Compute Q, K, V
        q = self.q_proj(x)  # (B, N, h * d)
        k = self.k_proj(x)  # (B, N, h * d)
        v = self.v_proj(x)  # (B, N, h * d)

        # Reshape Q: (B, h, N, d)
        q = q.view(batch_size, seq_len, h, self.head_dim).permute(0, 2, 1, 3)

        # Transpose K, V for sequence projection: (B, h, d, N)
        k_trans = k.view(batch_size, seq_len, h, self.head_dim).permute(0, 2, 3, 1)
        v_trans = v.view(batch_size, seq_len, h, self.head_dim).permute(0, 2, 3, 1)

        # Adapt projection matrix to actual sequence length if it is smaller than max_seq_len
        e_proj = self.e_proj[:, :seq_len]  # (K, N)
        f_proj = self.f_proj[:, :seq_len]  # (K, N)

        # Project sequence dimension of K and V
        # (B, h, d, N) @ (N, K) -> (B, h, d, K) -> permute to (B, h, K, d)
        k_proj = torch.matmul(k_trans, e_proj.t()).permute(0, 1, 3, 2)
        v_proj = torch.matmul(v_trans, f_proj.t()).permute(0, 1, 3, 2)

        # Compute attention scores: Q @ K_proj^T
        # (B, h, N, d) @ (B, h, d, K) -> (B, h, N, K)
        scores = torch.matmul(q, k_proj.transpose(-1, -2)) * self.scale

        if mask is not None:
            scores = scores.masked_fill(mask == 0, float("-inf"))

        attn = torch.softmax(scores, dim=-1)

        # Compute output: attn @ V_proj
        # (B, h, N, K) @ (B, h, K, d) -> (B, h, N, d)
        out = torch.matmul(attn, v_proj)

        # Reshape and project out
        out = out.permute(0, 2, 1, 3).contiguous().view(batch_size, seq_len, self.inner_dim)
        return self.out_proj(out)
