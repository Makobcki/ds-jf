import torch


def compute_2d_rope_freqs(
    coords: torch.Tensor, head_dim: int, base: float = 10000.0
) -> tuple[torch.Tensor, torch.Tensor]:
    """Computes 2D Rotary Position Embedding frequencies.

    Args:
        coords: (B, N, 2)
        head_dim: dimension of each head
        base: base for rotary frequencies

    Returns:
        freqs_cos: (B, N, head_dim)
        freqs_sin: (B, N, head_dim)
    """
    b, n, _ = coords.shape
    half_dim = head_dim // 2

    x = coords[..., 0]  # (B, N)
    y = coords[..., 1]  # (B, N)

    inv_freq = 1.0 / (
        base ** (torch.arange(0, half_dim, 2, dtype=torch.float32, device=coords.device) / half_dim)
    )

    freqs_x = x.unsqueeze(-1).float() * inv_freq  # (B, N, half_dim // 2)
    freqs_y = y.unsqueeze(-1).float() * inv_freq  # (B, N, half_dim // 2)

    freqs_x = torch.repeat_interleave(freqs_x, 2, dim=-1)  # (B, N, half_dim)
    freqs_y = torch.repeat_interleave(freqs_y, 2, dim=-1)  # (B, N, half_dim)

    freqs = torch.cat([freqs_x, freqs_y], dim=-1)  # (B, N, head_dim)

    return freqs.cos().to(coords.dtype), freqs.sin().to(coords.dtype)


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1 = x[..., 0::2]
    x2 = x[..., 1::2]
    x_rot = torch.stack([-x2, x1], dim=-1).flatten(-2)
    return x_rot


def apply_rotary_emb(
    x: torch.Tensor, freqs_cos: torch.Tensor, freqs_sin: torch.Tensor
) -> torch.Tensor:
    """Applies rotary position embeddings.

    Args:
        x: (B, h, N, d)
        freqs_cos: (B, N, d) cosine frequencies
        freqs_sin: (B, N, d) sine frequencies
    """
    freqs_cos = freqs_cos.unsqueeze(1)  # (B, 1, N, d)
    freqs_sin = freqs_sin.unsqueeze(1)
    return x * freqs_cos + rotate_half(x) * freqs_sin
