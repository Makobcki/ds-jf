import torch

from models.backbones.encoder import UnifiedDualHeadEncoder


def test_rvq_fast_cdist_math_equivalence():
    """Verify that using torch.mm trick gives exactly the same argmin indices as torch.cdist."""
    # 1. Setup random inputs and codebook
    torch.manual_seed(42)
    B, C, H, W = 2, 16, 4, 4
    flat_x = torch.randn(B * H * W, C)
    codebook_size = 128
    codebook = torch.randn(codebook_size, C)

    # 2. Slow torch.cdist path
    dists_slow = torch.cdist(flat_x, codebook)
    indices_slow = torch.argmin(dists_slow, dim=-1)

    # 3. Fast mm trick path: c_sq - 2 * x * c^T
    # We do not need x_sq because it does not affect argmin over c
    c_sq = (codebook**2).sum(dim=1)  # (codebook_size,)
    dot = torch.matmul(flat_x, codebook.t())  # (B*H*W, codebook_size)
    dists_fast = c_sq - 2 * dot
    indices_fast = torch.argmin(dists_fast, dim=-1)

    # 4. Check mathematical equivalence
    assert torch.equal(indices_slow, indices_fast), (
        "Fast mm trick failed to produce identical indices"
    )


def test_rvq_no_cdist():
    """Verify that _quantize_rvq does not use torch.cdist."""
    encoder = UnifiedDualHeadEncoder(
        in_channels=3,
        base_dim=32,
        spatial_dim=16,
        semantic_dim=64,
        num_quantizers=2,
        codebook_size=128,
    )

    x = torch.randn(2, 16, 4, 4)

    # Mock torch.cdist to raise an error if called
    original_cdist = torch.cdist

    def mock_cdist(*args, **kwargs):
        raise RuntimeError("torch.cdist is banned in this method for performance reasons.")

    torch.cdist = mock_cdist
    try:
        quantized, loss = encoder._quantize_rvq(x)
        assert quantized.shape == (2, 16, 4, 4)
        assert not torch.isnan(loss)
    finally:
        torch.cdist = original_cdist
