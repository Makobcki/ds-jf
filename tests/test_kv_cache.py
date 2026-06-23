"""Unit tests for the MXFP8 KVCache module."""

import pytest
import torch

from models.modules.kv_cache import HAS_FP8, KVCache


@pytest.mark.parametrize("precision", ["BF16", "FP32"])
def test_kv_cache_uncompressed(precision: str) -> None:
    """Tests KV Cache without compression."""
    cache = KVCache(precision=precision)

    b, h, n1, d = 2, 4, 16, 64
    k1 = torch.randn(b, h, n1, d)
    v1 = torch.randn(b, h, n1, d)

    out_k1, out_v1 = cache.update(k1, v1)

    assert torch.equal(out_k1, k1)
    assert torch.equal(out_v1, v1)

    n2 = 8
    k2 = torch.randn(b, h, n2, d)
    v2 = torch.randn(b, h, n2, d)

    out_k2, out_v2 = cache.update(k2, v2)

    assert out_k2.shape == (b, h, n1 + n2, d)
    assert out_v2.shape == (b, h, n1 + n2, d)

    assert torch.equal(out_k2[..., :n1, :], k1)
    assert torch.equal(out_k2[..., n1:, :], k2)

    cache.clear()
    assert cache.k is None
    assert cache.v is None


@pytest.mark.skipif(not HAS_FP8, reason="FP8 compression requires Triton/CUDA")
@pytest.mark.skipif(not torch.cuda.is_available(), reason="FP8 requires CUDA")
def test_kv_cache_mxfp8() -> None:
    """Tests KV Cache with MXFP8 compression."""
    cache = KVCache(precision="MXFP8")

    b, h, n1, d = 2, 4, 32, 64
    k1 = torch.randn(b, h, n1, d, device="cuda", dtype=torch.bfloat16)
    v1 = torch.randn(b, h, n1, d, device="cuda", dtype=torch.bfloat16)

    out_k1, out_v1 = cache.update(k1, v1)

    # Check that internal storage is FP8
    assert cache.k.dtype == torch.float8_e4m3fn
    assert cache.v.dtype == torch.float8_e4m3fn

    # Check output is BF16
    assert out_k1.dtype == torch.bfloat16
    assert out_v1.dtype == torch.bfloat16

    # The error should be relatively small
    # Note: K/V normally have outliers, but for randn this is fine
    cos_sim = torch.nn.functional.cosine_similarity(out_k1.flatten(), k1.flatten(), dim=0)
    assert cos_sim.item() > 0.95

    # Test concatenation with compression
    n2 = 16
    k2 = torch.randn(b, h, n2, d, device="cuda", dtype=torch.bfloat16)
    v2 = torch.randn(b, h, n2, d, device="cuda", dtype=torch.bfloat16)

    out_k2, out_v2 = cache.update(k2, v2)

    assert cache.k.dtype == torch.float8_e4m3fn
    assert out_k2.shape == (b, h, n1 + n2, d)

    # Validate the appended portion (it should match k2 closely)
    cos_sim_append = torch.nn.functional.cosine_similarity(
        out_k2[..., n1:, :].flatten(), k2.flatten(), dim=0
    )
    assert cos_sim_append.item() > 0.95


def test_kv_cache_zero_copy_update() -> None:
    """Verifies that KVCache uses pre-allocated buffers and zero-copy updates."""
    max_len = 128
    b, h, d = 2, 4, 64
    cache = KVCache(precision="BF16", max_seq_len=max_len)

    # Initial update
    k1 = torch.randn(b, h, 16, d)
    v1 = torch.randn(b, h, 16, d)
    cache.update(k1, v1)

    assert cache.k is not None
    initial_k_ptr = cache.k.data_ptr()

    # Second update
    k2 = torch.randn(b, h, 16, d)
    v2 = torch.randn(b, h, 16, d)
    out_k, out_v = cache.update(k2, v2)

    # The pointer should not change since it's pre-allocated
    assert cache.k.data_ptr() == initial_k_ptr
    # The output should be a view or slice of the cache
    assert out_k.shape == (b, h, 32, d)
    assert torch.equal(out_k[..., 16:, :], k2)
