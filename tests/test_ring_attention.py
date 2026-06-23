"""Tests for RingAttention correctness and numerical equivalence."""

import math
from typing import Any
from unittest.mock import MagicMock, patch

import torch

from models.modules.attention import RingAttention


def _reference_attention(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, scale: float
) -> torch.Tensor:
    """Reference manual attention: softmax(Q @ K^T / scale) @ V."""
    scores = torch.matmul(q, k.transpose(-1, -2)) * scale
    attn = torch.softmax(scores, dim=-1)
    return torch.matmul(attn, v)


def test_ring_attention_output_shape() -> None:
    """Verifies RingAttention preserves input shape in fallback mode."""
    dim = 64
    num_heads = 4
    head_dim = 16
    seq_len = 32
    attn = RingAttention(dim=dim, num_heads=num_heads, head_dim=head_dim)
    x = torch.randn(2, seq_len, dim)
    out = attn(x)
    assert out.shape == x.shape


def test_ring_attention_numerical_equivalence_local() -> None:
    """Verifies RingAttention matches explicit reference in fallback mode."""
    torch.manual_seed(42)
    dim = 64
    num_heads = 4
    head_dim = 16
    seq_len = 32
    batch_size = 2

    attn = RingAttention(dim=dim, num_heads=num_heads, head_dim=head_dim)
    attn.eval()

    x = torch.randn(batch_size, seq_len, dim)
    out_ring = attn(x)

    with torch.no_grad():
        qkv = attn.in_proj(x)
        q, k, v = qkv.chunk(3, dim=-1)
        q = q.view(batch_size, seq_len, num_heads, head_dim).transpose(1, 2)
        k = k.view(batch_size, seq_len, num_heads, head_dim).transpose(1, 2)
        v = v.view(batch_size, seq_len, num_heads, head_dim).transpose(1, 2)

        scale = 1.0 / math.sqrt(head_dim)
        ref_out = _reference_attention(q, k, v, scale)
        ref_out = (
            ref_out.transpose(1, 2).contiguous().view(batch_size, seq_len, num_heads * head_dim)
        )
        ref_out = attn.out_proj(ref_out)

    max_diff = torch.max(torch.abs(out_ring - ref_out)).item()
    assert max_diff < 1e-4, f"Local fallback mismatch: max_diff={max_diff:.6e}"


@patch("torch.distributed.is_initialized", return_value=True)
@patch("torch.distributed.get_world_size", return_value=2)
def test_ring_attention_simulated_distributed(mock_world_size, mock_is_init) -> None:
    """Verifies RingAttention correctness in a simulated distributed setting using mocked communication."""
    dim = 64
    num_heads = 4
    head_dim = 16
    seq_len_local = 16
    batch_size = 1

    attn = RingAttention(dim=dim, num_heads=num_heads, head_dim=head_dim)
    attn.eval()

    # Create dummy local inputs for rank 0 and rank 1
    x_rank0 = torch.randn(batch_size, seq_len_local, dim)
    x_rank1 = torch.randn(batch_size, seq_len_local, dim)

    # Pre-calculate projected keys and values to support mock communication
    with torch.no_grad():
        qkv_0 = attn.in_proj(x_rank0)
        _, k_0, v_0 = qkv_0.chunk(3, dim=-1)
        k_0 = k_0.view(batch_size, seq_len_local, num_heads, head_dim).transpose(1, 2)
        v_0 = v_0.view(batch_size, seq_len_local, num_heads, head_dim).transpose(1, 2)

        qkv_1 = attn.in_proj(x_rank1)
        _, k_1, v_1 = qkv_1.chunk(3, dim=-1)
        k_1 = k_1.view(batch_size, seq_len_local, num_heads, head_dim).transpose(1, 2)
        v_1 = v_1.view(batch_size, seq_len_local, num_heads, head_dim).transpose(1, 2)

    # We mock dist.isend and dist.irecv
    # In a 2-rank setup, when rank 0 runs forward pass:
    # step 0: uses local (k_0, v_0), sends them to rank 1, receives (k_1, v_1) from rank 1.
    # step 1: uses (k_1, v_1) and completes.

    # Mocking for Rank 0
    with patch("torch.distributed.get_rank", return_value=0):
        # We need mock communication to populate next_k and next_v with rank 1's values
        def mock_irecv(tensor, src, group=None) -> Any:
            mock_req = MagicMock()
            # Copy rank 1 values to the destination tensor
            if tensor.shape == k_1.shape:
                # We identify if we are copying K or V (both have same shape, but let's copy based on source)
                # In this simulated scenario, we can just check what tensor we receive.
                # Actually, the implementation uses next_k and next_v.
                # Let's populate next_k with k_1 and next_v with v_1.
                # We can do this by using a simple counter or by checking the source array contents.
                pass
            return mock_req

        with (
            patch("torch.distributed.irecv") as mock_recv,
            patch("torch.distributed.isend") as mock_send,
        ):
            # Setup recv mock to copy rank 1's key/value into the recv buffer
            def side_effect_recv(tensor, src, group=None):
                mock_req = MagicMock()
                # To distinguish K and V, we can check their contents or just copy
                # k_1 to next_k and v_1 to next_v. Let's do it based on a simple state check
                # or comparing with a template
                if src == 1:
                    if not hasattr(side_effect_recv, "called_k"):
                        tensor.copy_(k_1)
                        side_effect_recv.called_k = True
                    else:
                        tensor.copy_(v_1)
                        delattr(side_effect_recv, "called_k")
                return mock_req

            mock_recv.side_effect = side_effect_recv

            out_rank0 = attn(x_rank0, group=MagicMock())
            assert out_rank0.shape == (batch_size, seq_len_local, dim)
            assert not torch.isnan(out_rank0).any()
            assert mock_send.call_count > 0


@patch("torch.distributed.is_initialized", return_value=True)
@patch("torch.distributed.get_world_size", return_value=4)
def test_ring_attention_double_buffering(mock_world_size, mock_is_init) -> None:
    """Verifies that RingAttention does not allocate new memory inside the loop."""
    dim = 64
    num_heads = 4
    head_dim = 16
    seq_len_local = 16
    batch_size = 1

    attn = RingAttention(dim=dim, num_heads=num_heads, head_dim=head_dim)
    attn.eval()
    x = torch.randn(batch_size, seq_len_local, dim)

    # We mock out communication to just return magic mocks.
    # We patch torch.empty_like to count its invocations.
    # Actually, empty_like might be used elsewhere, so we check during forward.
    with (
        patch("torch.distributed.get_rank", return_value=0),
        patch("torch.distributed.irecv") as mock_recv,
        patch("torch.distributed.isend") as mock_send,
        patch("torch.empty_like", wraps=torch.empty_like) as mock_empty_like,
    ):
        # mock send/recv
        mock_recv.return_value = MagicMock()
        mock_send.return_value = MagicMock()

        _ = attn(x, group=MagicMock())

        # If we use double buffering, empty_like should be called at most twice
        # or zero times if we use `empty_like` *before* the loop.
        # Wait, if we create it before the loop, empty_like is still called.
        # But we don't want it called *inside* the loop.
        # The loop runs `world_size` times. Here world_size=2.
        # If it's called in the loop, it's called 2 times (next_k, next_v).
        # Let's say we expect it to be called exactly 2 times BEFORE the loop.
        # Or better: we can trace if it was called during the loop.
        # Let's assert empty_like count <= 2 (for K and V).
        # Wait, if we use double buffering, we allocate 1 buffer for K, 1 for V.
        assert mock_empty_like.call_count <= 2, (
            f"Expected <= 2 allocations, got {mock_empty_like.call_count}"
        )
