"""Tests for NaN and Inf propagation inside the bidirectional spatial scan mixer (_associative_scan_1d)."""

import torch

from models.modules.ssm_mixer import Mamba2DMixer


def test_associative_scan_nan_propagation() -> None:
    """Verifies that NaN values propagate forward in time but do not affect past steps."""
    mixer = Mamba2DMixer(dim=8, state_dim=4, d_conv=3, ssm_version="v1")

    batch_size = 1
    seq_len = 8
    dim = mixer.inner_dim

    # Inputs
    x = torch.randn(batch_size, seq_len, dim)
    dt = torch.randn(batch_size, seq_len, dim)
    A = mixer.A_log.clone()
    B = torch.randn(batch_size, seq_len, mixer.state_dim)
    C = torch.randn(batch_size, seq_len, mixer.state_dim)

    # Inject NaN at t = 4 in the input x
    x_nan = x.clone()
    x_nan[0, 4, 2] = float("nan")

    # Run scan
    y = mixer._associative_scan_1d(x_nan, dt, A, B, C)

    # Check propagation
    # Elements before t = 4 should not contain NaN
    for t in range(4):
        assert not torch.isnan(y[0, t]).any(), f"Expected no NaN at t={t}"

    # Element at t = 4 should be NaN (at least in the channels affected)
    assert torch.isnan(y[0, 4]).any(), "Expected NaN at t=4"

    # Elements after t = 4 must also propagate the NaN state forward
    for t in range(5, seq_len):
        assert torch.isnan(y[0, t]).any(), f"Expected NaN propagation at t={t}"


def test_associative_scan_inf_propagation() -> None:
    """Verifies that Inf values propagate correctly in the scan sequence."""
    mixer = Mamba2DMixer(dim=8, state_dim=4, d_conv=3, ssm_version="v1")

    batch_size = 1
    seq_len = 8
    dim = mixer.inner_dim

    x = torch.randn(batch_size, seq_len, dim)
    dt = torch.randn(batch_size, seq_len, dim)
    A = mixer.A_log.clone()
    B = torch.randn(batch_size, seq_len, mixer.state_dim)
    C = torch.randn(batch_size, seq_len, mixer.state_dim)

    # Inject Inf at t = 3 in input x
    x_inf = x.clone()
    x_inf[0, 3, 1] = float("inf")

    y = mixer._associative_scan_1d(x_inf, dt, A, B, C)

    # Check propagation
    # Elements before t = 3 should be finite
    for t in range(3):
        assert torch.isfinite(y[0, t]).all(), f"Expected finite values at t={t}"

    # Element at t = 3 should be Inf (or NaN if multiplied by zero, but definitely not finite)
    assert not torch.isfinite(y[0, 3]).all(), "Expected non-finite value at t=3"

    # Elements after t = 3 should also propagate the non-finite state forward
    for t in range(4, seq_len):
        assert not torch.isfinite(y[0, t]).all(), f"Expected non-finite propagation at t={t}"


def test_associative_scan_nan_in_parameters() -> None:
    """Verifies that NaN in parameters (A, B, C, dt) propagates correctly."""
    mixer = Mamba2DMixer(dim=8, state_dim=4, d_conv=3, ssm_version="v1")

    batch_size = 1
    seq_len = 8
    dim = mixer.inner_dim

    x = torch.randn(batch_size, seq_len, dim)
    dt = torch.randn(batch_size, seq_len, dim)
    A = mixer.A_log.clone()
    B = torch.randn(batch_size, seq_len, mixer.state_dim)
    C = torch.randn(batch_size, seq_len, mixer.state_dim)

    # Case 1: NaN in A
    A_nan = A.clone()
    A_nan[0, 0] = float("nan")
    y_A = mixer._associative_scan_1d(x, dt, A_nan, B, C)
    # Output should contain NaNs in channels affected by A_nan
    assert torch.isnan(y_A).any()

    # Case 2: NaN in dt at t = 2
    dt_nan = dt.clone()
    dt_nan[0, 2, 0] = float("nan")
    y_dt = mixer._associative_scan_1d(x, dt_nan, A, B, C)
    for t in range(2):
        assert not torch.isnan(y_dt[0, t]).any()
    assert torch.isnan(y_dt[0, 2]).any()
    assert torch.isnan(y_dt[0, 7]).any()
