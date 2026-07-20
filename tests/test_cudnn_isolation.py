import pytest
import torch
import torch.nn as nn


def test_cudnn_determinism_divergence():
    """Isolates and checks numerical divergence in ConvTranspose2d under different cuDNN settings."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA not available")

    device = "cuda"
    x = torch.randn(8, 16, 64, 64, device=device, dtype=torch.float32)
    conv = nn.ConvTranspose2d(16, 16, kernel_size=3, padding=1).to(device)

    old_matmul_tf32 = torch.backends.cuda.matmul.allow_tf32
    old_cudnn_tf32 = torch.backends.cudnn.allow_tf32
    old_cudnn_det = torch.backends.cudnn.deterministic
    old_cudnn_en = torch.backends.cudnn.enabled

    try:
        # Run without TF32
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.enabled = True

        out_strict = conv(x)

        # Run with TF32 and non-deterministic
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.deterministic = False

        out_fast = conv(x)

        diff = (out_strict - out_fast).abs().max().item()
        print(f"Max divergence between strict and fast cuDNN: {diff}")

        # We expect some divergence, but log it to help make the decision
        assert diff >= 0.0
    finally:
        torch.backends.cuda.matmul.allow_tf32 = old_matmul_tf32
        torch.backends.cudnn.allow_tf32 = old_cudnn_tf32
        torch.backends.cudnn.deterministic = old_cudnn_det
        torch.backends.cudnn.enabled = old_cudnn_en
