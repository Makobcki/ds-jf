import torch

from models.modules.attention import RingAttention
from models.modules.ssm_mixer import Mamba2DMixer


def test_no_contiguous_calls():
    # Mock contiguous to fail if called
    original_contiguous = torch.Tensor.contiguous
    called = []

    def mock_contiguous(self, *args, **kwargs):
        called.append(True)
        return original_contiguous(self, *args, **kwargs)

    torch.Tensor.contiguous = mock_contiguous

    try:
        mixer = Mamba2DMixer(dim=32, state_dim=16, ssm_version="ssd", scan_directions=4)
        x = torch.randn(2, 32, 16, 16)
        _ = mixer(x)

        attn = RingAttention(dim=32, num_heads=2, head_dim=16)
        x2 = torch.randn(2, 64, 32)
        _ = attn(x2)

        # Test will fail if contiguous is called
        assert not called, "contiguous() was called!"
    finally:
        torch.Tensor.contiguous = original_contiguous
