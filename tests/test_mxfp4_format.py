import torch

from kernels.nvfp4_quantize import pack_to_nvfp4


def test_nvfp4_uses_e2m1_format():
    """Verify packed weights use E2M1 encoding (range [-6, 6]) not INT4 (range [-7, 7])."""
    w = torch.randn(64, 128, dtype=torch.bfloat16)
    packed, scales = pack_to_nvfp4(w, group_size=32)
    # E2M1 has 16 discrete values: {±0, ±0.5, ±1, ±1.5, ±2, ±3, ±4, ±6}
    # The maximum representable value before scaling is 6.0, not 7.0
    # Unpack and check range
    from kernels.nvfp4_quantize import unpack_from_nvfp4

    w_unpacked = unpack_from_nvfp4(packed, scales, group_size=32, out_dtype=torch.float32)
    normalized = w_unpacked / scales.float().repeat_interleave(32, dim=1)
    assert normalized.abs().max().item() <= 6.05, f"E2M1 max is 6.0, got {normalized.abs().max()}"
