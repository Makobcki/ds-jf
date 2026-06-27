import torch


def test_warp_spec_encoder_matches_stream_baseline():
    """Numerical equivalence: Warp-specialized kernel must produce identical outputs.

    Identical outputs to the CUDA Streams baseline within BF16 tolerance.
    """
    from models.backbones.encoder import UnifiedDualHeadEncoder

    encoder = UnifiedDualHeadEncoder(
        in_channels=3,
        base_dim=16,
        spatial_dim=8,
        semantic_dim=32,
        num_quantizers=1,
        codebook_size=64,
    )
    img = torch.randn(2, 3, 32, 32, device="cuda")

    # Baseline via CUDA Streams
    out_streams = encoder(img)

    # Warp-specialized path (when available)
    out_warp = encoder(img, use_warp_specialization=True)

    torch.testing.assert_close(
        out_streams["spatial_features"], out_warp["spatial_features"], atol=1e-2, rtol=1e-2
    )
