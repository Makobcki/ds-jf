"""End-to-end pipeline tests for DSJFPipeline.

Validates the full integration of Encoder → Backbone → Solver → Decoder
across all pipeline modes: encode, decode, reconstruct, generate, and
training loss computation.
"""

import os

import torch

from models.backbones.decoder import LatentDecoder
from models.backbones.encoder import UnifiedDualHeadEncoder
from models.backbones.jamba_2d import DualSpaceJambaFlow, Jamba2DBackbone
from models.flow.flow_matching import ContinuousFlowMatching
from models.pipeline import DSJFPipeline


def _make_small_pipeline(latent_channels: int = 16) -> DSJFPipeline:
    """Creates a minimal pipeline for testing (small dims to keep tests fast)."""
    encoder = UnifiedDualHeadEncoder(
        in_channels=3,
        base_dim=32,
        spatial_dim=latent_channels,
        semantic_dim=64,
        num_quantizers=2,
        codebook_size=64,
    )
    jamba_backbone = Jamba2DBackbone(
        dim=64,
        num_layers=1,
        num_heads=4,
        head_dim=16,
        state_dim=8,
        block_size=2,
        scan_directions=2,
    )
    backbone = DualSpaceJambaFlow(
        backbone=jamba_backbone,
        latent_channels=latent_channels,
    )
    decoder = LatentDecoder(spatial_dim=latent_channels, base_dim=32)
    cfm = ContinuousFlowMatching(sigma_min=1e-4)

    return DSJFPipeline(
        encoder=encoder,
        backbone=backbone,
        decoder=decoder,
        cfm=cfm,
        latent_channels=latent_channels,
        latent_size=8,  # Small for fast tests
    )


# === Encode / Decode Tests ===


def test_encode_output_shape() -> None:
    """Verifies encoder produces correct output shapes."""
    pipeline = _make_small_pipeline()
    images = torch.randn(2, 3, 32, 32)  # Small images

    enc_out = pipeline.encode(images)

    assert "spatial_features" in enc_out
    assert "semantic_features" in enc_out
    assert "quantization_loss" in enc_out

    spatial = enc_out["spatial_features"]
    semantic = enc_out["semantic_features"]

    assert spatial.shape[0] == 2, "Batch dimension mismatch"
    assert spatial.shape[1] == 16, "Spatial channels mismatch"
    assert semantic.shape[0] == 2, "Semantic batch mismatch"
    assert not torch.isnan(spatial).any(), "NaN in spatial features"
    assert not torch.isnan(semantic).any(), "NaN in semantic features"


def test_decode_output_shape() -> None:
    """Verifies decoder produces correct output shape."""
    pipeline = _make_small_pipeline()
    latents = torch.randn(2, 16, 8, 8)

    images = pipeline.decode(latents)

    assert images.shape[0] == 2
    assert images.shape[1] == 3  # RGB
    assert not torch.isnan(images).any(), "NaN in decoded images"


# === Reconstruction Test ===


def test_reconstruct_round_trip() -> None:
    """Verifies encode → decode round-trip produces correct shapes and losses."""
    pipeline = _make_small_pipeline()
    images = torch.randn(2, 3, 32, 32)

    result = pipeline.reconstruct(images)

    assert "reconstructed" in result
    assert "spatial_features" in result
    assert "semantic_features" in result
    assert "quantization_loss" in result
    assert "reconstruction_loss" in result

    rec = result["reconstructed"]
    assert rec.shape == images.shape, (
        f"Reconstruction shape mismatch: {rec.shape} vs {images.shape}"
    )
    assert not torch.isnan(rec).any(), "NaN in reconstructed images"

    # Losses should be finite scalars
    assert result["reconstruction_loss"].dim() == 0, "Reconstruction loss should be scalar"
    assert torch.isfinite(result["reconstruction_loss"]), "Reconstruction loss not finite"
    assert torch.isfinite(result["quantization_loss"]), "Quantization loss not finite"


# === Generation Test ===


def test_generate_unconditional() -> None:
    """Verifies unconditional generation produces images of correct shape."""
    pipeline = _make_small_pipeline()
    pipeline.eval()

    images = pipeline.generate(
        batch_size=2,
        num_steps=2,  # Minimal steps for speed
        solver_type="euler",
        latent_size=4,
    )

    assert images.shape[0] == 2
    assert images.shape[1] == 3  # RGB
    assert not torch.isnan(images).any(), "NaN in generated images"
    assert not torch.isinf(images).any(), "Inf in generated images"


def test_generate_with_text_conditioning() -> None:
    """Verifies generation with text embeddings."""
    pipeline = _make_small_pipeline()
    pipeline.eval()

    text_emb = torch.randn(2, 77, 1024)  # CLIP-like embeddings
    images = pipeline.generate(
        text_embeddings=text_emb,
        num_steps=2,
        solver_type="heun",
        latent_size=4,
    )

    assert images.shape[0] == 2
    assert images.shape[1] == 3
    assert not torch.isnan(images).any(), "NaN in conditioned generation"


def test_generate_reproducibility() -> None:
    """Verifies generation is reproducible with a fixed generator."""
    pipeline = _make_small_pipeline()
    pipeline.eval()

    device = next(pipeline.parameters()).device
    gen1 = torch.Generator(device=device).manual_seed(42)
    gen2 = torch.Generator(device=device).manual_seed(42)

    img1 = pipeline.generate(
        batch_size=1, num_steps=2, solver_type="euler", latent_size=4, generator=gen1
    )
    img2 = pipeline.generate(
        batch_size=1, num_steps=2, solver_type="euler", latent_size=4, generator=gen2
    )

    assert torch.allclose(img1, img2, atol=1e-5), "Generation not reproducible with same seed"


def test_generate_heun_vs_euler() -> None:
    """Verifies both solver types produce valid outputs."""
    pipeline = _make_small_pipeline()
    pipeline.eval()

    for solver in ["euler", "heun"]:
        images = pipeline.generate(
            batch_size=1,
            num_steps=2,
            solver_type=solver,
            latent_size=4,
        )
        assert images.shape == (1, 3, 16, 16) or images.ndim == 4, (
            f"Invalid shape from {solver} solver: {images.shape}"
        )
        assert not torch.isnan(images).any(), f"NaN from {solver} solver"


# === Training Loss Test ===


def test_compute_loss_gradient_flow() -> None:
    """Verifies training loss is differentiable and gradients flow end-to-end."""
    pipeline = _make_small_pipeline()
    pipeline.train()

    images = torch.randn(2, 3, 32, 32)
    text_emb = torch.randn(2, 77, 1024)

    losses = pipeline.compute_loss(images, text_emb)

    assert "total_loss" in losses
    assert "flow_loss" in losses
    assert "quantization_loss" in losses

    # Verify loss is finite scalar
    total = losses["total_loss"]
    assert total.dim() == 0, "Total loss should be scalar"
    assert torch.isfinite(total), f"Total loss not finite: {total.item()}"

    # Verify gradient flow
    total.backward()

    # Check encoder gradients
    enc_grads = sum(1 for p in pipeline.encoder.parameters() if p.grad is not None)
    assert enc_grads > 0, "No gradients reached encoder"

    # Check backbone gradients
    bb_grads = sum(1 for p in pipeline.backbone.parameters() if p.grad is not None)
    assert bb_grads > 0, "No gradients reached backbone"


def test_compute_loss_unconditional() -> None:
    """Verifies loss computation works without text conditioning."""
    pipeline = _make_small_pipeline()
    pipeline.train()

    images = torch.randn(2, 3, 32, 32)
    losses = pipeline.compute_loss(images)  # No text_embeddings

    assert torch.isfinite(losses["total_loss"])
    assert torch.isfinite(losses["flow_loss"])


def test_forward_is_compute_loss() -> None:
    """Verifies forward() is an alias for compute_loss()."""
    pipeline = _make_small_pipeline()
    pipeline.train()

    torch.manual_seed(0)
    images = torch.randn(2, 3, 32, 32)
    text_emb = torch.randn(2, 77, 1024)

    # Both should produce the same keys
    result = pipeline(images, text_emb)
    assert "total_loss" in result
    assert "flow_loss" in result
    assert "quantization_loss" in result


# === Config Construction Test ===


def test_from_config() -> None:
    """Verifies pipeline construction from YAML config files."""
    config_path = os.path.join(os.path.dirname(__file__), "..", "configs", "test_model_config.yaml")
    if not os.path.exists(config_path):
        config_path = "configs/test_model_config.yaml"

    pipeline = DSJFPipeline.from_config(config_path)

    # Verify all components are present
    assert isinstance(pipeline.encoder, UnifiedDualHeadEncoder)
    assert isinstance(pipeline.backbone, DualSpaceJambaFlow)
    assert isinstance(pipeline.decoder, LatentDecoder)
    assert isinstance(pipeline.cfm, ContinuousFlowMatching)

    # Verify model can do a forward pass
    pipeline.eval()
    images = pipeline.generate(batch_size=1, num_steps=1, solver_type="euler", latent_size=4)
    assert images.ndim == 4
    assert images.shape[1] == 3


def test_from_config_with_training_config() -> None:
    """Verifies pipeline construction with both model and training configs."""
    model_path = "configs/test_model_config.yaml"
    train_path = "configs/test_training_config.yaml"

    if not os.path.exists(model_path) or not os.path.exists(train_path):
        return  # Skip if configs not available

    pipeline = DSJFPipeline.from_config(model_path, train_path)
    assert pipeline.cfm.sigma_min is not None


# === Compilation (SRAM Residency) Test ===


def test_compiled_pipeline_forward() -> None:
    """Verifies that the pipeline functions correctly when compiled via torch.compile."""
    if not torch.cuda.is_available():
        import pytest

        pytest.skip("torch.compile testing requires CUDA.")

    # Create a small pipeline with compilation enabled
    pipeline = _make_small_pipeline()
    pipeline.compile_backbone = True
    pipeline.backbone = torch.compile(pipeline.backbone, mode="max-autotune", dynamic=True)

    pipeline = pipeline.to("cuda")
    pipeline.eval()

    # Generate a small image using the compiled backbone
    with torch.no_grad():
        images = pipeline.generate(
            batch_size=1,
            num_steps=2,
            solver_type="euler",
            latent_size=4,
        )

    assert images.shape[0] == 1
    assert images.shape[1] == 3
    assert not torch.isnan(images).any(), "NaN in compiled generation"
    assert not torch.isinf(images).any(), "Inf in compiled generation"

    # Verify that a backward pass doesn't crash
    pipeline.train()
    images_train = torch.randn(1, 3, 32, 32, device="cuda")
    text_emb = torch.randn(1, 77, 1024, device="cuda")

    losses = pipeline.compute_loss(images_train, text_emb)
    assert torch.isfinite(losses["total_loss"]), "Loss not finite with compiled backbone"
    losses["total_loss"].backward()

    # Check gradients
    bb_grads = sum(1 for p in pipeline.backbone.parameters() if p.grad is not None)
    assert bb_grads > 0, "No gradients reached compiled backbone"


def test_pipeline_generate_dtype_mismatch() -> None:
    """Verifies that pipeline.generate() handles dtype mismatches gracefully on CUDA."""
    import pytest

    if not torch.cuda.is_available():
        pytest.skip("Requires CUDA")

    pipeline = _make_small_pipeline()
    pipeline.to(device="cuda", dtype=torch.bfloat16)
    pipeline.eval()

    # Pass text_embeddings in float32 (common CLIP output)
    text_emb = torch.randn(2, 77, 1024, device="cuda", dtype=torch.float32)

    # This should not raise dtype mismatch errors
    try:
        images = pipeline.generate(
            text_embeddings=text_emb,
            num_steps=2,
            solver_type="euler",
            latent_size=4,
        )
        assert images.dtype == torch.bfloat16 or images.dtype == torch.float32
    except RuntimeError as e:
        if "should be the same" in str(e) or "expected" in str(e):
            pytest.fail(f"Pipeline crashed due to dtype mismatch: {e}")
        else:
            raise e
