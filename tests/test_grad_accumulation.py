"""Tests verifying gradient accumulation correctness across multiple steps for models and autograd functions."""

import torch

from kernels.fused_ops import fused_dequant_gemm
from models.backbones.encoder import UnifiedDualHeadEncoder
from training.losses.adversarial import PatchDiscriminator, PatchDiscriminatorLoss
from training.losses.reward import RewardLoss


def test_fused_dequant_gemm_gradient_accumulation() -> None:
    """Verifies that accumulating gradients over multiple steps with fused_dequant_gemm.

    produces identical gradients to standard PyTorch accumulation.
    """
    m, n, k = 4, 8, 16
    steps = 3

    group_size = 16
    # Custom autograd weights
    activations = torch.randn(m, k, requires_grad=True)
    weights = torch.randn(n, k, requires_grad=True)
    scales = torch.randn(n, k // group_size, requires_grad=True)

    # Reference weights (initially cloned to match exactly)
    activations_ref = activations.detach().clone().requires_grad_(True)
    weights_ref = weights.detach().clone().requires_grad_(True)
    scales_ref = scales.detach().clone().requires_grad_(True)

    # Accumulate over multiple steps
    for _step in range(steps):
        # Generate inputs/outputs for this step
        grad_output = torch.randn(m, n)

        # Step custom
        out = fused_dequant_gemm(weights, activations, scales, group_size=group_size)
        loss = (out * grad_output).sum()
        loss.backward()

        # Step ref
        scales_exp = scales_ref.repeat_interleave(group_size, dim=-1)
        dequant_w_ref = weights_ref * scales_exp
        out_ref = activations_ref @ dequant_w_ref.t()
        loss_ref = (out_ref * grad_output).sum()
        loss_ref.backward()

    # Verify accumulated gradients match
    assert torch.allclose(activations.grad, activations_ref.grad, atol=1e-5)
    assert torch.allclose(weights.grad, weights_ref.grad, atol=1e-5)
    assert torch.allclose(scales.grad, scales_ref.grad, atol=1e-5)


def test_encoder_gradient_accumulation() -> None:
    """Verifies that running micro-batches with gradient accumulation on UnifiedDualHeadEncoder.

    yields the same accumulated gradients as running the combined batch in a single step.
    """
    batch_size = 4
    micro_batch_size = 2
    steps = batch_size // micro_batch_size

    # Single model for full batch
    encoder_full = UnifiedDualHeadEncoder(in_channels=3, base_dim=8, spatial_dim=4, semantic_dim=16)

    # Create clone of encoder for accumulation
    encoder_acc = UnifiedDualHeadEncoder(in_channels=3, base_dim=8, spatial_dim=4, semantic_dim=16)
    encoder_acc.load_state_dict(encoder_full.state_dict())

    # Full batch data
    img_full = torch.randn(batch_size, 3, 16, 16)

    # 1. Forward & Backward on full batch
    out_full = encoder_full(img_full)
    # Combine losses (spatial quantization loss + semantic/spatial norm sum to make a scalar)
    loss_full = (
        out_full["spatial_features"].sum()
        + out_full["semantic_features"].sum()
        + out_full["quantization_loss"].sum()
    )
    loss_full.backward()

    # 2. Forward & Backward on micro-batches with accumulation
    for i in range(steps):
        img_micro = img_full[i * micro_batch_size : (i + 1) * micro_batch_size]
        out_micro = encoder_acc(img_micro)
        # Note: commit loss uses MSELoss which averages over elements.
        # Since micro-batch size is half of full batch, we scale the quantization loss by (micro_batch_size / batch_size)
        # to ensure the gradients from the mean reduction match the full batch gradients.
        quant_scale = micro_batch_size / batch_size
        loss_micro = (
            out_micro["spatial_features"].sum()
            + out_micro["semantic_features"].sum()
            + out_micro["quantization_loss"].sum() * quant_scale
        )
        loss_micro.backward()

    # Compare gradients with tolerance due to float32 numerical accumulation order differences in operations
    for p_full, p_acc in zip(encoder_full.parameters(), encoder_acc.parameters(), strict=False):
        if p_full.grad is not None:
            assert torch.allclose(p_full.grad, p_acc.grad, atol=5e-3, rtol=5e-3), (
                f"Gradients mismatch! Max diff: {torch.max(torch.abs(p_full.grad - p_acc.grad))}"
            )


def test_discriminator_and_reward_grad_accumulation() -> None:
    """Tests gradient accumulation for PatchDiscriminator and RewardLoss."""
    discriminator = PatchDiscriminator(in_channels=16, ndf=8)
    reward_loss_fn = RewardLoss()
    adv_loss_fn = PatchDiscriminatorLoss()

    # Optimizer for discriminator
    optimizer = torch.optim.Adam(discriminator.parameters(), lr=1e-3)

    # Multiple steps of accumulation
    steps = 3
    optimizer.zero_grad()

    for _ in range(steps):
        real = torch.randn(2, 16, 16, 16)
        fake = torch.randn(2, 16, 16, 16)
        text_emb = torch.randn(2, 7, 1024)

        # Loss 1: discriminator hinge loss
        d_loss = adv_loss_fn.compute_d_loss(discriminator, real, fake) / steps
        d_loss.backward()

        # Loss 2: reward loss
        reward_loss_fn(fake, text_emb) / steps
        # Detach fake to treat it as input requiring grad for reward loss testing
        fake_with_grad = fake.clone().detach().requires_grad_(True)
        r_loss_individual = reward_loss_fn(fake_with_grad, text_emb)
        r_loss_individual.backward()
        assert fake_with_grad.grad is not None

    # Check that discriminator gradients exist and are not NaN
    for name, param in discriminator.named_parameters():
        assert param.grad is not None, f"No gradient for parameter {name}"
        assert not torch.isnan(param.grad).any(), f"NaN in gradient for parameter {name}"
