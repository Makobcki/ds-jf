import torch

from models.modules.controller import LearnedScanRouter


def test_scan_router_soft_weights():
    router = LearnedScanRouter(in_channels=16, num_routes=4)
    router.train()
    x = torch.randn(2, 16, 8, 8, requires_grad=True)

    # We pass use default kwargs to ensure the default is soft
    weights = router(x)

    # Check that weights are not strictly 0.0 or 1.0 (soft distribution)
    assert not torch.all((weights == 0.0) | (weights == 1.0)), (
        "Weights must be soft by default, not one-hot"
    )

    # Mathematical equivalence check: weights must form a valid probability distribution
    assert torch.allclose(weights.sum(dim=-1), torch.ones_like(weights.sum(dim=-1))), (
        "Weights must sum to 1.0 across routes"
    )

    # Ensure gradients flow correctly through the soft routing
    loss = weights.sum()
    loss.backward()

    # Check that the controller received gradients
    has_grad = any(p.grad is not None for p in router.parameters())
    assert has_grad, "Controller must receive gradients when using soft Gumbel-Softmax"
