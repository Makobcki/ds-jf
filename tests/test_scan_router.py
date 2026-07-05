import torch

from models.modules.controller import LearnedScanRouter


def test_scan_router_soft_weights():
    router = LearnedScanRouter(in_channels=16, num_routes=4)
    router.train()
    x = torch.randn(2, 16, 8, 8, requires_grad=True)

    weights, _ = router(x)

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


def test_scan_router_ema_load_balancing():
    router = LearnedScanRouter(in_channels=16, num_routes=4)
    router.train()

    # Check if EMA buffer is initialized properly
    assert hasattr(router, "ema_routing_stats"), "Router must have ema_routing_stats buffer"
    assert torch.allclose(router.ema_routing_stats, torch.ones(4) / 4.0), (
        "EMA should be initialized uniformly"
    )

    initial_ema = router.ema_routing_stats.clone()

    # Provide a biased input to force non-uniform distribution
    x = torch.randn(2, 16, 8, 8, requires_grad=True)
    weights, loss = router(x)

    # Check that EMA gets updated
    assert not torch.allclose(router.ema_routing_stats, initial_ema), (
        "EMA routing stats must update during forward pass in training"
    )

    # The load balancing loss should be calculated using the EMA stats
    # to reduce variance at small batch sizes
    # Since we can't easily assert the exact formula without replicating the logits,
    # we just ensure it runs and backward works
    loss.backward()
    has_grad = any(p.grad is not None for p in router.parameters())
    assert has_grad, "Controller must receive gradients from load balancing loss"
