import torch

from models.modules.controller import LearnedScanRouter


def test_scan_router_soft_weights():
    router = LearnedScanRouter(in_channels=16, num_routes=4)
    router.train()
    x = torch.randn(2, 16, 8, 8)

    # We pass use default kwargs to ensure the default is soft
    weights = router(x)

    # Check that weights are not strictly 0.0 or 1.0 (soft distribution)
    assert not torch.all((weights == 0.0) | (weights == 1.0)), (
        "Weights must be soft by default, not one-hot"
    )
