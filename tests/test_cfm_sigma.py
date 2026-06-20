import torch

from models.flow.flow_matching import ContinuousFlowMatching


def test_cfm_applies_sigma_min(monkeypatch):
    cfm = ContinuousFlowMatching(sigma_min=0.1)

    intercepted_xt = []

    class MockModel(torch.nn.Module):
        def forward(self, xt, t, cond, **kwargs):
            intercepted_xt.append(xt)
            return torch.zeros_like(xt)

    x1 = torch.ones(2, 3, 8, 8)
    x0 = torch.zeros(2, 3, 8, 8)

    # Mock t to be exactly 0.5 for all
    def mock_rand(*args, **kwargs):
        kwargs.pop("generator", None)
        return torch.full(args, 0.5, **kwargs)

    monkeypatch.setattr(torch, "rand", mock_rand)

    cfm.compute_loss(MockModel(), x1, x0)

    xt = intercepted_xt[0]
    # At t=0.5, xt should be 0.5 * 1 + 0.5 * 0 + sigma_min * N(0,1).
    assert not torch.allclose(xt, torch.full_like(xt, 0.5)), "xt should include sigma_min noise"
