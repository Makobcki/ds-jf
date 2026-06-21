import torch

from models.modules.droppath import apply_droppath


def test_apply_droppath():
    x = torch.ones(4, 16, 32, requires_grad=True)
    cond = torch.ones(4, 32)

    def dummy_fn(act, cond_emb_in=None):
        return act * 2 + (cond_emb_in.unsqueeze(1) if cond_emb_in is not None else 0)

    # Test packing mode with 50% drop
    torch.manual_seed(42)
    out_packing = apply_droppath(
        x, 0.5, "packing", dummy_fn, batch_kwargs={"cond_emb_in": cond}, static_kwargs={}
    )
    assert out_packing.shape == x.shape

    # Test layer mode
    out_layer = apply_droppath(x, 1.0, "layer", dummy_fn, {}, {})
    assert torch.allclose(out_layer, x)  # 100% drop -> returns x
