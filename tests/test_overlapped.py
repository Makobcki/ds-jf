import bitsandbytes as bnb
import torch

from training.optim.overlapped import ThreadedOverlappedOptimizer


def test_threaded_overlapped_optimizer():
    model = torch.nn.Linear(10, 10).cuda()

    # Store initial weights
    initial_weight = model.weight.clone()

    # Run overlapped optimizer
    opt = ThreadedOverlappedOptimizer(model.parameters(), bnb.optim.AdamW8bit, lr=0.1)

    x = torch.randn(2, 10).cuda()
    loss = model(x).sum()
    loss.backward()

    opt.step()  # wait for sync

    # Verify weights changed
    assert not torch.allclose(model.weight, initial_weight)

    # Verify gradients are zeroed
    assert model.weight.grad is None or torch.all(model.weight.grad == 0)
