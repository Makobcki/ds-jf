"""Unit tests for Continuous Batching engine."""

import asyncio

import pytest
import torch
import torch.nn as nn

from models.flow.continuous_batching import ContinuousBatchingEngine


class DummyVelocityModel(nn.Module):
    """A dummy ODE model that just returns -z as velocity."""

    def forward(
        self, z: torch.Tensor, t: torch.Tensor, cond: torch.Tensor | None = None, **kwargs
    ) -> torch.Tensor:
        return -z


@pytest.mark.asyncio
async def test_continuous_batching_basic() -> None:
    """Verifies that the continuous batching engine can handle multiple concurrent requests."""
    model = DummyVelocityModel()
    engine = ContinuousBatchingEngine(model=model, max_batch_size=2)

    # Start the background loop
    loop_task = asyncio.create_task(engine.run_loop())

    # We submit 3 generation requests concurrently.
    # Since max_batch_size is 2, the engine should batch the first 2 together,
    # and then process the 3rd one separately or in the next batch.

    # Request 1
    z1 = torch.ones(1, 4, 8, 8)
    req1 = engine.generate(z0=z1, steps=2)

    # Request 2
    z2 = torch.ones(1, 4, 8, 8) * 2
    req2 = engine.generate(z0=z2, steps=2)

    # Request 3
    z3 = torch.ones(1, 4, 8, 8) * 3
    req3 = engine.generate(z0=z3, steps=2)

    # Wait for all to complete
    results = await asyncio.gather(req1, req2, req3)

    assert len(results) == 3

    # With z_next = z + dt * (-z), for step=2, dt=0.5
    # step 0: z = z + 0.5 * (-z) = 0.5 * z
    # step 1: z = z + 0.5 * (-z) = 0.5 * (0.5 * z) = 0.25 * z

    assert torch.allclose(results[0], z1 * 0.25)
    assert torch.allclose(results[1], z2 * 0.25)
    assert torch.allclose(results[2], z3 * 0.25)

    # Cancel the background loop
    loop_task.cancel()
