"""Continuous batching engine for high-throughput ODE inference."""

import asyncio
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn


@dataclass
class GenerationRequest:
    """Represents a single generation request."""

    id: str
    z: torch.Tensor
    cond: torch.Tensor | None
    steps: int
    current_step: int
    t_seq: torch.Tensor
    future: asyncio.Future
    kwargs: dict[str, Any]


class ContinuousBatchingEngine:
    """Continuous batching engine for ODE solvers.

    Dynamically groups requests that are at the same integration timestep
    to maximize GPU utilization during inference without padding or waiting
    for entire batches to finish.
    """

    def __init__(self, model: nn.Module, max_batch_size: int = 32) -> None:
        """Initializes the continuous batching engine.

        Args:
            model: Neural network predicting velocity fields.
            max_batch_size: Maximum number of requests to process in a single forward pass.
        """
        self.model = model
        self.max_batch_size = max_batch_size
        self.active_requests: list[GenerationRequest] = []
        self._lock = asyncio.Lock()

    async def generate(
        self,
        z0: torch.Tensor,
        cond: torch.Tensor | None = None,
        steps: int = 4,
        **kwargs: Any,
    ) -> torch.Tensor:
        """Submits a generation request and waits for its completion.

        Args:
            z0: Initial noise tensor (1, C, H, W).
            cond: Conditioning tensor (1, ...).
            steps: Number of integration steps.
            kwargs: Additional arguments for the model.

        Returns:
            The final generated latent tensor.
        """
        import uuid

        loop = asyncio.get_running_loop()
        future = loop.create_future()

        # Generate timestep schedule (e.g., [0.0, 0.25, 0.5, 0.75, 1.0])
        t_seq = torch.linspace(0.0, 1.0, steps + 1, device=z0.device, dtype=z0.dtype)

        req = GenerationRequest(
            id=str(uuid.uuid4()),
            z=z0,
            cond=cond,
            steps=steps,
            current_step=0,
            t_seq=t_seq,
            future=future,
            kwargs=kwargs,
        )

        async with self._lock:
            self.active_requests.append(req)

        # Wait for the background loop to complete the future
        return await future

    async def run_loop(self) -> None:
        """Background loop that continuously batches and processes active requests."""
        while True:
            batch = []
            async with self._lock:
                if not self.active_requests:
                    # No active requests, yield control and sleep briefly
                    await asyncio.sleep(0.01)
                    continue

                # Group by current timestep value to batch together
                # We group requests that have the exact same current t value
                # (to ensure physically meaningful batched ODE integration)

                # Find the most common timestep currently needed among active requests
                from collections import Counter

                # Get the t value for each request
                t_values = [req.t_seq[req.current_step].item() for req in self.active_requests]
                most_common_t = Counter(t_values).most_common(1)[0][0]

                # Select requests matching this t value up to max_batch_size
                for req in self.active_requests:
                    if req.t_seq[req.current_step].item() == most_common_t:
                        batch.append(req)
                        if len(batch) >= self.max_batch_size:
                            break

                # Remove selected from active requests temporarily
                for req in batch:
                    self.active_requests.remove(req)

            if not batch:
                await asyncio.sleep(0.01)
                continue

            # Execute forward pass for the batch
            # In a real async environment, we should run GPU inference in a threadpool
            # to not block the asyncio event loop.
            loop = asyncio.get_running_loop()
            await loop.run_in_executor(None, self._step_batch, batch, most_common_t)

            # Re-insert requests that are not yet finished
            async with self._lock:
                for req in batch:
                    req.current_step += 1
                    if req.current_step >= req.steps:
                        # Finished!
                        req.future.set_result(req.z)
                    else:
                        self.active_requests.append(req)

    def _step_batch(self, batch: list[GenerationRequest], t_val: float) -> None:
        """Executes a single ODE step (Euler) for a batch of requests.

        Args:
            batch: List of GenerationRequest objects.
            t_val: The shared timestep value for this batch.
        """
        # Form batched tensors
        z_batch = torch.cat([req.z for req in batch], dim=0)

        has_cond = all(req.cond is not None for req in batch)
        cond_batch = torch.cat([req.cond for req in batch], dim=0) if has_cond else None  # type: ignore

        device = z_batch.device
        dtype = z_batch.dtype
        t_tensor = torch.full((z_batch.shape[0],), t_val, device=device, dtype=dtype)

        # Assuming all requests in this batch share the same ODE step size (dt)
        # For simplicity, we calculate dt per request and apply it.
        dts = torch.tensor(
            [req.t_seq[req.current_step + 1] - req.t_seq[req.current_step] for req in batch],
            device=device,
            dtype=dtype,
        ).view(-1, 1, 1, 1)

        with torch.no_grad():
            # Pass through model
            # This uses standard Euler integration step. Heun would require 2 model passes.
            # We assume Euler here for continuous batching simplicity, or model natively handles it.
            # Kwargs (like kv_caches) might need careful batching if used, but for simplicity
            vt = self.model(z_batch, t_tensor, cond_batch)
            if isinstance(vt, tuple):
                vt = vt[0]

            # Update latents: z_{t+1} = z_t + dt * v_t
            z_next = z_batch + dts * vt

        # Split back to individual requests
        z_chunks = z_next.chunk(len(batch), dim=0)
        for req, z_new in zip(batch, z_chunks, strict=False):
            req.z = z_new
