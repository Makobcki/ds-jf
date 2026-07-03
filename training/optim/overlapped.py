import queue
import threading
import typing

import torch


class ThreadedOverlappedOptimizer(torch.optim.Optimizer):
    """Wraps an optimizer to run parameter updates asynchronously during the backward pass.

    Uses post-accumulate gradient hooks to queue parameters for update as soon as their
    gradients are ready. A background thread processes the queue, launching optimizer
    steps in a separate CUDA stream to overlap with the ongoing backward pass.
    """

    def __init__(
        self,
        parameters: typing.Iterable[torch.nn.parameter.Parameter],
        optimizer_class: type[torch.optim.Optimizer],
        grad_accum_steps: int = 1,
        **optimizer_kwargs: typing.Any,
    ) -> None:
        # Standard Optimizer initialization
        defaults = optimizer_kwargs.copy()
        super().__init__(parameters, defaults)

        self.grad_accum_steps = max(1, grad_accum_steps)
        self.micro_step = 0
        self.param_opts = {}
        self.q = queue.Queue()
        self.stream = torch.cuda.Stream()

        # Create underlying optimizers mapping to each parameter
        for group in self.param_groups:
            for p in group["params"]:
                if p.requires_grad:
                    # Create a single-parameter optimizer instance
                    p_group = {k: v for k, v in group.items() if k != "params"}
                    self.param_opts[p] = optimizer_class([p], **p_group)
                    p.register_post_accumulate_grad_hook(self._make_hook(p))

        self.worker_thread = threading.Thread(target=self._worker, daemon=True)
        self.worker_thread.start()

    def _make_hook(self, p: torch.Tensor) -> typing.Callable[[torch.Tensor], None]:
        def hook(tensor: torch.Tensor) -> None:
            # Only update on the last micro-batch
            if (self.micro_step + 1) % self.grad_accum_steps == 0:
                self.q.put(p)

        return hook

    def _worker(self) -> None:
        with torch.cuda.stream(self.stream):
            while True:
                p = self.q.get()
                if p is None:
                    break
                # Sync LR from the wrapper's param_group to the underlying optimizer
                # We assume param belongs to the first group for simplicity,
                # but we can find the exact group if needed.
                self.param_opts[p].step()
                self.param_opts[p].zero_grad(set_to_none=True)
                self.q.task_done()

    def step(self, closure: typing.Callable[[], float] | None = None) -> None:
        """Synchronizes the overlapped updates. Called at the end of the step."""
        # Update learning rates dynamically before processing
        for group in self.param_groups:
            for p in group["params"]:
                if p in self.param_opts:
                    for k, v in group.items():
                        if k != "params":
                            self.param_opts[p].param_groups[0][k] = v

        self.q.join()
        torch.cuda.current_stream().wait_stream(self.stream)

    def zero_grad(self, set_to_none: bool = True) -> None:
        """No-op because gradients are zeroed immediately after step."""
        pass

    def set_micro_step(self, step_idx: int) -> None:
        """Sets the current micro-step index."""
        self.micro_step = step_idx
