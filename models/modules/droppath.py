import typing

import torch


def apply_droppath(
    x: torch.Tensor,
    drop_prob: float,
    mode: str,
    fn: typing.Callable[..., torch.Tensor],
    batch_kwargs: dict[str, torch.Tensor | None],
    static_kwargs: dict[str, typing.Any],
) -> torch.Tensor:
    """Applies DropPath (Stochastic Depth) to a residual function: x + fn(x)."""
    if drop_prob == 0.0 or not x.requires_grad:
        return x + fn(
            x, **{k: v for k, v in batch_kwargs.items() if v is not None}, **static_kwargs
        )

    if mode == "layer":
        if torch.rand(1).item() < drop_prob:
            return x
        return x + fn(
            x, **{k: v for k, v in batch_kwargs.items() if v is not None}, **static_kwargs
        )

    keep_prob = 1.0 - drop_prob
    batch_size = x.shape[0]

    if mode == "standard":
        mask = torch.rand(batch_size, 1, 1, device=x.device, dtype=x.dtype) >= drop_prob
        out = fn(x, **{k: v for k, v in batch_kwargs.items() if v is not None}, **static_kwargs)
        return x + (out * mask) / keep_prob

    if mode == "packing":
        mask = torch.rand(batch_size, device=x.device) >= drop_prob
        if not mask.any():
            return x
        if mask.all():
            return x + fn(
                x, **{k: v for k, v in batch_kwargs.items() if v is not None}, **static_kwargs
            )

        x_active = x[mask]
        active_kwargs = {}
        for k, v in batch_kwargs.items():
            if v is not None:
                active_kwargs[k] = v[mask]

        out_active = fn(x_active, **active_kwargs, **static_kwargs)

        # Scatter back
        out_full = torch.zeros_like(x)
        out_full[mask] = out_active
        return x + out_full / keep_prob

    raise ValueError(f"Unknown drop_path_mode: {mode}")
