import typing
from unittest.mock import MagicMock, patch

import torch

from models.backbones.jamba_2d import CPAllGather


@patch("torch.distributed.get_world_size", return_value=2)
@patch("torch.distributed.get_rank", return_value=0)
def test_cp_allgather_forward_backward(mock_rank: MagicMock, mock_world_size: MagicMock) -> None:
    B, N, C = 2, 4, 8
    x_local = torch.randn(B, N, C, requires_grad=True)
    group = MagicMock()

    def mock_all_gather_into_tensor(
        output_tensor: torch.Tensor, input_tensor: torch.Tensor, group: typing.Any = None
    ) -> None:
        output_tensor[:, :N, :].copy_(input_tensor)
        output_tensor[:, N:, :].copy_(torch.zeros_like(input_tensor))

    with (
        patch(
            "torch.distributed.all_gather_into_tensor", side_effect=mock_all_gather_into_tensor
        ) as mock_gather_into,
        patch("torch.distributed.all_gather") as mock_gather,
    ):
        out = CPAllGather.apply(x_local, group)

        # Verify output shape is (B, N * world_size, C)
        assert out.shape == (B, N * 2, C)

        # Verify backward pass
        grad_output = torch.randn_like(out)
        out.backward(grad_output)

        # In backward pass, rank=0 should get the first chunk
        expected_grad = grad_output[:, :N, :]
        assert torch.allclose(x_local.grad, expected_grad)

        # Verify that all_gather_into_tensor is called instead of all_gather
        mock_gather_into.assert_called_once()
        mock_gather.assert_not_called()
