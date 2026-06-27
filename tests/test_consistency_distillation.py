import torch

from training.losses.consistency import ConsistencyDistillationLoss


def test_cd_loss_returns_scalar():
    cd_loss = ConsistencyDistillationLoss(num_blocks=8)
    # Student predictions at t_{n+1}
    student_out = torch.randn(2, 16, 32, 32)
    # EMA teacher predictions at t_n (target)
    teacher_out = torch.randn(2, 16, 32, 32)
    loss = cd_loss(student_out, teacher_out, block_idx=3)
    assert loss.ndim == 0, "Loss must be scalar"
    assert loss.item() > 0.0, "Loss must be positive for different inputs"


def test_cd_block_scaling_varies():
    cd_loss = ConsistencyDistillationLoss(num_blocks=8)
    student_out = torch.randn(2, 16, 32, 32)
    teacher_out = torch.randn(2, 16, 32, 32)
    loss_early = cd_loss(student_out, teacher_out, block_idx=0)
    loss_late = cd_loss(student_out, teacher_out, block_idx=7)
    # Block-wise scaling should produce different weights for different blocks
    assert not torch.allclose(loss_early, loss_late), (
        "Block scaling must differentiate early vs late blocks"
    )
