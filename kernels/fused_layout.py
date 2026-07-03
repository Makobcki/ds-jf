# pyright: reportGeneralTypeIssues=false, reportAttributeAccessIssue=false, reportCallIssue=false, reportInvalidTypeForm=false

"""Custom Triton kernels for fused memory layout transformations."""

# ruff: noqa: ANN001, ANN202, E731

import typing

import torch

try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except ImportError:
    HAS_TRITON = False

if not HAS_TRITON:

    class MockTriton:
        def jit(self, fn: typing.Any) -> typing.Any:
            return fn

        def next_power_of_2(self, n: int) -> int:
            return 1 << (n - 1).bit_length()

    triton = MockTriton()

    class MockTL:
        class constexpr:
            pass

    tl = MockTL()


@triton.jit
def _fused_segment_kernel(
    x_ptr,
    out_ptr,
    B,
    H,
    W,
    dim,
    pad_h,
    pad_w,
    H_padded,
    W_padded,
    block_size,
    shift_size,
    num_blocks_h,
    num_blocks_w,
    stride_xb,
    stride_xh,
    stride_xw,
    stride_xd,
    stride_ob,
    stride_on,
    stride_od,
    BLOCK_DIM: tl.constexpr,
):
    """Fuses roll, pad, and block segmentation into a single kernel."""
    pid = tl.program_id(0)

    b_idx = pid // (H_padded * W_padded)
    rem = pid % (H_padded * W_padded)
    h_idx = rem // W_padded
    w_idx = rem % W_padded

    h_orig = (h_idx + shift_size) % H_padded
    w_orig = (w_idx + shift_size) % W_padded

    valid = (h_orig < H) & (w_orig < W)

    x_val = tl.zeros([BLOCK_DIM], dtype=tl.float32)
    dim_offsets = tl.arange(0, BLOCK_DIM)
    dim_mask = dim_offsets < dim

    if valid:
        x_ptrs = (
            x_ptr
            + b_idx * stride_xb
            + h_orig * stride_xh
            + w_orig * stride_xw
            + dim_offsets * stride_xd
        )
        x_val = tl.load(x_ptrs, mask=dim_mask, other=0.0).to(tl.float32)

    block_h = h_idx // block_size
    block_w = w_idx // block_size
    in_block_h = h_idx % block_size
    in_block_w = w_idx % block_size

    block_idx = b_idx * (num_blocks_h * num_blocks_w) + block_h * num_blocks_w + block_w
    token_idx = in_block_h * block_size + in_block_w

    out_ptrs = out_ptr + block_idx * stride_ob + token_idx * stride_on + dim_offsets * stride_od
    tl.store(out_ptrs, x_val, mask=dim_mask)


def fused_block_segment(
    x: torch.Tensor, h: int, w: int, block_size: int, shift_size: int
) -> tuple[torch.Tensor, int, int]:
    """Segments an image grid into overlapping blocks."""
    B, seq_len, dim = x.shape
    x_grid = x.view(B, h, w, dim)

    pad_h = (block_size - h % block_size) % block_size
    pad_w = (block_size - w % block_size) % block_size

    h_padded = h + pad_h
    w_padded = w + pad_w

    if (
        getattr(x, "is_fake", False)
        or type(x).__name__ == "FakeTensor"
        or torch.compiler.is_compiling()
    ):
        if pad_h > 0 or pad_w > 0:
            x_grid = torch.nn.functional.pad(x_grid, (0, 0, 0, pad_w, 0, pad_h))
        if shift_size > 0:
            x_grid = torch.roll(x_grid, shifts=(-shift_size, -shift_size), dims=(1, 2))
        blocks = x_grid.view(
            B, h_padded // block_size, block_size, w_padded // block_size, block_size, dim
        )
        blocks = blocks.permute(0, 1, 3, 2, 4, 5).contiguous()
        return blocks.view(-1, block_size * block_size, dim), h_padded, w_padded

    num_blocks_h = h_padded // block_size
    num_blocks_w = w_padded // block_size

    out = torch.empty(
        B * num_blocks_h * num_blocks_w,
        block_size * block_size,
        dim,
        device=x.device,
        dtype=x.dtype,
    )

    grid = lambda meta: (B * h_padded * w_padded,)
    BLOCK_DIM = triton.next_power_of_2(dim)

    _fused_segment_kernel[grid](
        x_grid,
        out,
        B,
        h,
        w,
        dim,
        pad_h,
        pad_w,
        h_padded,
        w_padded,
        block_size,
        shift_size,
        num_blocks_h,
        num_blocks_w,
        x_grid.stride(0),
        x_grid.stride(1),
        x_grid.stride(2),
        x_grid.stride(3),
        out.stride(0),
        out.stride(1),
        out.stride(2),
        BLOCK_DIM=BLOCK_DIM,
    )

    return out, h_padded, w_padded


@triton.jit
def _fused_assemble_kernel(
    blocks_ptr,
    out_ptr,
    B,
    H,
    W,
    dim,
    pad_h,
    pad_w,
    H_padded,
    W_padded,
    block_size,
    shift_size,
    num_blocks_h,
    num_blocks_w,
    stride_bb,
    stride_bn,
    stride_bd,
    stride_ob,
    stride_oh,
    stride_ow,
    stride_od,
    BLOCK_DIM: tl.constexpr,
):
    """Fuses block assembly, un-pad, and un-roll into a single kernel."""
    pid = tl.program_id(0)

    b_idx = pid // (H_padded * W_padded)
    rem = pid % (H_padded * W_padded)
    h_idx = rem // W_padded
    w_idx = rem % W_padded

    block_h = h_idx // block_size
    block_w = w_idx // block_size
    in_block_h = h_idx % block_size
    in_block_w = w_idx % block_size

    block_idx = b_idx * (num_blocks_h * num_blocks_w) + block_h * num_blocks_w + block_w
    token_idx = in_block_h * block_size + in_block_w

    dim_offsets = tl.arange(0, BLOCK_DIM)
    dim_mask = dim_offsets < dim

    blocks_ptrs = (
        blocks_ptr + block_idx * stride_bb + token_idx * stride_bn + dim_offsets * stride_bd
    )
    val = tl.load(blocks_ptrs, mask=dim_mask, other=0.0)

    h_orig = (h_idx + shift_size) % H_padded
    w_orig = (w_idx + shift_size) % W_padded

    valid = (h_orig < H) & (w_orig < W)

    if valid:
        out_ptrs = (
            out_ptr
            + b_idx * stride_ob
            + h_orig * stride_oh
            + w_orig * stride_ow
            + dim_offsets * stride_od
        )
        tl.store(out_ptrs, val, mask=dim_mask)


def fused_block_assemble(
    flat_blocks: torch.Tensor,
    batch_size: int,
    h_padded: int,
    w_padded: int,
    h_orig: int,
    w_orig: int,
    block_size: int,
    shift_size: int,
) -> torch.Tensor:
    """Reassembles flat blocks back into sequence while un-rolling and cropping."""
    dim = flat_blocks.shape[-1]

    if (
        getattr(flat_blocks, "is_fake", False)
        or type(flat_blocks).__name__ == "FakeTensor"
        or torch.compiler.is_compiling()
    ):
        num_blocks_h = h_padded // block_size
        num_blocks_w = w_padded // block_size
        blocks = flat_blocks.view(
            batch_size, num_blocks_h, num_blocks_w, block_size, block_size, dim
        )
        blocks = blocks.permute(0, 1, 3, 2, 4, 5).contiguous()
        grid = blocks.view(batch_size, h_padded, w_padded, dim)
        if shift_size > 0:
            grid = torch.roll(grid, shifts=(shift_size, shift_size), dims=(1, 2))
        return grid[:, :h_orig, :w_orig, :].reshape(batch_size, h_orig * w_orig, dim)

    pad_h = h_padded - h_orig
    pad_w = w_padded - w_orig

    num_blocks_h = h_padded // block_size
    num_blocks_w = w_padded // block_size

    out = torch.empty(
        batch_size, h_orig, w_orig, dim, device=flat_blocks.device, dtype=flat_blocks.dtype
    )

    grid = lambda meta: (batch_size * h_padded * w_padded,)
    BLOCK_DIM = triton.next_power_of_2(dim)

    _fused_assemble_kernel[grid](
        flat_blocks,
        out,
        batch_size,
        h_orig,
        w_orig,
        dim,
        pad_h,
        pad_w,
        h_padded,
        w_padded,
        block_size,
        shift_size,
        num_blocks_h,
        num_blocks_w,
        flat_blocks.stride(0),
        flat_blocks.stride(1),
        flat_blocks.stride(2),
        out.stride(0),
        out.stride(1),
        out.stride(2),
        out.stride(3),
        BLOCK_DIM=BLOCK_DIM,
    )

    return out.view(batch_size, h_orig * w_orig, dim)
