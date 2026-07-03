import torch
import triton
import triton.language as tl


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
    # Cast back to original dtype
    # To keep things simple in Triton, we can just cast back
    tl.store(out_ptrs, x_val, mask=dim_mask)


def fused_block_segment(x, h, w, block_size, shift_size):
    B, seq_len, dim = x.shape
    x_grid = x.view(B, h, w, dim)

    pad_h = (block_size - h % block_size) % block_size
    pad_w = (block_size - w % block_size) % block_size

    h_padded = h + pad_h
    w_padded = w + pad_w
    num_blocks_h = h_padded // block_size
    num_blocks_w = w_padded // block_size

    out = torch.zeros(
        B * num_blocks_h * num_blocks_w,
        block_size * block_size,
        dim,
        device=x.device,
        dtype=x.dtype,
    )

    def grid(meta):
        return (B * h_padded * w_padded,)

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


def test_triton_segment():
    B = 2
    h, w = 14, 14
    dim = 32
    block_size = 4
    shift_size = 2

    x = torch.randn(B, h * w, dim).cuda()

    from models.backbones.jamba_2d import Jamba2DBlock

    block = Jamba2DBlock(dim, block_size=block_size, shift_size=shift_size).cuda()

    ref_out, ref_h, ref_w = block._block_segment(x, h, w)

    out, h_padded, w_padded = fused_block_segment(x, h, w, block_size, shift_size)

    assert h_padded == ref_h
    assert w_padded == ref_w
    assert torch.allclose(ref_out, out, atol=1e-5)


if __name__ == "__main__":
    test_triton_segment()
