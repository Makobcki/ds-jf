import torch
import triton
import triton.language as tl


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
    pid = tl.program_id(0)

    b_idx = pid // (H_padded * W_padded)
    rem = pid % (H_padded * W_padded)
    h_idx = rem // W_padded
    w_idx = rem % W_padded

    # In assemble, we read from flat_blocks and write to out (which is unpadded, unrolled)
    # The h_idx and w_idx are the padded/rolled grid coordinates.
    # The source is block layout:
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

    # We must roll back: shifted_h = (h_idx + shift) in segment, so assemble is h_idx - shift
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


def fused_block_assemble(flat_blocks, b, h_padded, w_padded, h, w, block_size, shift_size):
    dim = flat_blocks.shape[-1]
    pad_h = (block_size - h % block_size) % block_size
    pad_w = (block_size - w % block_size) % block_size

    num_blocks_h = h_padded // block_size
    num_blocks_w = w_padded // block_size

    out = torch.empty(b, h, w, dim, device=flat_blocks.device, dtype=flat_blocks.dtype)

    def grid(meta):
        return (b * h_padded * w_padded,)

    BLOCK_DIM = triton.next_power_of_2(dim)

    _fused_assemble_kernel[grid](
        flat_blocks,
        out,
        b,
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
        flat_blocks.stride(0),
        flat_blocks.stride(1),
        flat_blocks.stride(2),
        out.stride(0),
        out.stride(1),
        out.stride(2),
        out.stride(3),
        BLOCK_DIM=BLOCK_DIM,
    )

    return out.view(b, h * w, dim)


def test_triton_assemble():
    B = 2
    h, w = 14, 14
    dim = 32
    block_size = 4
    shift_size = 2

    h_padded = 16
    w_padded = 16

    from models.backbones.jamba_2d import Jamba2DBlock

    block = Jamba2DBlock(dim, block_size=block_size, shift_size=shift_size).cuda()

    flat_blocks = torch.randn(B * 16, 16, dim).cuda()

    ref_out = block._block_assemble(flat_blocks, B, h_padded, w_padded, h, w)
    out = fused_block_assemble(flat_blocks, B, h_padded, w_padded, h, w, block_size, shift_size)

    assert torch.allclose(ref_out, out, atol=1e-5)


if __name__ == "__main__":
    test_triton_assemble()
