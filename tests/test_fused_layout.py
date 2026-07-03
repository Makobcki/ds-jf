try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except ImportError:
    HAS_TRITON = False


@triton.jit
def _segment_kernel(
    x_ptr,
    out_ptr,
    B,
    H,
    W,
    C,
    pad_h,
    pad_w,
    shift_size,
    block_size,
    stride_xb,
    stride_xh,
    stride_xw,
    stride_xc,
    stride_ob,
    stride_os,
    stride_oc,
    BLOCK_C: tl.constexpr,
):
    pid_b = tl.program_id(0)
    pid_block_h = tl.program_id(1)
    pid_block_w = tl.program_id(2)

    H_padded = H + pad_h
    W_padded = W + pad_w
    num_blocks_w = W_padded // block_size

    # Calculate output block index
    (pid_b * (H_padded // block_size) * num_blocks_w + pid_block_h * num_blocks_w + pid_block_w)

    # Each thread block handles one sequence token (a single element in block_size^2) and ALL C channels
    # To maximize parallelism, let's make grid = (B, num_blocks_h, num_blocks_w * block_size^2)
    pass  # Wait, let me write a better one


def test_triton_segment():
    assert HAS_TRITON
