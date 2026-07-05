# ruff: noqa
import torch
import triton
import triton.language as tl


@triton.jit
def _adaln_fwd_kernel(
    X_ptr,
    Scale_ptr,
    Shift_ptr,
    Y_ptr,
    Mean_ptr,
    Rstd_ptr,
    stride_x_b,
    stride_x_n,
    stride_s_b,
    stride_s_n,
    stride_sh_b,
    stride_sh_n,
    stride_y_b,
    stride_y_n,
    N_COLS: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    pid_b = tl.program_id(0)
    pid_n = tl.program_id(1)

    X_ptr += pid_b * stride_x_b + pid_n * stride_x_n
    Scale_ptr += pid_b * stride_s_b + pid_n * stride_s_n
    Shift_ptr += pid_b * stride_sh_b + pid_n * stride_sh_n
    Y_ptr += pid_b * stride_y_b + pid_n * stride_y_n

    offsets = tl.arange(0, BLOCK_SIZE)
    mask = offsets < N_COLS

    x = tl.load(X_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
    scale = tl.load(Scale_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
    shift = tl.load(Shift_ptr + offsets, mask=mask, other=0.0).to(tl.float32)

    mean = tl.sum(x, axis=0) / N_COLS
    var = tl.sum((x - mean) * (x - mean), axis=0) / N_COLS
    rstd = tl.math.rsqrt(var + 1e-5)

    # Store mean and rstd (assumes contiguous B*N output)
    out_idx = pid_b * tl.num_programs(1) + pid_n
    tl.store(Mean_ptr + out_idx, mean)
    tl.store(Rstd_ptr + out_idx, rstd)

    x_norm = (x - mean) * rstd
    y = x_norm * (1.0 + scale) + shift

    tl.store(Y_ptr + offsets, y.to(X_ptr.dtype.element_ty), mask=mask)


@triton.jit
def _adaln_bwd_kernel(
    dY_ptr,
    X_ptr,
    Scale_ptr,
    Mean_ptr,
    Rstd_ptr,
    dX_ptr,
    dScale_ptr,
    dShift_ptr,
    stride_dy_b,
    stride_dy_n,
    stride_x_b,
    stride_x_n,
    stride_s_b,
    stride_s_n,
    stride_dx_b,
    stride_dx_n,
    stride_ds_b,
    stride_ds_n,
    stride_dsh_b,
    stride_dsh_n,
    N_COLS: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    pid_b = tl.program_id(0)
    pid_n = tl.program_id(1)

    dY_ptr += pid_b * stride_dy_b + pid_n * stride_dy_n
    X_ptr += pid_b * stride_x_b + pid_n * stride_x_n
    Scale_ptr += pid_b * stride_s_b + pid_n * stride_s_n

    dX_ptr += pid_b * stride_dx_b + pid_n * stride_dx_n
    dScale_ptr += pid_b * stride_ds_b + pid_n * stride_ds_n
    dShift_ptr += pid_b * stride_dsh_b + pid_n * stride_dsh_n

    offsets = tl.arange(0, BLOCK_SIZE)
    mask = offsets < N_COLS

    dy = tl.load(dY_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
    x = tl.load(X_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
    scale = tl.load(Scale_ptr + offsets, mask=mask, other=0.0).to(tl.float32)

    out_idx = pid_b * tl.num_programs(1) + pid_n
    mean = tl.load(Mean_ptr + out_idx)
    rstd = tl.load(Rstd_ptr + out_idx)

    x_norm = (x - mean) * rstd

    dshift = dy
    dscale = dy * x_norm

    # Store directly (if scale and shift are broadcast, atomic_add is needed! But for now we accumulate in python if needed)
    # Wait, if scale is broadcast (e.g. N=1), multiple pid_n write to the SAME location!
    # We must use atomic_add if it's broadcast!
    if stride_ds_n == 0:
        # Atomic add
        tl.atomic_add(dScale_ptr + offsets, dscale, mask=mask)
        tl.atomic_add(dShift_ptr + offsets, dshift, mask=mask)
    else:
        tl.store(dScale_ptr + offsets, dscale.to(dScale_ptr.dtype.element_ty), mask=mask)
        tl.store(dShift_ptr + offsets, dshift.to(dShift_ptr.dtype.element_ty), mask=mask)

    dx_norm = dy * (1.0 + scale)
    dx_norm_mean = tl.sum(dx_norm, axis=0) / N_COLS
    dx_norm_x_mean = tl.sum(dx_norm * x_norm, axis=0) / N_COLS

    dx = (dx_norm - dx_norm_mean - x_norm * dx_norm_x_mean) * rstd
    tl.store(dX_ptr + offsets, dx.to(dX_ptr.dtype.element_ty), mask=mask)


class FusedAdaLN(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, scale, shift):
        x = x.contiguous()
        scale = scale.contiguous()
        shift = shift.contiguous()
        # We need to broadcast scale and shift shapes to match x for strides
        B, N, D = x.shape
        scale_exp = scale.expand_as(x)
        shift_exp = shift.expand_as(x)

        y = torch.empty_like(x)
        mean = torch.empty(B * N, device=x.device, dtype=torch.float32)
        rstd = torch.empty(B * N, device=x.device, dtype=torch.float32)

        BLOCK_SIZE = triton.next_power_of_2(D)

        _adaln_fwd_kernel[(B, N)](
            x,
            scale_exp,
            shift_exp,
            y,
            mean,
            rstd,
            x.stride(0),
            x.stride(1),
            scale_exp.stride(0),
            scale_exp.stride(1),
            shift_exp.stride(0),
            shift_exp.stride(1),
            y.stride(0),
            y.stride(1),
            N_COLS=D,
            BLOCK_SIZE=BLOCK_SIZE,
        )

        ctx.save_for_backward(x, scale, mean, rstd)
        ctx.BLOCK_SIZE = BLOCK_SIZE
        ctx.D = D
        ctx.scale_shape = scale.shape
        ctx.shift_shape = shift.shape

        return y

    @staticmethod
    def backward(ctx, dy):
        dy = dy.contiguous()
        x, scale, mean, rstd = ctx.saved_tensors
        B, N, D = x.shape

        dx = torch.empty_like(x)

        # dscale and dshift must be accumulated over N if N was broadcast
        if scale.shape[1] == 1:
            dscale = torch.zeros_like(scale, dtype=torch.float32)
            dshift = torch.zeros_like(scale, dtype=torch.float32)
            stride_ds_n = 0
            stride_dsh_n = 0
        else:
            dscale = torch.empty_like(scale)
            dshift = torch.empty_like(scale)
            stride_ds_n = dscale.stride(1)
            stride_dsh_n = dshift.stride(1)

        scale_exp = scale.expand_as(x)

        _adaln_bwd_kernel[(B, N)](
            dy,
            x,
            scale_exp,
            mean,
            rstd,
            dx,
            dscale,
            dshift,
            dy.stride(0),
            dy.stride(1),
            x.stride(0),
            x.stride(1),
            scale_exp.stride(0),
            scale_exp.stride(1),
            dx.stride(0),
            dx.stride(1),
            dscale.stride(0),
            stride_ds_n,
            dshift.stride(0),
            stride_dsh_n,
            N_COLS=ctx.D,
            BLOCK_SIZE=ctx.BLOCK_SIZE,
        )

        if scale.shape[1] == 1:
            dscale = dscale.to(scale.dtype)
            dshift = dshift.to(scale.dtype)

        return dx, dscale, dshift


@torch.compiler.disable
def fused_adaln(x, scale, shift):
    return FusedAdaLN.apply(x, scale, shift)
