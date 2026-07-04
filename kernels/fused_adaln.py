import torch
import triton
import triton.language as tl

@triton.jit
def _adaln_fwd_kernel(
    X_ptr, Scale_ptr, Shift_ptr, Y_ptr, Mean_ptr, Rstd_ptr,
    stride_x, stride_s, stride_sh, stride_y,
    N_COLS: tl.constexpr, BLOCK_SIZE: tl.constexpr
):
    pid = tl.program_id(0)
    X_ptr += pid * stride_x
    Scale_ptr += pid * stride_s
    Shift_ptr += pid * stride_sh
    Y_ptr += pid * stride_y
    
    offsets = tl.arange(0, BLOCK_SIZE)
    mask = offsets < N_COLS
    
    x = tl.load(X_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
    scale = tl.load(Scale_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
    shift = tl.load(Shift_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
    
    mean = tl.sum(x, axis=0) / N_COLS
    var = tl.sum((x - mean) * (x - mean), axis=0) / N_COLS
    rstd = tl.math.rsqrt(var + 1e-5)
    
    tl.store(Mean_ptr + pid, mean)
    tl.store(Rstd_ptr + pid, rstd)
    
    x_norm = (x - mean) * rstd
    y = x_norm * (1.0 + scale) + shift
    
    tl.store(Y_ptr + offsets, y.to(X_ptr.dtype.element_ty), mask=mask)

@triton.jit
def _adaln_bwd_kernel(
    dY_ptr, X_ptr, Scale_ptr, Mean_ptr, Rstd_ptr,
    dX_ptr, dScale_ptr, dShift_ptr,
    stride_dy, stride_x, stride_s, stride_dx, stride_ds, stride_dsh,
    N_COLS: tl.constexpr, BLOCK_SIZE: tl.constexpr
):
    pid = tl.program_id(0)
    dY_ptr += pid * stride_dy
    X_ptr += pid * stride_x
    Scale_ptr += pid * stride_s
    dX_ptr += pid * stride_dx
    dScale_ptr += pid * stride_ds
    dShift_ptr += pid * stride_dsh
    
    offsets = tl.arange(0, BLOCK_SIZE)
    mask = offsets < N_COLS
    
    dy = tl.load(dY_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
    x = tl.load(X_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
    scale = tl.load(Scale_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
    
    mean = tl.load(Mean_ptr + pid)
    rstd = tl.load(Rstd_ptr + pid)
    
    x_norm = (x - mean) * rstd
    
    # Gradients w.r.t shift and scale
    dshift = dy
    dscale = dy * x_norm
    
    tl.store(dShift_ptr + offsets, dshift.to(dShift_ptr.dtype.element_ty), mask=mask)
    tl.store(dScale_ptr + offsets, dscale.to(dScale_ptr.dtype.element_ty), mask=mask)
    
    # Gradients w.r.t x (layer norm backward)
    dx_norm = dy * (1.0 + scale)
    dx_norm_mean = tl.sum(dx_norm, axis=0) / N_COLS
    dx_norm_x_mean = tl.sum(dx_norm * x_norm, axis=0) / N_COLS
    
    dx = (dx_norm - dx_norm_mean - x_norm * dx_norm_x_mean) * rstd
    tl.store(dX_ptr + offsets, dx.to(dX_ptr.dtype.element_ty), mask=mask)

class FusedAdaLN(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, scale, shift):
        B, N, D = x.shape
        x_flat = x.view(-1, D)
        scale_flat = scale.view(-1, D)
        shift_flat = shift.view(-1, D)
        
        y_flat = torch.empty_like(x_flat)
        mean = torch.empty(B * N, device=x.device, dtype=torch.float32)
        rstd = torch.empty(B * N, device=x.device, dtype=torch.float32)
        
        BLOCK_SIZE = triton.next_power_of_2(D)
        
        _adaln_fwd_kernel[(B * N,)](
            x_flat, scale_flat, shift_flat, y_flat, mean, rstd,
            x_flat.stride(0), scale_flat.stride(0), shift_flat.stride(0), y_flat.stride(0),
            N_COLS=D, BLOCK_SIZE=BLOCK_SIZE
        )
        
        ctx.save_for_backward(x_flat, scale_flat, mean, rstd)
        ctx.BLOCK_SIZE = BLOCK_SIZE
        ctx.D = D
        ctx.orig_shape = x.shape
        
        return y_flat.view(*x.shape)

    @staticmethod
    def backward(ctx, dy):
        dy = dy.contiguous()
        x_flat, scale_flat, mean, rstd = ctx.saved_tensors
        dy_flat = dy.view(-1, ctx.D)
        
        dx_flat = torch.empty_like(x_flat)
        dscale_flat = torch.empty_like(scale_flat)
        dshift_flat = torch.empty_like(scale_flat)
        
        _adaln_bwd_kernel[(x_flat.shape[0],)](
            dy_flat, x_flat, scale_flat, mean, rstd,
            dx_flat, dscale_flat, dshift_flat,
            dy_flat.stride(0), x_flat.stride(0), scale_flat.stride(0),
            dx_flat.stride(0), dscale_flat.stride(0), dshift_flat.stride(0),
            N_COLS=ctx.D, BLOCK_SIZE=ctx.BLOCK_SIZE
        )
        
        return dx_flat.view(ctx.orig_shape), dscale_flat.view(ctx.orig_shape), dshift_flat.view(ctx.orig_shape)

def fused_adaln(x, scale, shift):
    return FusedAdaLN.apply(x, scale, shift)
