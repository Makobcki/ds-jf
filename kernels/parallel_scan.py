import torch
import triton
import triton.language as tl

@triton.jit
def _fused_scan_fwd_kernel(
    x_ptr, dt_ptr, A_ptr, B_ptr, C_ptr, out_ptr,
    seq_len: tl.constexpr, D: tl.constexpr, N: tl.constexpr,
    BLOCK_N: tl.constexpr
):
    batch_idx = tl.program_id(0)
    d_idx = tl.program_id(1)
    
    n_offsets = tl.arange(0, BLOCK_N)
    mask_n = n_offsets < N
    
    A_ptr_d = A_ptr + d_idx * N + n_offsets
    A_log = tl.load(A_ptr_d, mask=mask_n, other=0.0).to(tl.float32)
    A_neg = -tl.exp(A_log)
    
    h = tl.zeros((BLOCK_N,), dtype=tl.float32)
    
    stride_b_x = seq_len * D
    stride_l_x = D
    
    stride_b_B = seq_len * N
    stride_l_B = N
    
    x_base = x_ptr + batch_idx * stride_b_x + d_idx
    dt_base = dt_ptr + batch_idx * stride_b_x + d_idx
    out_base = out_ptr + batch_idx * stride_b_x + d_idx
    
    B_base = B_ptr + batch_idx * stride_b_B + n_offsets
    C_base = C_ptr + batch_idx * stride_b_B + n_offsets
    
    for t in range(seq_len):
        x_val = tl.load(x_base + t * stride_l_x).to(tl.float32)
        dt_val = tl.load(dt_base + t * stride_l_x).to(tl.float32)
        
        dt_soft = tl.where(dt_val > 20.0, dt_val, tl.log(1.0 + tl.exp(dt_val)))
        
        B_val = tl.load(B_base + t * stride_l_B, mask=mask_n, other=0.0).to(tl.float32)
        C_val = tl.load(C_base + t * stride_l_B, mask=mask_n, other=0.0).to(tl.float32)
        
        dA = tl.exp(dt_soft * A_neg)
        dB_x = dt_soft * B_val * x_val
        
        h = dA * h + dB_x
        y = tl.sum(h * C_val, axis=0)
        
        tl.store(out_base + t * stride_l_x, y)

@triton.jit
def _fused_recompute_fwd_kernel(
    x_ptr, dt_ptr, A_ptr, B_ptr, C_ptr, h_ptr,
    seq_len: tl.constexpr, D: tl.constexpr, N: tl.constexpr,
    BLOCK_N: tl.constexpr
):
    batch_idx = tl.program_id(0)
    d_idx = tl.program_id(1)
    
    n_offsets = tl.arange(0, BLOCK_N)
    mask_n = n_offsets < N
    
    A_ptr_d = A_ptr + d_idx * N + n_offsets
    A_log = tl.load(A_ptr_d, mask=mask_n, other=0.0).to(tl.float32)
    A_neg = -tl.exp(A_log)
    
    h = tl.zeros((BLOCK_N,), dtype=tl.float32)
    
    stride_b_x = seq_len * D
    stride_l_x = D
    
    stride_b_B = seq_len * N
    stride_l_B = N
    
    stride_b_h = D * seq_len * N
    stride_d_h = seq_len * N
    stride_l_h = N
    
    x_base = x_ptr + batch_idx * stride_b_x + d_idx
    dt_base = dt_ptr + batch_idx * stride_b_x + d_idx
    B_base = B_ptr + batch_idx * stride_b_B + n_offsets
    
    h_base = h_ptr + batch_idx * stride_b_h + d_idx * stride_d_h + n_offsets
    
    for t in range(seq_len):
        x_val = tl.load(x_base + t * stride_l_x).to(tl.float32)
        dt_val = tl.load(dt_base + t * stride_l_x).to(tl.float32)
        
        dt_soft = tl.where(dt_val > 20.0, dt_val, tl.log(1.0 + tl.exp(dt_val)))
        B_val = tl.load(B_base + t * stride_l_B, mask=mask_n, other=0.0).to(tl.float32)
        
        dA = tl.exp(dt_soft * A_neg)
        dB_x = dt_soft * B_val * x_val
        
        h = dA * h + dB_x
        
        tl.store(h_base + t * stride_l_h, h, mask=mask_n)

@triton.jit
def _fused_scan_bwd_kernel(
    x_ptr, dt_ptr, A_ptr, B_ptr, C_ptr, h_ptr, dy_ptr,
    grad_x_ptr, grad_dt_ptr, grad_A_ptr, grad_B_ptr, grad_C_ptr,
    seq_len: tl.constexpr, D: tl.constexpr, N: tl.constexpr,
    BLOCK_N: tl.constexpr
):
    batch_idx = tl.program_id(0)
    d_idx = tl.program_id(1)
    
    n_offsets = tl.arange(0, BLOCK_N)
    mask_n = n_offsets < N
    
    A_ptr_d = A_ptr + d_idx * N + n_offsets
    A_log = tl.load(A_ptr_d, mask=mask_n, other=0.0).to(tl.float32)
    A_neg = -tl.exp(A_log)
    
    stride_b_x = seq_len * D
    stride_l_x = D
    
    stride_b_B = seq_len * N
    stride_l_B = N
    
    stride_b_h = D * seq_len * N
    stride_d_h = seq_len * N
    stride_l_h = N
    
    x_base = x_ptr + batch_idx * stride_b_x + d_idx
    dt_base = dt_ptr + batch_idx * stride_b_x + d_idx
    dy_base = dy_ptr + batch_idx * stride_b_x + d_idx
    
    grad_x_base = grad_x_ptr + batch_idx * stride_b_x + d_idx
    grad_dt_base = grad_dt_ptr + batch_idx * stride_b_x + d_idx
    
    B_base = B_ptr + batch_idx * stride_b_B + n_offsets
    C_base = C_ptr + batch_idx * stride_b_B + n_offsets
    
    grad_B_base = grad_B_ptr + batch_idx * stride_b_B + n_offsets
    grad_C_base = grad_C_ptr + batch_idx * stride_b_B + n_offsets
    grad_A_base = grad_A_ptr + d_idx * N + n_offsets
    
    h_base = h_ptr + batch_idx * stride_b_h + d_idx * stride_d_h + n_offsets
    
    dh = tl.zeros((BLOCK_N,), dtype=tl.float32)
    d_A_accum = tl.zeros((BLOCK_N,), dtype=tl.float32)
    
    for t_inv in range(seq_len):
        t = seq_len - 1 - t_inv
        
        dY = tl.load(dy_base + t * stride_l_x).to(tl.float32)
        C_val = tl.load(C_base + t * stride_l_B, mask=mask_n, other=0.0).to(tl.float32)
        
        dh_t = dY * C_val + dh
        
        h_t_val = tl.load(h_base + t * stride_l_h, mask=mask_n, other=0.0).to(tl.float32)
        if t > 0:
            h_prev = tl.load(h_base + (t - 1) * stride_l_h, mask=mask_n, other=0.0).to(tl.float32)
        else:
            h_prev = tl.zeros((BLOCK_N,), dtype=tl.float32)
            
        x_val = tl.load(x_base + t * stride_l_x).to(tl.float32)
        dt_val = tl.load(dt_base + t * stride_l_x).to(tl.float32)
        B_val = tl.load(B_base + t * stride_l_B, mask=mask_n, other=0.0).to(tl.float32)
        
        dt_soft = tl.where(dt_val > 20.0, dt_val, tl.log(1.0 + tl.exp(dt_val)))
        dt_soft_grad = 1.0 / (1.0 + tl.exp(-dt_val))
        
        dA_t = tl.exp(dt_soft * A_neg)
        
        d_dA = dh_t * h_prev
        d_dB_x = dh_t
        d_C = dY * h_t_val
        
        d_A_neg = d_dA * dt_soft * dA_t
        d_dt_soft_from_A = d_dA * A_neg * dA_t
        
        d_B = d_dB_x * dt_soft * x_val
        d_dt_soft_from_B = d_dB_x * B_val * x_val
        d_x_vec = d_dB_x * dt_soft * B_val
        
        d_dt_soft = tl.sum(d_dt_soft_from_A, axis=0) + tl.sum(d_dt_soft_from_B, axis=0)
        d_dt = d_dt_soft * dt_soft_grad
        
        d_x = tl.sum(d_x_vec, axis=0)
        d_A_accum += d_A_neg * A_neg
        
        dh = dh_t * dA_t
        
        tl.atomic_add(grad_B_base + t * stride_l_B, d_B, mask=mask_n)
        tl.atomic_add(grad_C_base + t * stride_l_B, d_C, mask=mask_n)
        
        tl.store(grad_x_base + t * stride_l_x, d_x)
        tl.store(grad_dt_base + t * stride_l_x, d_dt)
        
    tl.atomic_add(grad_A_base, d_A_accum, mask=mask_n)

class FusedMambaScan1DFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, dt, A, B, C):
        x = x.contiguous()
        dt = dt.contiguous()
        A = A.contiguous()
        B = B.contiguous()
        C = C.contiguous()
        
        ctx.save_for_backward(x, dt, A, B, C)
        
        B_batch, L, D = x.shape
        N = A.shape[1]
        
        y = torch.empty_like(x)
        
        BLOCK_N = triton.next_power_of_2(N)
        grid = (B_batch, D)
        
        _fused_scan_fwd_kernel[grid](
            x, dt, A, B, C, y,
            L, D, N, BLOCK_N=BLOCK_N
        )
        return y
        
    @staticmethod
    def backward(ctx, grad_y):
        x, dt, A, B, C = ctx.saved_tensors
        grad_y = grad_y.contiguous()
        
        B_batch, L, D = x.shape
        N = A.shape[1]
        
        h_workspace = torch.empty((B_batch, D, L, N), device=x.device, dtype=torch.float32)
        
        BLOCK_N = triton.next_power_of_2(N)
        grid = (B_batch, D)
        
        _fused_recompute_fwd_kernel[grid](
            x, dt, A, B, C, h_workspace,
            L, D, N, BLOCK_N=BLOCK_N
        )
        
        grad_x = torch.empty_like(x)
        grad_dt = torch.empty_like(dt)
        
        grad_A = torch.zeros_like(A, dtype=torch.float32)
        grad_B = torch.zeros_like(B, dtype=torch.float32)
        grad_C = torch.zeros_like(C, dtype=torch.float32)
        
        _fused_scan_bwd_kernel[grid](
            x, dt, A, B, C, h_workspace, grad_y,
            grad_x, grad_dt, grad_A, grad_B, grad_C,
            L, D, N, BLOCK_N=BLOCK_N
        )
        
        grad_A = grad_A.to(A.dtype)
        grad_B = grad_B.to(B.dtype)
        grad_C = grad_C.to(C.dtype)
        
        return grad_x, grad_dt, grad_A, grad_B, grad_C

def fused_mamba_scan_1d(x, dt, A, B, C):
    """Fully fused discrete associative scan for Mamba.
    
    Expects:
    x: (B, L, D)
    dt: (B, L, D)
    A: (D, N)
    B: (B, L, N)
    C: (B, L, N)
    
    Returns:
    y: (B, L, D)
    """
    return FusedMambaScan1DFunction.apply(x, dt, A, B, C)
