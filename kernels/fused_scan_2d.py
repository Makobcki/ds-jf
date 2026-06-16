import typing

# ruff: noqa: ANN001, ANN201, ANN202, ANN205
import torch
import triton
import triton.language as tl


@triton.jit
def _fused_2d_scan_kernel(
    x_ptr,
    dt_ptr,
    A_ptr,
    B_ptr,
    C_ptr,
    y_ptr,
    H,
    W,
    state_dim,
    head_dim,
    stride_b_x,
    stride_h_x,
    stride_w_x,
    stride_nh_x,
    stride_hd_x,
    stride_b_dt,
    stride_h_dt,
    stride_w_dt,
    stride_nh_dt,
    stride_b_B,
    stride_h_B,
    stride_w_B,
    stride_nh_B,
    stride_st_B,
    stride_b_C,
    stride_h_C,
    stride_w_C,
    stride_nh_C,
    stride_st_C,
    stride_b_y,
    stride_h_y,
    stride_w_y,
    stride_nh_y,
    stride_hd_y,
    BLOCK_H: tl.constexpr,
    BLOCK_W: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_P: tl.constexpr,
):
    batch_idx = tl.program_id(0)
    head_idx = tl.program_id(1)

    A_val = tl.load(A_ptr + head_idx).to(tl.float32)
    A_neg = -tl.exp(A_val)

    offs_n = tl.arange(0, BLOCK_N)
    offs_p = tl.arange(0, BLOCK_P)

    mask_n = offs_n < state_dim
    mask_p = offs_p < head_dim

    x_base = x_ptr + batch_idx * stride_b_x + head_idx * stride_nh_x
    dt_base = dt_ptr + batch_idx * stride_b_dt + head_idx * stride_nh_dt
    B_base = B_ptr + batch_idx * stride_b_B + head_idx * stride_nh_B
    C_base = C_ptr + batch_idx * stride_b_C + head_idx * stride_nh_C
    y_base = y_ptr + batch_idx * stride_b_y + head_idx * stride_nh_y

    for h in range(H):
        offs_w = tl.arange(0, BLOCK_W)
        mask_w = offs_w < W

        x_ptrs = (
            x_base + h * stride_h_x + offs_w[:, None] * stride_w_x + offs_p[None, :] * stride_hd_x
        )
        dt_ptrs = dt_base + h * stride_h_dt + offs_w * stride_w_dt
        B_ptrs = (
            B_base + h * stride_h_B + offs_w[:, None] * stride_w_B + offs_n[None, :] * stride_st_B
        )
        C_ptrs = (
            C_base + h * stride_h_C + offs_w[:, None] * stride_w_C + offs_n[None, :] * stride_st_C
        )

        x = tl.load(x_ptrs, mask=mask_w[:, None] & mask_p[None, :], other=0.0).to(tl.float32)
        dt = tl.load(dt_ptrs, mask=mask_w, other=0.0).to(tl.float32)
        B = tl.load(B_ptrs, mask=mask_w[:, None] & mask_n[None, :], other=0.0).to(tl.float32)
        C = tl.load(C_ptrs, mask=mask_w[:, None] & mask_n[None, :], other=0.0).to(tl.float32)

        dt_soft = tl.where(dt > 20.0, dt, tl.log(1.0 + tl.exp(dt)))
        dA = dt_soft * A_neg
        dB = B * dt_soft[:, None]

        # Forward
        dA_cumsum = tl.cumsum(dA, axis=0)
        mask = tl.exp(dA_cumsum[:, None] - dA_cumsum[None, :])
        idx = tl.arange(0, BLOCK_W)
        mask_fwd = tl.where(idx[:, None] >= idx[None, :], mask, 0.0)

        CB = tl.dot(C, tl.trans(dB))
        y_fwd = tl.dot(mask_fwd * CB, x)

        # Backward
        mask_bwd = tl.exp(dA_cumsum[None, :] - dA_cumsum[:, None])
        mask_bwd = tl.where(idx[:, None] <= idx[None, :], mask_bwd, 0.0)
        y_bwd = tl.dot(mask_bwd * CB, x)

        y_h = y_fwd + y_bwd

        # Accumulate to HBM directly (since we compute by row)
        # We will do Down/Up in another pass and add to it
        y_ptrs = (
            y_base + h * stride_h_y + offs_w[:, None] * stride_w_y + offs_p[None, :] * stride_hd_y
        )
        tl.store(y_ptrs, y_h, mask=mask_w[:, None] & mask_p[None, :])

    # Vertical pass (Down / Up)
    for w in range(W):
        offs_h = tl.arange(0, BLOCK_H)
        mask_h = offs_h < H

        x_ptrs = (
            x_base + offs_h[:, None] * stride_h_x + w * stride_w_x + offs_p[None, :] * stride_hd_x
        )
        dt_ptrs = dt_base + offs_h * stride_h_dt + w * stride_w_dt
        B_ptrs = (
            B_base + offs_h[:, None] * stride_h_B + w * stride_w_B + offs_n[None, :] * stride_st_B
        )
        C_ptrs = (
            C_base + offs_h[:, None] * stride_h_C + w * stride_w_C + offs_n[None, :] * stride_st_C
        )

        x = tl.load(x_ptrs, mask=mask_h[:, None] & mask_p[None, :], other=0.0).to(tl.float32)
        dt = tl.load(dt_ptrs, mask=mask_h, other=0.0).to(tl.float32)
        B = tl.load(B_ptrs, mask=mask_h[:, None] & mask_n[None, :], other=0.0).to(tl.float32)
        C = tl.load(C_ptrs, mask=mask_h[:, None] & mask_n[None, :], other=0.0).to(tl.float32)

        dt_soft = tl.where(dt > 20.0, dt, tl.log(1.0 + tl.exp(dt)))
        dA = dt_soft * A_neg
        dB = B * dt_soft[:, None]

        dA_cumsum = tl.cumsum(dA, axis=0)
        mask = tl.exp(dA_cumsum[:, None] - dA_cumsum[None, :])
        idx = tl.arange(0, BLOCK_H)
        mask_dn = tl.where(idx[:, None] >= idx[None, :], mask, 0.0)

        CB = tl.dot(C, tl.trans(dB))
        y_dn = tl.dot(mask_dn * CB, x)

        mask_up = tl.exp(dA_cumsum[None, :] - dA_cumsum[:, None])
        mask_up = tl.where(idx[:, None] <= idx[None, :], mask_up, 0.0)
        y_up = tl.dot(mask_up * CB, x)

        y_v = y_dn + y_up

        y_ptrs = (
            y_base + offs_h[:, None] * stride_h_y + w * stride_w_y + offs_p[None, :] * stride_hd_y
        )
        y_prev = tl.load(y_ptrs, mask=mask_h[:, None] & mask_p[None, :], other=0.0).to(tl.float32)
        tl.store(y_ptrs, y_prev + y_v, mask=mask_h[:, None] & mask_p[None, :])


@triton.jit
def _fused_2d_scan_bwd_kernel(
    x_ptr,
    dt_ptr,
    A_ptr,
    B_ptr,
    C_ptr,
    grad_y_ptr,
    grad_x_ptr,
    grad_dt_ptr,
    grad_A_ptr,
    grad_B_ptr,
    grad_C_ptr,
    H,
    W,
    state_dim,
    head_dim,
    stride_b_x,
    stride_h_x,
    stride_w_x,
    stride_nh_x,
    stride_hd_x,
    stride_b_dt,
    stride_h_dt,
    stride_w_dt,
    stride_nh_dt,
    stride_b_B,
    stride_h_B,
    stride_w_B,
    stride_nh_B,
    stride_st_B,
    stride_b_C,
    stride_h_C,
    stride_w_C,
    stride_nh_C,
    stride_st_C,
    BLOCK_H: tl.constexpr,
    BLOCK_W: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_P: tl.constexpr,
):
    batch_idx = tl.program_id(0)
    head_idx = tl.program_id(1)

    A_val = tl.load(A_ptr + head_idx).to(tl.float32)
    A_neg = -tl.exp(A_val)

    offs_n = tl.arange(0, BLOCK_N)
    offs_p = tl.arange(0, BLOCK_P)

    mask_n = offs_n < state_dim
    mask_p = offs_p < head_dim

    x_base = x_ptr + batch_idx * stride_b_x + head_idx * stride_nh_x
    dt_base = dt_ptr + batch_idx * stride_b_dt + head_idx * stride_nh_dt
    B_base = B_ptr + batch_idx * stride_b_B + head_idx * stride_nh_B
    C_base = C_ptr + batch_idx * stride_b_C + head_idx * stride_nh_C
    grad_y_base = grad_y_ptr + batch_idx * stride_b_x + head_idx * stride_nh_x

    grad_x_base = grad_x_ptr + batch_idx * stride_b_x + head_idx * stride_nh_x
    grad_dt_base = grad_dt_ptr + batch_idx * stride_b_dt + head_idx * stride_nh_dt
    grad_B_base = grad_B_ptr + batch_idx * stride_b_B + head_idx * stride_nh_B
    grad_C_base = grad_C_ptr + batch_idx * stride_b_C + head_idx * stride_nh_C

    grad_A_accum = 0.0

    # Horizontal pass (Row by row)
    for h in range(H):
        offs_w = tl.arange(0, BLOCK_W)
        mask_w = offs_w < W

        x_ptrs = (
            x_base + h * stride_h_x + offs_w[:, None] * stride_w_x + offs_p[None, :] * stride_hd_x
        )
        dt_ptrs = dt_base + h * stride_h_dt + offs_w * stride_w_dt
        B_ptrs = (
            B_base + h * stride_h_B + offs_w[:, None] * stride_w_B + offs_n[None, :] * stride_st_B
        )
        C_ptrs = (
            C_base + h * stride_h_C + offs_w[:, None] * stride_w_C + offs_n[None, :] * stride_st_C
        )
        grad_y_ptrs = (
            grad_y_base
            + h * stride_h_x
            + offs_w[:, None] * stride_w_x
            + offs_p[None, :] * stride_hd_x
        )

        x = tl.load(x_ptrs, mask=mask_w[:, None] & mask_p[None, :], other=0.0).to(tl.float32)
        dt = tl.load(dt_ptrs, mask=mask_w, other=0.0).to(tl.float32)
        B = tl.load(B_ptrs, mask=mask_w[:, None] & mask_n[None, :], other=0.0).to(tl.float32)
        C = tl.load(C_ptrs, mask=mask_w[:, None] & mask_n[None, :], other=0.0).to(tl.float32)
        grad_y = tl.load(grad_y_ptrs, mask=mask_w[:, None] & mask_p[None, :], other=0.0).to(
            tl.float32
        )

        dt_soft = tl.where(dt > 20.0, dt, tl.log(1.0 + tl.exp(dt)))
        dt_soft_grad = 1.0 / (1.0 + tl.exp(-dt))

        dA = dt_soft * A_neg
        dB = B * dt_soft[:, None]

        dA_cumsum = tl.cumsum(dA, axis=0)
        idx = tl.arange(0, BLOCK_W)

        mask = tl.exp(dA_cumsum[:, None] - dA_cumsum[None, :])
        mask_fwd = tl.where(idx[:, None] >= idx[None, :], mask, 0.0)

        mask_bwd = tl.exp(dA_cumsum[None, :] - dA_cumsum[:, None])
        mask_bwd = tl.where(idx[:, None] <= idx[None, :], mask_bwd, 0.0)

        CB = tl.dot(C, tl.trans(dB), allow_tf32=False)

        # Forward Attn = mask_fwd * CB
        # Backward Attn = mask_bwd * CB
        Attn_fwd = mask_fwd * CB
        Attn_bwd = mask_bwd * CB

        # dY has grad_y
        # grad_x from this pass:
        grad_x_fwd = tl.dot(tl.trans(Attn_fwd), grad_y, allow_tf32=False)
        grad_x_bwd = tl.dot(tl.trans(Attn_bwd), grad_y, allow_tf32=False)
        grad_x = grad_x_fwd + grad_x_bwd

        # grad_Attn_fwd = grad_y @ x^T
        grad_Attn = tl.dot(grad_y, tl.trans(x), allow_tf32=False)

        grad_CB_fwd = grad_Attn * mask_fwd
        grad_CB_bwd = grad_Attn * mask_bwd
        grad_CB = grad_CB_fwd + grad_CB_bwd

        # CB = C @ dB^T -> grad_C = grad_CB @ dB, grad_dB = grad_CB^T @ C
        grad_C = tl.dot(grad_CB, dB, allow_tf32=False)
        grad_dB = tl.dot(tl.trans(grad_CB), C, allow_tf32=False)

        # dB = B * dt_soft -> grad_B = grad_dB * dt_soft, grad_dt_soft_from_dB = sum(grad_dB * B, axis=1)
        grad_B = grad_dB * dt_soft[:, None]
        grad_dt_soft = tl.sum(grad_dB * B, axis=1)

        # mask = exp(...)
        # grad_mask_fwd = grad_Attn * CB * (idx >= idx)
        # grad_mask_bwd = grad_Attn * CB * (idx <= idx)
        grad_mask_fwd_term = grad_Attn * CB * mask_fwd
        grad_mask_bwd_term = grad_Attn * CB * mask_bwd

        grad_dA_cumsum_fwd_pass = tl.sum(grad_mask_fwd_term, axis=1) - tl.sum(
            grad_mask_fwd_term, axis=0
        )
        grad_dA_cumsum_bwd_pass = -tl.sum(grad_mask_bwd_term, axis=1) + tl.sum(
            grad_mask_bwd_term, axis=0
        )

        grad_dA_cumsum = grad_dA_cumsum_fwd_pass + grad_dA_cumsum_bwd_pass

        # dA_cumsum = cumsum(dA)
        # grad_dA = reverse_cumsum(grad_dA_cumsum)
        # tl.cumsum with reverse is not directly available, we can do:
        # reverse_cumsum(x) = sum(x) - cumsum(x) + x
        # Wait! reverse_cumsum(x) means y_i = sum_{j>=i} x_j.
        # This is total_sum - cumsum_exclusive_forward(x).
        # We can just do:
        # total_sum = sum(x)
        # cumsum_fwd = cumsum(x)
        # rev_cumsum = total_sum - cumsum_fwd + x
        grad_dA_cumsum_total = tl.sum(grad_dA_cumsum, axis=0)
        grad_dA_cumsum_fwd = tl.cumsum(grad_dA_cumsum, axis=0)
        grad_dA = grad_dA_cumsum_total - grad_dA_cumsum_fwd + grad_dA_cumsum

        # dA = dt_soft * A_neg
        grad_dt_soft += grad_dA * A_neg
        grad_A_accum += tl.sum(grad_dA * dt_soft, axis=0) * A_neg

        grad_dt = grad_dt_soft * dt_soft_grad

        # Store gradients (atomic add since Vertical pass also adds)
        grad_x_ptrs = (
            grad_x_base
            + h * stride_h_x
            + offs_w[:, None] * stride_w_x
            + offs_p[None, :] * stride_hd_x
        )
        tl.atomic_add(grad_x_ptrs, grad_x, mask=mask_w[:, None] & mask_p[None, :])

        grad_dt_ptrs = grad_dt_base + h * stride_h_dt + offs_w * stride_w_dt
        tl.atomic_add(grad_dt_ptrs, grad_dt, mask=mask_w)

        grad_B_ptrs = (
            grad_B_base
            + h * stride_h_B
            + offs_w[:, None] * stride_w_B
            + offs_n[None, :] * stride_st_B
        )
        tl.atomic_add(grad_B_ptrs, grad_B, mask=mask_w[:, None] & mask_n[None, :])

        grad_C_ptrs = (
            grad_C_base
            + h * stride_h_C
            + offs_w[:, None] * stride_w_C
            + offs_n[None, :] * stride_st_C
        )
        tl.atomic_add(grad_C_ptrs, grad_C, mask=mask_w[:, None] & mask_n[None, :])

    # Vertical pass (Col by col)
    for w in range(W):
        offs_h = tl.arange(0, BLOCK_H)
        mask_h = offs_h < H

        x_ptrs = (
            x_base + offs_h[:, None] * stride_h_x + w * stride_w_x + offs_p[None, :] * stride_hd_x
        )
        dt_ptrs = dt_base + offs_h * stride_h_dt + w * stride_w_dt
        B_ptrs = (
            B_base + offs_h[:, None] * stride_h_B + w * stride_w_B + offs_n[None, :] * stride_st_B
        )
        C_ptrs = (
            C_base + offs_h[:, None] * stride_h_C + w * stride_w_C + offs_n[None, :] * stride_st_C
        )
        grad_y_ptrs = (
            grad_y_base
            + offs_h[:, None] * stride_h_x
            + w * stride_w_x
            + offs_p[None, :] * stride_hd_x
        )

        x = tl.load(x_ptrs, mask=mask_h[:, None] & mask_p[None, :], other=0.0).to(tl.float32)
        dt = tl.load(dt_ptrs, mask=mask_h, other=0.0).to(tl.float32)
        B = tl.load(B_ptrs, mask=mask_h[:, None] & mask_n[None, :], other=0.0).to(tl.float32)
        C = tl.load(C_ptrs, mask=mask_h[:, None] & mask_n[None, :], other=0.0).to(tl.float32)
        grad_y = tl.load(grad_y_ptrs, mask=mask_h[:, None] & mask_p[None, :], other=0.0).to(
            tl.float32
        )

        dt_soft = tl.where(dt > 20.0, dt, tl.log(1.0 + tl.exp(dt)))
        dt_soft_grad = 1.0 / (1.0 + tl.exp(-dt))

        dA = dt_soft * A_neg
        dB = B * dt_soft[:, None]

        dA_cumsum = tl.cumsum(dA, axis=0)
        idx = tl.arange(0, BLOCK_H)

        mask = tl.exp(dA_cumsum[:, None] - dA_cumsum[None, :])
        mask_dn = tl.where(idx[:, None] >= idx[None, :], mask, 0.0)

        mask_up = tl.exp(dA_cumsum[None, :] - dA_cumsum[:, None])
        mask_up = tl.where(idx[:, None] <= idx[None, :], mask_up, 0.0)

        CB = tl.dot(C, tl.trans(dB), allow_tf32=False)

        Attn_dn = mask_dn * CB
        Attn_up = mask_up * CB

        grad_x_dn = tl.dot(tl.trans(Attn_dn), grad_y, allow_tf32=False)
        grad_x_up = tl.dot(tl.trans(Attn_up), grad_y, allow_tf32=False)
        grad_x = grad_x_dn + grad_x_up

        grad_Attn = tl.dot(grad_y, tl.trans(x), allow_tf32=False)

        grad_CB_dn = grad_Attn * mask_dn
        grad_CB_up = grad_Attn * mask_up
        grad_CB = grad_CB_dn + grad_CB_up

        grad_C = tl.dot(grad_CB, dB, allow_tf32=False)
        grad_dB = tl.dot(tl.trans(grad_CB), C, allow_tf32=False)

        grad_B = grad_dB * dt_soft[:, None]
        grad_dt_soft = tl.sum(grad_dB * B, axis=1)

        grad_mask_dn_term = grad_Attn * CB * mask_dn
        grad_mask_up_term = grad_Attn * CB * mask_up

        grad_dA_cumsum_dn_pass = tl.sum(grad_mask_dn_term, axis=1) - tl.sum(
            grad_mask_dn_term, axis=0
        )
        grad_dA_cumsum_up_pass = -tl.sum(grad_mask_up_term, axis=1) + tl.sum(
            grad_mask_up_term, axis=0
        )

        grad_dA_cumsum = grad_dA_cumsum_dn_pass + grad_dA_cumsum_up_pass

        grad_dA_cumsum_total = tl.sum(grad_dA_cumsum, axis=0)
        grad_dA_cumsum_fwd = tl.cumsum(grad_dA_cumsum, axis=0)
        grad_dA = grad_dA_cumsum_total - grad_dA_cumsum_fwd + grad_dA_cumsum

        grad_dt_soft += grad_dA * A_neg
        grad_A_accum += tl.sum(grad_dA * dt_soft, axis=0) * A_neg

        grad_dt = grad_dt_soft * dt_soft_grad

        grad_x_ptrs = (
            grad_x_base
            + offs_h[:, None] * stride_h_x
            + w * stride_w_x
            + offs_p[None, :] * stride_hd_x
        )
        tl.atomic_add(grad_x_ptrs, grad_x, mask=mask_h[:, None] & mask_p[None, :])

        grad_dt_ptrs = grad_dt_base + offs_h * stride_h_dt + w * stride_w_dt
        tl.atomic_add(grad_dt_ptrs, grad_dt, mask=mask_h)

        grad_B_ptrs = (
            grad_B_base
            + offs_h[:, None] * stride_h_B
            + w * stride_w_B
            + offs_n[None, :] * stride_st_B
        )
        tl.atomic_add(grad_B_ptrs, grad_B, mask=mask_h[:, None] & mask_n[None, :])

        grad_C_ptrs = (
            grad_C_base
            + offs_h[:, None] * stride_h_C
            + w * stride_w_C
            + offs_n[None, :] * stride_st_C
        )
        tl.atomic_add(grad_C_ptrs, grad_C, mask=mask_h[:, None] & mask_n[None, :])

    tl.atomic_add(grad_A_ptr + head_idx, grad_A_accum)


def naive_ssd_reference_2d(
    x: torch.Tensor, dt: torch.Tensor, A: torch.Tensor, B: torch.Tensor, C: torch.Tensor
) -> torch.Tensor:
    batch_size, H, W, n_heads, head_dim = x.shape
    dt_soft = torch.nn.functional.softplus(dt)  # (B, H, W, n_heads)
    A_neg = -torch.exp(A)  # (n_heads,)
    dA = dt_soft * A_neg  # (B, H, W, n_heads)
    dB = B * dt_soft.unsqueeze(-1)  # (B, H, W, n_heads, state_dim)

    y_fwd = torch.zeros_like(x)
    for h in range(H):
        dA_h = dA[:, h, :, :]
        dB_h = dB[:, h, :, :, :]
        x_h = x[:, h, :, :, :]
        C_h = C[:, h, :, :, :]

        dA_cumsum = torch.cumsum(dA_h, dim=1)
        mask = torch.exp(dA_cumsum.unsqueeze(2) - dA_cumsum.unsqueeze(1))
        causal = torch.tril(torch.ones(W, W, device=x.device, dtype=torch.bool)).view(1, W, W, 1)
        mask = torch.where(causal, mask, 0.0)

        CB = torch.einsum("blhn,bshn->blsh", C_h, dB_h)
        attn = mask * CB
        y_fwd[:, h, :, :, :] = torch.einsum("blsh,bshp->blhp", attn, x_h)

    y_bwd = torch.zeros_like(x)
    for h in range(H):
        dA_h = dA[:, h, :, :]
        dB_h = dB[:, h, :, :, :]
        x_h = x[:, h, :, :, :]
        C_h = C[:, h, :, :, :]

        dA_cumsum = torch.cumsum(dA_h, dim=1)
        mask = torch.exp(dA_cumsum.unsqueeze(1) - dA_cumsum.unsqueeze(2))
        anti_causal = torch.triu(torch.ones(W, W, device=x.device, dtype=torch.bool)).view(
            1, W, W, 1
        )
        mask = torch.where(anti_causal, mask, 0.0)

        CB = torch.einsum("blhn,bshn->blsh", C_h, dB_h)
        attn = mask * CB
        y_bwd[:, h, :, :, :] = torch.einsum("blsh,bshp->blhp", attn, x_h)

    y_dn = torch.zeros_like(x)
    for w in range(W):
        dA_w = dA[:, :, w, :]
        dB_w = dB[:, :, w, :, :]
        x_w = x[:, :, w, :, :]
        C_w = C[:, :, w, :, :]

        dA_cumsum = torch.cumsum(dA_w, dim=1)
        mask = torch.exp(dA_cumsum.unsqueeze(2) - dA_cumsum.unsqueeze(1))
        causal = torch.tril(torch.ones(H, H, device=x.device, dtype=torch.bool)).view(1, H, H, 1)
        mask = torch.where(causal, mask, 0.0)

        CB = torch.einsum("blhn,bshn->blsh", C_w, dB_w)
        attn = mask * CB
        y_dn[:, :, w, :, :] = torch.einsum("blsh,bshp->blhp", attn, x_w)

    y_up = torch.zeros_like(x)
    for w in range(W):
        dA_w = dA[:, :, w, :]
        dB_w = dB[:, :, w, :, :]
        x_w = x[:, :, w, :, :]
        C_w = C[:, :, w, :, :]

        dA_cumsum = torch.cumsum(dA_w, dim=1)
        mask = torch.exp(dA_cumsum.unsqueeze(1) - dA_cumsum.unsqueeze(2))
        anti_causal = torch.triu(torch.ones(H, H, device=x.device, dtype=torch.bool)).view(
            1, H, H, 1
        )
        mask = torch.where(anti_causal, mask, 0.0)

        CB = torch.einsum("blhn,bshn->blsh", C_w, dB_w)
        attn = mask * CB
        y_up[:, :, w, :, :] = torch.einsum("blsh,bshp->blhp", attn, x_w)

    return y_fwd + y_bwd + y_dn + y_up


class Fused2DScanFunction(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: typing.Any,
        x: torch.Tensor,
        dt: torch.Tensor,
        A: torch.Tensor,
        B: torch.Tensor,
        C: torch.Tensor,
    ) -> torch.Tensor:
        x = x.contiguous()
        dt = dt.contiguous()
        A = A.contiguous()
        B = B.contiguous()
        C = C.contiguous()

        ctx.save_for_backward(x, dt, A, B, C)

        batch_size, H, W, n_heads, head_dim = x.shape
        state_dim = B.shape[-1]

        y = torch.empty_like(x)

        BLOCK_H = max(16, triton.next_power_of_2(H))
        BLOCK_W = max(16, triton.next_power_of_2(W))
        BLOCK_N = max(16, triton.next_power_of_2(state_dim))
        BLOCK_P = max(16, triton.next_power_of_2(head_dim))

        grid = (batch_size, n_heads)

        _fused_2d_scan_kernel[grid](  # type: ignore
            x,
            dt,
            A,
            B,
            C,
            y,
            H,
            W,
            state_dim,
            head_dim,
            x.stride(0),
            x.stride(1),
            x.stride(2),
            x.stride(3),
            x.stride(4),
            dt.stride(0),
            dt.stride(1),
            dt.stride(2),
            dt.stride(3),
            B.stride(0),
            B.stride(1),
            B.stride(2),
            B.stride(3),
            B.stride(4),
            C.stride(0),
            C.stride(1),
            C.stride(2),
            C.stride(3),
            C.stride(4),
            y.stride(0),
            y.stride(1),
            y.stride(2),
            y.stride(3),
            y.stride(4),
            BLOCK_H=BLOCK_H,
            BLOCK_W=BLOCK_W,
            BLOCK_N=BLOCK_N,
            BLOCK_P=BLOCK_P,
        )
        return y

    @staticmethod
    def backward(
        ctx: typing.Any, grad_y: torch.Tensor
    ) -> tuple[
        torch.Tensor | None,
        torch.Tensor | None,
        torch.Tensor | None,
        torch.Tensor | None,
        torch.Tensor | None,
    ]:
        x, dt, A, B, C = ctx.saved_tensors
        grad_y = grad_y.contiguous()

        grad_x = torch.zeros_like(x)
        grad_dt = torch.zeros_like(dt)
        grad_A = torch.zeros_like(A)
        grad_B = torch.zeros_like(B)
        grad_C = torch.zeros_like(C)

        batch_size, H, W, n_heads, head_dim = x.shape
        state_dim = B.shape[-1]

        BLOCK_H = max(16, triton.next_power_of_2(H))
        BLOCK_W = max(16, triton.next_power_of_2(W))
        BLOCK_N = max(16, triton.next_power_of_2(state_dim))
        BLOCK_P = max(16, triton.next_power_of_2(head_dim))

        grid = (batch_size, n_heads)

        _fused_2d_scan_bwd_kernel[grid](  # type: ignore
            x,
            dt,
            A,
            B,
            C,
            grad_y,
            grad_x,
            grad_dt,
            grad_A,
            grad_B,
            grad_C,
            H,
            W,
            state_dim,
            head_dim,
            x.stride(0),
            x.stride(1),
            x.stride(2),
            x.stride(3),
            x.stride(4),
            dt.stride(0),
            dt.stride(1),
            dt.stride(2),
            dt.stride(3),
            B.stride(0),
            B.stride(1),
            B.stride(2),
            B.stride(3),
            B.stride(4),
            C.stride(0),
            C.stride(1),
            C.stride(2),
            C.stride(3),
            C.stride(4),
            BLOCK_H=BLOCK_H,
            BLOCK_W=BLOCK_W,
            BLOCK_N=BLOCK_N,
            BLOCK_P=BLOCK_P,
        )

        return grad_x, grad_dt, grad_A, grad_B, grad_C


def fused_2d_scan(
    x: torch.Tensor, dt: torch.Tensor, A: torch.Tensor, B: torch.Tensor, C: torch.Tensor
) -> torch.Tensor:
    return Fused2DScanFunction.apply(x, dt, A, B, C)
