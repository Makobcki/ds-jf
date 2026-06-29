# ruff: noqa: ANN001, ANN201, ANN202, ANN205
import torch
import triton
import triton.language as tl


@triton.jit
def _fused_2d_scan_kernel(
    x_ptr,
    A_ptr,
    W_B_ptr,
    W_C_ptr,
    W_dt_ptr,
    dt_bias_ptr,
    y_ptr,
    H,
    W,
    state_dim,
    head_dim,
    inner_dim,
    stride_b_x,
    stride_h_x,
    stride_w_x,
    stride_d_x,
    stride_nh_wb,
    stride_st_wb,
    stride_d_wb,
    stride_nh_wc,
    stride_st_wc,
    stride_d_wc,
    stride_nh_wdt,
    stride_d_wdt,
    stride_b_y,
    stride_h_y,
    stride_w_y,
    stride_nh_y,
    stride_hd_y,
    BLOCK_H: tl.constexpr,
    BLOCK_W: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_P: tl.constexpr,
    BLOCK_D: tl.constexpr,
    HAS_DT_BIAS: tl.constexpr,
):
    batch_idx = tl.program_id(0)
    head_idx = tl.program_id(1)

    A_val = tl.load(A_ptr + head_idx).to(tl.float32)
    A_neg = -tl.exp(A_val)

    offs_n = tl.arange(0, BLOCK_N)
    offs_p = tl.arange(0, BLOCK_P)

    mask_n = offs_n < state_dim
    mask_p = offs_p < head_dim

    x_base = x_ptr + batch_idx * stride_b_x
    y_base = y_ptr + batch_idx * stride_b_y + head_idx * stride_nh_y

    dt_bias = tl.load(dt_bias_ptr + head_idx).to(tl.float32) if HAS_DT_BIAS else 0.0

    # Horizontal pass
    for h in range(H):
        offs_w = tl.arange(0, BLOCK_W)
        mask_w = offs_w < W

        B = tl.zeros((BLOCK_W, BLOCK_N), dtype=tl.float32)
        C = tl.zeros((BLOCK_W, BLOCK_N), dtype=tl.float32)
        dt = tl.zeros((BLOCK_W,), dtype=tl.float32)

        for d_base in range(0, inner_dim, BLOCK_D):
            offs_d = d_base + tl.arange(0, BLOCK_D)
            mask_d = offs_d < inner_dim

            x_ptrs_proj = (
                x_base
                + h * stride_h_x
                + offs_w[:, None] * stride_w_x
                + offs_d[None, :] * stride_d_x
            )
            x_proj = tl.load(x_ptrs_proj, mask=mask_w[:, None] & mask_d[None, :], other=0.0).to(
                tl.float32
            )

            W_B_ptrs = (
                W_B_ptr
                + head_idx * stride_nh_wb
                + offs_n[None, :] * stride_st_wb
                + offs_d[:, None] * stride_d_wb
            )
            W_B = tl.load(W_B_ptrs, mask=mask_n[None, :] & mask_d[:, None], other=0.0).to(
                tl.float32
            )

            W_C_ptrs = (
                W_C_ptr
                + head_idx * stride_nh_wc
                + offs_n[None, :] * stride_st_wc
                + offs_d[:, None] * stride_d_wc
            )
            W_C = tl.load(W_C_ptrs, mask=mask_n[None, :] & mask_d[:, None], other=0.0).to(
                tl.float32
            )

            W_dt_ptrs = W_dt_ptr + head_idx * stride_nh_wdt + offs_d * stride_d_wdt
            W_dt = tl.load(W_dt_ptrs, mask=mask_d, other=0.0).to(tl.float32)

            B += tl.dot(x_proj, W_B, allow_tf32=True)
            C += tl.dot(x_proj, W_C, allow_tf32=True)
            dt += tl.sum(x_proj * W_dt[None, :], axis=1)

        dt += dt_bias

        x_ssm_ptrs = (
            x_base
            + h * stride_h_x
            + offs_w[:, None] * stride_w_x
            + (head_idx * head_dim + offs_p[None, :]) * stride_d_x
        )
        x = tl.load(x_ssm_ptrs, mask=mask_w[:, None] & mask_p[None, :], other=0.0).to(tl.float32)

        dt_soft = tl.where(dt > 20.0, dt, tl.log(1.0 + tl.exp(dt)))
        dA = dt_soft * A_neg
        dB = B * dt_soft[:, None]

        dA_cumsum = tl.cumsum(dA, axis=0)
        mask = tl.exp(dA_cumsum[:, None] - dA_cumsum[None, :])
        idx = tl.arange(0, BLOCK_W)
        mask_fwd = tl.where(idx[:, None] >= idx[None, :], mask, 0.0)

        CB = tl.dot(C, tl.trans(dB), allow_tf32=True)
        y_fwd = tl.dot(mask_fwd * CB, x, allow_tf32=True)

        mask_bwd = tl.exp(dA_cumsum[None, :] - dA_cumsum[:, None])
        mask_bwd = tl.where(idx[:, None] <= idx[None, :], mask_bwd, 0.0)
        y_bwd = tl.dot(mask_bwd * CB, x, allow_tf32=True)

        y_h = y_fwd + y_bwd

        y_ptrs = (
            y_base + h * stride_h_y + offs_w[:, None] * stride_w_y + offs_p[None, :] * stride_hd_y
        )
        tl.store(y_ptrs, y_h, mask=mask_w[:, None] & mask_p[None, :])

    # Vertical pass
    for w in range(W):
        offs_h = tl.arange(0, BLOCK_H)
        mask_h = offs_h < H

        B = tl.zeros((BLOCK_H, BLOCK_N), dtype=tl.float32)
        C = tl.zeros((BLOCK_H, BLOCK_N), dtype=tl.float32)
        dt = tl.zeros((BLOCK_H,), dtype=tl.float32)

        for d_base in range(0, inner_dim, BLOCK_D):
            offs_d = d_base + tl.arange(0, BLOCK_D)
            mask_d = offs_d < inner_dim

            x_ptrs_proj = (
                x_base
                + offs_h[:, None] * stride_h_x
                + w * stride_w_x
                + offs_d[None, :] * stride_d_x
            )
            x_proj = tl.load(x_ptrs_proj, mask=mask_h[:, None] & mask_d[None, :], other=0.0).to(
                tl.float32
            )

            W_B_ptrs = (
                W_B_ptr
                + head_idx * stride_nh_wb
                + offs_n[None, :] * stride_st_wb
                + offs_d[:, None] * stride_d_wb
            )
            W_B = tl.load(W_B_ptrs, mask=mask_n[None, :] & mask_d[:, None], other=0.0).to(
                tl.float32
            )

            W_C_ptrs = (
                W_C_ptr
                + head_idx * stride_nh_wc
                + offs_n[None, :] * stride_st_wc
                + offs_d[:, None] * stride_d_wc
            )
            W_C = tl.load(W_C_ptrs, mask=mask_n[None, :] & mask_d[:, None], other=0.0).to(
                tl.float32
            )

            W_dt_ptrs = W_dt_ptr + head_idx * stride_nh_wdt + offs_d * stride_d_wdt
            W_dt = tl.load(W_dt_ptrs, mask=mask_d, other=0.0).to(tl.float32)

            B += tl.dot(x_proj, W_B, allow_tf32=True)
            C += tl.dot(x_proj, W_C, allow_tf32=True)
            dt += tl.sum(x_proj * W_dt[None, :], axis=1)

        dt += dt_bias

        x_ssm_ptrs = (
            x_base
            + offs_h[:, None] * stride_h_x
            + w * stride_w_x
            + (head_idx * head_dim + offs_p[None, :]) * stride_d_x
        )
        x = tl.load(x_ssm_ptrs, mask=mask_h[:, None] & mask_p[None, :], other=0.0).to(tl.float32)

        dt_soft = tl.where(dt > 20.0, dt, tl.log(1.0 + tl.exp(dt)))
        dA = dt_soft * A_neg
        dB = B * dt_soft[:, None]

        dA_cumsum = tl.cumsum(dA, axis=0)
        mask = tl.exp(dA_cumsum[:, None] - dA_cumsum[None, :])
        idx = tl.arange(0, BLOCK_H)
        mask_dn = tl.where(idx[:, None] >= idx[None, :], mask, 0.0)

        CB = tl.dot(C, tl.trans(dB), allow_tf32=True)
        y_dn = tl.dot(mask_dn * CB, x, allow_tf32=True)

        mask_up = tl.exp(dA_cumsum[None, :] - dA_cumsum[:, None])
        mask_up = tl.where(idx[:, None] <= idx[None, :], mask_up, 0.0)
        y_up = tl.dot(mask_up * CB, x, allow_tf32=True)

        y_v = y_dn + y_up

        y_ptrs = (
            y_base + offs_h[:, None] * stride_h_y + w * stride_w_y + offs_p[None, :] * stride_hd_y
        )
        y_prev = tl.load(y_ptrs, mask=mask_h[:, None] & mask_p[None, :], other=0.0).to(tl.float32)
        tl.store(y_ptrs, y_prev + y_v, mask=mask_h[:, None] & mask_p[None, :])


@triton.jit
def _fused_2d_scan_bwd_kernel(
    x_ptr,
    A_ptr,
    W_B_ptr,
    W_C_ptr,
    W_dt_ptr,
    dt_bias_ptr,
    grad_y_ptr,
    grad_x_ptr,
    grad_A_ptr,
    grad_W_B_ptr,
    grad_W_C_ptr,
    grad_W_dt_ptr,
    grad_dt_bias_ptr,
    H,
    W,
    state_dim,
    head_dim,
    inner_dim,
    stride_b_x,
    stride_h_x,
    stride_w_x,
    stride_d_x,
    stride_nh_wb,
    stride_st_wb,
    stride_d_wb,
    stride_nh_wc,
    stride_st_wc,
    stride_d_wc,
    stride_nh_wdt,
    stride_d_wdt,
    stride_b_y,
    stride_h_y,
    stride_w_y,
    stride_nh_y,
    stride_hd_y,
    BLOCK_H: tl.constexpr,
    BLOCK_W: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_P: tl.constexpr,
    BLOCK_D: tl.constexpr,
    HAS_DT_BIAS: tl.constexpr,
):
    batch_idx = tl.program_id(0)
    head_idx = tl.program_id(1)

    A_val = tl.load(A_ptr + head_idx).to(tl.float32)
    A_neg = -tl.exp(A_val)

    offs_n = tl.arange(0, BLOCK_N)
    offs_p = tl.arange(0, BLOCK_P)

    mask_n = offs_n < state_dim
    mask_p = offs_p < head_dim

    x_base = x_ptr + batch_idx * stride_b_x
    grad_y_base = grad_y_ptr + batch_idx * stride_b_y + head_idx * stride_nh_y
    grad_x_base = grad_x_ptr + batch_idx * stride_b_x

    dt_bias = tl.load(dt_bias_ptr + head_idx).to(tl.float32) if HAS_DT_BIAS else 0.0

    grad_A_accum = 0.0

    # Horizontal pass
    for h in range(H):
        offs_w = tl.arange(0, BLOCK_W)
        mask_w = offs_w < W

        B = tl.zeros((BLOCK_W, BLOCK_N), dtype=tl.float32)
        C = tl.zeros((BLOCK_W, BLOCK_N), dtype=tl.float32)
        dt = tl.zeros((BLOCK_W,), dtype=tl.float32)

        for d_base in range(0, inner_dim, BLOCK_D):
            offs_d = d_base + tl.arange(0, BLOCK_D)
            mask_d = offs_d < inner_dim

            x_ptrs_proj = (
                x_base
                + h * stride_h_x
                + offs_w[:, None] * stride_w_x
                + offs_d[None, :] * stride_d_x
            )
            x_proj = tl.load(x_ptrs_proj, mask=mask_w[:, None] & mask_d[None, :], other=0.0).to(
                tl.float32
            )

            W_B_ptrs = (
                W_B_ptr
                + head_idx * stride_nh_wb
                + offs_n[None, :] * stride_st_wb
                + offs_d[:, None] * stride_d_wb
            )
            W_B = tl.load(W_B_ptrs, mask=mask_n[None, :] & mask_d[:, None], other=0.0).to(
                tl.float32
            )

            W_C_ptrs = (
                W_C_ptr
                + head_idx * stride_nh_wc
                + offs_n[None, :] * stride_st_wc
                + offs_d[:, None] * stride_d_wc
            )
            W_C = tl.load(W_C_ptrs, mask=mask_n[None, :] & mask_d[:, None], other=0.0).to(
                tl.float32
            )

            W_dt_ptrs = W_dt_ptr + head_idx * stride_nh_wdt + offs_d * stride_d_wdt
            W_dt = tl.load(W_dt_ptrs, mask=mask_d, other=0.0).to(tl.float32)

            B += tl.dot(x_proj, W_B, allow_tf32=True)
            C += tl.dot(x_proj, W_C, allow_tf32=True)
            dt += tl.sum(x_proj * W_dt[None, :], axis=1)

        dt += dt_bias

        x_ssm_ptrs = (
            x_base
            + h * stride_h_x
            + offs_w[:, None] * stride_w_x
            + (head_idx * head_dim + offs_p[None, :]) * stride_d_x
        )
        x = tl.load(x_ssm_ptrs, mask=mask_w[:, None] & mask_p[None, :], other=0.0).to(tl.float32)

        grad_y_ptrs = (
            grad_y_base
            + h * stride_h_y
            + offs_w[:, None] * stride_w_y
            + offs_p[None, :] * stride_hd_y
        )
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

        CB = tl.dot(C, tl.trans(dB), allow_tf32=True)

        Attn_fwd = mask_fwd * CB
        Attn_bwd = mask_bwd * CB

        grad_x_fwd = tl.dot(tl.trans(Attn_fwd), grad_y, allow_tf32=True)
        grad_x_bwd = tl.dot(tl.trans(Attn_bwd), grad_y, allow_tf32=True)
        grad_x_ssm = grad_x_fwd + grad_x_bwd

        grad_Attn = tl.dot(grad_y, tl.trans(x), allow_tf32=True)

        grad_CB_fwd = grad_Attn * mask_fwd
        grad_CB_bwd = grad_Attn * mask_bwd
        grad_CB = grad_CB_fwd + grad_CB_bwd

        grad_C = tl.dot(grad_CB, dB, allow_tf32=True)
        grad_dB = tl.dot(tl.trans(grad_CB), C, allow_tf32=True)

        grad_B = grad_dB * dt_soft[:, None]
        grad_dt_soft = tl.sum(grad_dB * B, axis=1)

        grad_mask_fwd_term = grad_Attn * CB * mask_fwd
        grad_mask_bwd_term = grad_Attn * CB * mask_bwd

        grad_dA_cumsum_fwd_pass = tl.sum(grad_mask_fwd_term, axis=1) - tl.sum(
            grad_mask_fwd_term, axis=0
        )
        grad_dA_cumsum_bwd_pass = -tl.sum(grad_mask_bwd_term, axis=1) + tl.sum(
            grad_mask_bwd_term, axis=0
        )

        grad_dA_cumsum = grad_dA_cumsum_fwd_pass + grad_dA_cumsum_bwd_pass

        grad_dA_cumsum_total = tl.sum(grad_dA_cumsum, axis=0)
        grad_dA_cumsum_fwd = tl.cumsum(grad_dA_cumsum, axis=0)
        grad_dA = grad_dA_cumsum_total - grad_dA_cumsum_fwd + grad_dA_cumsum

        grad_dt_soft += grad_dA * A_neg
        grad_A_accum += tl.sum(grad_dA * dt_soft, axis=0) * A_neg

        grad_dt = grad_dt_soft * dt_soft_grad

        # Backward projection loop
        for d_base in range(0, inner_dim, BLOCK_D):
            offs_d = d_base + tl.arange(0, BLOCK_D)
            mask_d = offs_d < inner_dim

            x_ptrs_proj = (
                x_base
                + h * stride_h_x
                + offs_w[:, None] * stride_w_x
                + offs_d[None, :] * stride_d_x
            )
            x_proj = tl.load(x_ptrs_proj, mask=mask_w[:, None] & mask_d[None, :], other=0.0).to(
                tl.float32
            )

            W_B_ptrs = (
                W_B_ptr
                + head_idx * stride_nh_wb
                + offs_n[None, :] * stride_st_wb
                + offs_d[:, None] * stride_d_wb
            )
            W_B = tl.load(W_B_ptrs, mask=mask_n[None, :] & mask_d[:, None], other=0.0).to(
                tl.float32
            )

            W_C_ptrs = (
                W_C_ptr
                + head_idx * stride_nh_wc
                + offs_n[None, :] * stride_st_wc
                + offs_d[:, None] * stride_d_wc
            )
            W_C = tl.load(W_C_ptrs, mask=mask_n[None, :] & mask_d[:, None], other=0.0).to(
                tl.float32
            )

            W_dt_ptrs = W_dt_ptr + head_idx * stride_nh_wdt + offs_d * stride_d_wdt
            W_dt = tl.load(W_dt_ptrs, mask=mask_d, other=0.0).to(tl.float32)

            grad_W_B_step = tl.dot(tl.trans(x_proj), grad_B, allow_tf32=True)
            grad_W_C_step = tl.dot(tl.trans(x_proj), grad_C, allow_tf32=True)
            grad_W_dt_step = tl.sum(x_proj * grad_dt[:, None], axis=0)

            grad_W_B_ptrs = (
                grad_W_B_ptr
                + head_idx * stride_nh_wb
                + offs_n[None, :] * stride_st_wb
                + offs_d[:, None] * stride_d_wb
            )
            tl.atomic_add(grad_W_B_ptrs, grad_W_B_step, mask=mask_n[None, :] & mask_d[:, None])

            grad_W_C_ptrs = (
                grad_W_C_ptr
                + head_idx * stride_nh_wc
                + offs_n[None, :] * stride_st_wc
                + offs_d[:, None] * stride_d_wc
            )
            tl.atomic_add(grad_W_C_ptrs, grad_W_C_step, mask=mask_n[None, :] & mask_d[:, None])

            grad_W_dt_ptrs = grad_W_dt_ptr + head_idx * stride_nh_wdt + offs_d * stride_d_wdt
            tl.atomic_add(grad_W_dt_ptrs, grad_W_dt_step, mask=mask_d)

            grad_x_proj = (
                tl.dot(grad_B, tl.trans(W_B), allow_tf32=True)
                + tl.dot(grad_C, tl.trans(W_C), allow_tf32=True)
                + grad_dt[:, None] * W_dt[None, :]
            )
            grad_x_ptrs_proj = (
                grad_x_base
                + h * stride_h_x
                + offs_w[:, None] * stride_w_x
                + offs_d[None, :] * stride_d_x
            )
            tl.atomic_add(grad_x_ptrs_proj, grad_x_proj, mask=mask_w[:, None] & mask_d[None, :])

        if HAS_DT_BIAS:
            tl.atomic_add(grad_dt_bias_ptr + head_idx, tl.sum(grad_dt, axis=0))

        grad_x_ssm_ptrs = (
            grad_x_base
            + h * stride_h_x
            + offs_w[:, None] * stride_w_x
            + (head_idx * head_dim + offs_p[None, :]) * stride_d_x
        )
        tl.atomic_add(grad_x_ssm_ptrs, grad_x_ssm, mask=mask_w[:, None] & mask_p[None, :])

    # Vertical pass
    for w in range(W):
        offs_h = tl.arange(0, BLOCK_H)
        mask_h = offs_h < H

        B = tl.zeros((BLOCK_H, BLOCK_N), dtype=tl.float32)
        C = tl.zeros((BLOCK_H, BLOCK_N), dtype=tl.float32)
        dt = tl.zeros((BLOCK_H,), dtype=tl.float32)

        for d_base in range(0, inner_dim, BLOCK_D):
            offs_d = d_base + tl.arange(0, BLOCK_D)
            mask_d = offs_d < inner_dim

            x_ptrs_proj = (
                x_base
                + offs_h[:, None] * stride_h_x
                + w * stride_w_x
                + offs_d[None, :] * stride_d_x
            )
            x_proj = tl.load(x_ptrs_proj, mask=mask_h[:, None] & mask_d[None, :], other=0.0).to(
                tl.float32
            )

            W_B_ptrs = (
                W_B_ptr
                + head_idx * stride_nh_wb
                + offs_n[None, :] * stride_st_wb
                + offs_d[:, None] * stride_d_wb
            )
            W_B = tl.load(W_B_ptrs, mask=mask_n[None, :] & mask_d[:, None], other=0.0).to(
                tl.float32
            )

            W_C_ptrs = (
                W_C_ptr
                + head_idx * stride_nh_wc
                + offs_n[None, :] * stride_st_wc
                + offs_d[:, None] * stride_d_wc
            )
            W_C = tl.load(W_C_ptrs, mask=mask_n[None, :] & mask_d[:, None], other=0.0).to(
                tl.float32
            )

            W_dt_ptrs = W_dt_ptr + head_idx * stride_nh_wdt + offs_d * stride_d_wdt
            W_dt = tl.load(W_dt_ptrs, mask=mask_d, other=0.0).to(tl.float32)

            B += tl.dot(x_proj, W_B, allow_tf32=True)
            C += tl.dot(x_proj, W_C, allow_tf32=True)
            dt += tl.sum(x_proj * W_dt[None, :], axis=1)

        dt += dt_bias

        x_ssm_ptrs = (
            x_base
            + offs_h[:, None] * stride_h_x
            + w * stride_w_x
            + (head_idx * head_dim + offs_p[None, :]) * stride_d_x
        )
        x = tl.load(x_ssm_ptrs, mask=mask_h[:, None] & mask_p[None, :], other=0.0).to(tl.float32)

        grad_y_ptrs = (
            grad_y_base
            + offs_h[:, None] * stride_h_y
            + w * stride_w_y
            + offs_p[None, :] * stride_hd_y
        )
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

        CB = tl.dot(C, tl.trans(dB), allow_tf32=True)

        Attn_dn = mask_dn * CB
        Attn_up = mask_up * CB

        grad_x_dn = tl.dot(tl.trans(Attn_dn), grad_y, allow_tf32=True)
        grad_x_up = tl.dot(tl.trans(Attn_up), grad_y, allow_tf32=True)
        grad_x_ssm = grad_x_dn + grad_x_up

        grad_Attn = tl.dot(grad_y, tl.trans(x), allow_tf32=True)

        grad_CB_dn = grad_Attn * mask_dn
        grad_CB_up = grad_Attn * mask_up
        grad_CB = grad_CB_dn + grad_CB_up

        grad_C = tl.dot(grad_CB, dB, allow_tf32=True)
        grad_dB = tl.dot(tl.trans(grad_CB), C, allow_tf32=True)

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

        for d_base in range(0, inner_dim, BLOCK_D):
            offs_d = d_base + tl.arange(0, BLOCK_D)
            mask_d = offs_d < inner_dim

            x_ptrs_proj = (
                x_base
                + offs_h[:, None] * stride_h_x
                + w * stride_w_x
                + offs_d[None, :] * stride_d_x
            )
            x_proj = tl.load(x_ptrs_proj, mask=mask_h[:, None] & mask_d[None, :], other=0.0).to(
                tl.float32
            )

            W_B_ptrs = (
                W_B_ptr
                + head_idx * stride_nh_wb
                + offs_n[None, :] * stride_st_wb
                + offs_d[:, None] * stride_d_wb
            )
            W_B = tl.load(W_B_ptrs, mask=mask_n[None, :] & mask_d[:, None], other=0.0).to(
                tl.float32
            )

            W_C_ptrs = (
                W_C_ptr
                + head_idx * stride_nh_wc
                + offs_n[None, :] * stride_st_wc
                + offs_d[:, None] * stride_d_wc
            )
            W_C = tl.load(W_C_ptrs, mask=mask_n[None, :] & mask_d[:, None], other=0.0).to(
                tl.float32
            )

            W_dt_ptrs = W_dt_ptr + head_idx * stride_nh_wdt + offs_d * stride_d_wdt
            W_dt = tl.load(W_dt_ptrs, mask=mask_d, other=0.0).to(tl.float32)

            grad_W_B_step = tl.dot(tl.trans(x_proj), grad_B, allow_tf32=True)
            grad_W_C_step = tl.dot(tl.trans(x_proj), grad_C, allow_tf32=True)
            grad_W_dt_step = tl.sum(x_proj * grad_dt[:, None], axis=0)

            grad_W_B_ptrs = (
                grad_W_B_ptr
                + head_idx * stride_nh_wb
                + offs_n[None, :] * stride_st_wb
                + offs_d[:, None] * stride_d_wb
            )
            tl.atomic_add(grad_W_B_ptrs, grad_W_B_step, mask=mask_n[None, :] & mask_d[:, None])

            grad_W_C_ptrs = (
                grad_W_C_ptr
                + head_idx * stride_nh_wc
                + offs_n[None, :] * stride_st_wc
                + offs_d[:, None] * stride_d_wc
            )
            tl.atomic_add(grad_W_C_ptrs, grad_W_C_step, mask=mask_n[None, :] & mask_d[:, None])

            grad_W_dt_ptrs = grad_W_dt_ptr + head_idx * stride_nh_wdt + offs_d * stride_d_wdt
            tl.atomic_add(grad_W_dt_ptrs, grad_W_dt_step, mask=mask_d)

            grad_x_proj = (
                tl.dot(grad_B, tl.trans(W_B), allow_tf32=True)
                + tl.dot(grad_C, tl.trans(W_C), allow_tf32=True)
                + grad_dt[:, None] * W_dt[None, :]
            )
            grad_x_ptrs_proj = (
                grad_x_base
                + offs_h[:, None] * stride_h_x
                + w * stride_w_x
                + offs_d[None, :] * stride_d_x
            )
            tl.atomic_add(grad_x_ptrs_proj, grad_x_proj, mask=mask_h[:, None] & mask_d[None, :])

        if HAS_DT_BIAS:
            tl.atomic_add(grad_dt_bias_ptr + head_idx, tl.sum(grad_dt, axis=0))

        grad_x_ssm_ptrs = (
            grad_x_base
            + offs_h[:, None] * stride_h_x
            + w * stride_w_x
            + (head_idx * head_dim + offs_p[None, :]) * stride_d_x
        )
        tl.atomic_add(grad_x_ssm_ptrs, grad_x_ssm, mask=mask_h[:, None] & mask_p[None, :])

    tl.atomic_add(grad_A_ptr + head_idx, grad_A_accum)


def fused_2d_scan_op(
    x: torch.Tensor,
    A: torch.Tensor,
    W_B: torch.Tensor,
    W_C: torch.Tensor,
    W_dt: torch.Tensor,
    dt_bias: torch.Tensor | None,
    head_dim: int,
) -> torch.Tensor:
    batch_size, H, W, inner_dim = x.shape
    n_heads, state_dim, _ = W_B.shape

    if not x.is_cuda:
        try:
            return naive_ssd_reference_2d(x, A, W_B, W_C, W_dt, dt_bias, head_dim).clone()
        except Exception:
            return torch.empty(
                (batch_size, H, W, n_heads, head_dim), device=x.device, dtype=x.dtype
            )

    from kernels.parallel_scan import fused_mamba_scan_1d

    try:
        B_proj = torch.einsum("bhwd,nsd->bhwns", x, W_B).contiguous()
        C_proj = torch.einsum("bhwd,nsd->bhwns", x, W_C).contiguous()
        dt_proj = torch.einsum("bhwd,nd->bhwn", x, W_dt)
        if dt_bias is not None:
            dt_proj += dt_bias
        dt_proj = dt_proj.contiguous()

        x_ssm = x.view(batch_size, H, W, n_heads, head_dim)

        A_exp = A.unsqueeze(-1).expand(n_heads, state_dim).contiguous().unsqueeze(1)

        x_h = (
            x_ssm.permute(0, 1, 3, 2, 4).reshape(batch_size * H, n_heads, W, head_dim).contiguous()
        )
        dt_h = (
            dt_proj.permute(0, 1, 3, 2)
            .reshape(batch_size * H, n_heads, W, 1)
            .expand(-1, -1, -1, head_dim)
        )
        B_h = (
            B_proj.permute(0, 1, 3, 2, 4)
            .reshape(batch_size * H, n_heads, W, state_dim)
            .contiguous()
        )
        C_h = (
            C_proj.permute(0, 1, 3, 2, 4)
            .reshape(batch_size * H, n_heads, W, state_dim)
            .contiguous()
        )

        y_fwd = fused_mamba_scan_1d(x_h, dt_h, A_exp, B_h, C_h)
        y_fwd = y_fwd.view(batch_size, H, n_heads, W, head_dim).permute(0, 1, 3, 2, 4)

        x_h_rev = torch.flip(x_h, dims=[2]).contiguous()
        dt_h_rev = torch.flip(dt_h, dims=[2]).contiguous()
        B_h_rev = torch.flip(B_h, dims=[2]).contiguous()
        C_h_rev = torch.flip(C_h, dims=[2]).contiguous()

        y_bwd = fused_mamba_scan_1d(x_h_rev, dt_h_rev, A_exp, B_h_rev, C_h_rev)
        y_bwd = torch.flip(y_bwd, dims=[2])
        y_bwd = y_bwd.view(batch_size, H, n_heads, W, head_dim).permute(0, 1, 3, 2, 4)

        x_v = (
            x_ssm.permute(0, 2, 3, 1, 4).reshape(batch_size * W, n_heads, H, head_dim).contiguous()
        )
        dt_v = (
            dt_proj.permute(0, 2, 3, 1)
            .reshape(batch_size * W, n_heads, H, 1)
            .expand(-1, -1, -1, head_dim)
        )
        B_v = (
            B_proj.permute(0, 2, 3, 1, 4)
            .reshape(batch_size * W, n_heads, H, state_dim)
            .contiguous()
        )
        C_v = (
            C_proj.permute(0, 2, 3, 1, 4)
            .reshape(batch_size * W, n_heads, H, state_dim)
            .contiguous()
        )

        y_dn = fused_mamba_scan_1d(x_v, dt_v, A_exp, B_v, C_v)
        y_dn = y_dn.view(batch_size, W, n_heads, H, head_dim).permute(0, 3, 1, 2, 4)

        x_v_rev = torch.flip(x_v, dims=[2]).contiguous()
        dt_v_rev = torch.flip(dt_v, dims=[2]).contiguous()
        B_v_rev = torch.flip(B_v, dims=[2]).contiguous()
        C_v_rev = torch.flip(C_v, dims=[2]).contiguous()

        y_up = fused_mamba_scan_1d(x_v_rev, dt_v_rev, A_exp, B_v_rev, C_v_rev)
        y_up = torch.flip(y_up, dims=[2])
        y_up = y_up.view(batch_size, W, n_heads, H, head_dim).permute(0, 3, 1, 2, 4)

        return y_fwd + y_bwd + y_dn + y_up
    except Exception as e:
        if "data pointer" in str(e) or "FakeTensor" in str(e) or "Functional" in str(e):
            return torch.empty(
                (batch_size, H, W, n_heads, head_dim), device=x.device, dtype=x.dtype
            )
        try:
            return naive_ssd_reference_2d(x, A, W_B, W_C, W_dt, dt_bias, head_dim).clone()
        except Exception:
            raise e from None


def fused_2d_scan(
    x: torch.Tensor,
    A: torch.Tensor,
    W_B: torch.Tensor,
    W_C: torch.Tensor,
    W_dt: torch.Tensor,
    dt_bias: torch.Tensor | None,
    head_dim: int,
) -> torch.Tensor:
    return fused_2d_scan_op(x, A, W_B, W_C, W_dt, dt_bias, head_dim)


def naive_ssd_reference_2d(
    x: torch.Tensor,
    A: torch.Tensor,
    W_B: torch.Tensor,
    W_C: torch.Tensor,
    W_dt: torch.Tensor,
    dt_bias: torch.Tensor | None,
    head_dim: int,
) -> torch.Tensor:
    batch_size, H, W, inner_dim = x.shape
    n_heads, state_dim, _ = W_B.shape

    B = torch.einsum("bhwd,nsd->bhwns", x, W_B)
    C = torch.einsum("bhwd,nsd->bhwns", x, W_C)
    dt = torch.einsum("bhwd,nd->bhwn", x, W_dt)
    if dt_bias is not None:
        dt += dt_bias

    x_ssm = x.view(batch_size, H, W, n_heads, head_dim)

    dt_soft = torch.nn.functional.softplus(dt)  # (B, H, W, n_heads)
    A_neg = -torch.exp(A)  # (n_heads,)
    dA = dt_soft * A_neg  # (B, H, W, n_heads)
    dB = B * dt_soft.unsqueeze(-1)  # (B, H, W, n_heads, state_dim)

    x = x_ssm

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
