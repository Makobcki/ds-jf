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
        with torch.enable_grad():
            x_ = x.detach().requires_grad_(True)
            dt_ = dt.detach().requires_grad_(True)
            A_ = A.detach().requires_grad_(True)
            B_ = B.detach().requires_grad_(True)
            C_ = C.detach().requires_grad_(True)

            y = naive_ssd_reference_2d(x_, dt_, A_, B_, C_)
            y.backward(grad_y)

        return x_.grad, dt_.grad, A_.grad, B_.grad, C_.grad


def fused_2d_scan(
    x: torch.Tensor, dt: torch.Tensor, A: torch.Tensor, B: torch.Tensor, C: torch.Tensor
) -> torch.Tensor:
    return Fused2DScanFunction.apply(x, dt, A, B, C)
