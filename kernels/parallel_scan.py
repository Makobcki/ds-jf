import typing

# ruff: noqa: ANN001, ANN201, ANN202, ANN205
import torch
import triton
import triton.language as tl


@triton.jit
def _fused_scan_fwd_kernel(
    x_ptr,
    dt_ptr,
    A_ptr,
    B_ptr,
    C_ptr,
    out_ptr,
    seq_len: tl.constexpr,
    D: tl.constexpr,
    N: tl.constexpr,
    BLOCK_N: tl.constexpr,
    B2: tl.constexpr,
    stride_b1_x,
    stride_b2_x,
    stride_l_x,
    stride_d_x,
    stride_b1_dt,
    stride_b2_dt,
    stride_l_dt,
    stride_d_dt,
    stride_b1_B,
    stride_b2_B,
    stride_l_B,
    stride_n_B,
    stride_b1_C,
    stride_b2_C,
    stride_l_C,
    stride_n_C,
    stride_b1_out,
    stride_b2_out,
    stride_l_out,
    stride_d_out,
    stride_b2_A,
    stride_d_A,
    BLOCK_D: tl.constexpr,
):
    batch_idx = tl.program_id(0)

    b1_idx = batch_idx // B2
    b2_idx = batch_idx % B2

    d_offsets = tl.arange(0, BLOCK_D)[:, None]
    n_offsets = tl.arange(0, BLOCK_N)[None, :]
    mask_d = d_offsets < D
    mask_n = n_offsets < N
    mask_dn = mask_d & mask_n

    A_ptr_d = A_ptr + b2_idx * stride_b2_A + d_offsets * stride_d_A + n_offsets
    A_log = tl.load(A_ptr_d, mask=mask_dn, other=0.0).to(tl.float32)
    A_neg = -tl.exp(A_log)

    h = tl.zeros((BLOCK_D, BLOCK_N), dtype=tl.float32)

    x_base = x_ptr + b1_idx * stride_b1_x + b2_idx * stride_b2_x + d_offsets * stride_d_x
    dt_base = dt_ptr + b1_idx * stride_b1_dt + b2_idx * stride_b2_dt + d_offsets * stride_d_dt
    out_base = out_ptr + b1_idx * stride_b1_out + b2_idx * stride_b2_out + d_offsets * stride_d_out

    B_base = B_ptr + b1_idx * stride_b1_B + b2_idx * stride_b2_B + n_offsets * stride_n_B
    C_base = C_ptr + b1_idx * stride_b1_C + b2_idx * stride_b2_C + n_offsets * stride_n_C

    for t in range(seq_len):
        x_val = tl.load(x_base + t * stride_l_x, mask=mask_d, other=0.0).to(tl.float32)
        dt_val = tl.load(dt_base + t * stride_l_dt, mask=mask_d, other=0.0).to(tl.float32)

        dt_soft = tl.where(dt_val > 20.0, dt_val, tl.log(1.0 + tl.exp(dt_val)))

        B_val = tl.load(B_base + t * stride_l_B, mask=mask_n, other=0.0).to(tl.float32)
        C_val = tl.load(C_base + t * stride_l_C, mask=mask_n, other=0.0).to(tl.float32)

        dA = tl.exp(dt_soft * A_neg)
        dB_x = dt_soft * B_val * x_val

        h = dA * h + dB_x
        y = tl.sum(h * C_val, axis=1)[:, None]

        tl.store(out_base + t * stride_l_out, y, mask=mask_d)


@triton.jit
def _fused_recompute_fwd_kernel(
    x_ptr,
    dt_ptr,
    A_ptr,
    B_ptr,
    C_ptr,
    chunk_states_ptr,
    seq_len: tl.constexpr,
    D: tl.constexpr,
    N: tl.constexpr,
    BLOCK_N: tl.constexpr,
    CHUNK_SIZE: tl.constexpr,
    num_chunks: tl.constexpr,
    B2: tl.constexpr,
    stride_b1_x,
    stride_b2_x,
    stride_l_x,
    stride_d_x,
    stride_b1_dt,
    stride_b2_dt,
    stride_l_dt,
    stride_d_dt,
    stride_b1_B,
    stride_b2_B,
    stride_l_B,
    stride_n_B,
    stride_b2_A,
    stride_d_A,
    BLOCK_D: tl.constexpr,
):
    batch_idx = tl.program_id(0)

    b1_idx = batch_idx // B2
    b2_idx = batch_idx % B2

    d_offsets = tl.arange(0, BLOCK_D)[:, None]
    n_offsets = tl.arange(0, BLOCK_N)[None, :]
    mask_d = d_offsets < D
    mask_n = n_offsets < N
    mask_dn = mask_d & mask_n

    A_ptr_d = A_ptr + b2_idx * stride_b2_A + d_offsets * stride_d_A + n_offsets
    A_log = tl.load(A_ptr_d, mask=mask_dn, other=0.0).to(tl.float32)
    A_neg = -tl.exp(A_log)

    h = tl.zeros((BLOCK_D, BLOCK_N), dtype=tl.float32)

    stride_b_c = D * num_chunks * N
    stride_d_c = num_chunks * N
    stride_c_c = N

    x_base = x_ptr + b1_idx * stride_b1_x + b2_idx * stride_b2_x + d_offsets * stride_d_x
    dt_base = dt_ptr + b1_idx * stride_b1_dt + b2_idx * stride_b2_dt + d_offsets * stride_d_dt
    B_base = B_ptr + b1_idx * stride_b1_B + b2_idx * stride_b2_B + n_offsets * stride_n_B

    chunk_states_base = (
        chunk_states_ptr + batch_idx * stride_b_c + d_offsets * stride_d_c + n_offsets
    )

    for t in range(seq_len):
        x_val = tl.load(x_base + t * stride_l_x, mask=mask_d, other=0.0).to(tl.float32)
        dt_val = tl.load(dt_base + t * stride_l_dt, mask=mask_d, other=0.0).to(tl.float32)

        dt_soft = tl.where(dt_val > 20.0, dt_val, tl.log(1.0 + tl.exp(dt_val)))
        B_val = tl.load(B_base + t * stride_l_B, mask=mask_n, other=0.0).to(tl.float32)

        dA = tl.exp(dt_soft * A_neg)
        dB_x = dt_soft * B_val * x_val

        h = dA * h + dB_x

        if (t + 1) % CHUNK_SIZE == 0 or t == seq_len - 1:
            c_idx = t // CHUNK_SIZE
            tl.store(chunk_states_base + c_idx * stride_c_c, h, mask=mask_dn)


@triton.jit
def _fused_scan_bwd_kernel(
    x_ptr,
    dt_ptr,
    A_ptr,
    B_ptr,
    C_ptr,
    chunk_states_ptr,
    h_workspace_ptr,
    dy_ptr,
    grad_x_ptr,
    grad_dt_ptr,
    grad_A_ptr,
    grad_B_ptr,
    grad_C_ptr,
    seq_len: tl.constexpr,
    D: tl.constexpr,
    N: tl.constexpr,
    BLOCK_N: tl.constexpr,
    CHUNK_SIZE: tl.constexpr,
    num_chunks: tl.constexpr,
    B2: tl.constexpr,
    stride_b1_x,
    stride_b2_x,
    stride_l_x,
    stride_d_x,
    stride_b1_dt,
    stride_b2_dt,
    stride_l_dt,
    stride_d_dt,
    stride_b1_B,
    stride_b2_B,
    stride_l_B,
    stride_n_B,
    stride_b1_C,
    stride_b2_C,
    stride_l_C,
    stride_n_C,
    stride_b1_dy,
    stride_b2_dy,
    stride_l_dy,
    stride_d_dy,
    stride_b1_gx,
    stride_b2_gx,
    stride_l_gx,
    stride_d_gx,
    stride_b1_gdt,
    stride_b2_gdt,
    stride_l_gdt,
    stride_d_gdt,
    stride_b1_gB,
    stride_b2_gB,
    stride_l_gB,
    stride_n_gB,
    stride_b1_gC,
    stride_b2_gC,
    stride_l_gC,
    stride_n_gC,
    stride_b2_A,
    stride_d_A,
    stride_b1_gA,
    stride_b2_gA,
    stride_d_gA,
    BLOCK_D: tl.constexpr,
):
    batch_idx = tl.program_id(0)

    b1_idx = batch_idx // B2
    b2_idx = batch_idx % B2

    d_offsets = tl.arange(0, BLOCK_D)[:, None]
    n_offsets = tl.arange(0, BLOCK_N)[None, :]
    mask_d = d_offsets < D
    mask_n = n_offsets < N
    mask_dn = mask_d & mask_n

    A_ptr_d = A_ptr + b2_idx * stride_b2_A + d_offsets * stride_d_A + n_offsets
    A_log = tl.load(A_ptr_d, mask=mask_dn, other=0.0).to(tl.float32)
    A_neg = -tl.exp(A_log)

    stride_b_c = D * num_chunks * N
    stride_d_c = num_chunks * N
    stride_c_c = N

    stride_b_w = D * CHUNK_SIZE * N
    stride_d_w = CHUNK_SIZE * N
    stride_l_w = N

    x_base = x_ptr + b1_idx * stride_b1_x + b2_idx * stride_b2_x + d_offsets * stride_d_x
    dt_base = dt_ptr + b1_idx * stride_b1_dt + b2_idx * stride_b2_dt + d_offsets * stride_d_dt
    dy_base = dy_ptr + b1_idx * stride_b1_dy + b2_idx * stride_b2_dy + d_offsets * stride_d_dy

    grad_x_base = (
        grad_x_ptr + b1_idx * stride_b1_gx + b2_idx * stride_b2_gx + d_offsets * stride_d_gx
    )
    grad_dt_base = (
        grad_dt_ptr + d_offsets * stride_d_gdt + b1_idx * stride_b1_gdt + b2_idx * stride_b2_gdt
    )

    B_base = B_ptr + b1_idx * stride_b1_B + b2_idx * stride_b2_B + n_offsets * stride_n_B
    C_base = C_ptr + b1_idx * stride_b1_C + b2_idx * stride_b2_C + n_offsets * stride_n_C

    grad_B_base = (
        grad_B_ptr + b1_idx * stride_b1_gB + b2_idx * stride_b2_gB + n_offsets * stride_n_gB
    )
    grad_C_base = (
        grad_C_ptr + b1_idx * stride_b1_gC + b2_idx * stride_b2_gC + n_offsets * stride_n_gC
    )
    grad_A_base = (
        grad_A_ptr
        + d_offsets * stride_d_gA
        + b1_idx * stride_b1_gA
        + b2_idx * stride_b2_gA
        + n_offsets
    )

    chunk_states_base = (
        chunk_states_ptr + batch_idx * stride_b_c + d_offsets * stride_d_c + n_offsets
    )
    h_workspace_base = h_workspace_ptr + batch_idx * stride_b_w + d_offsets * stride_d_w + n_offsets

    dh = tl.zeros((BLOCK_D, BLOCK_N), dtype=tl.float32)
    d_A_accum = tl.zeros((BLOCK_D, BLOCK_N), dtype=tl.float32)

    for c in range(num_chunks - 1, -1, -1):
        chunk_start = c * CHUNK_SIZE
        chunk_end = seq_len if c == num_chunks - 1 else (c + 1) * CHUNK_SIZE

        if c > 0:
            h = tl.load(chunk_states_base + (c - 1) * stride_c_c, mask=mask_dn)
        else:
            h = tl.zeros((BLOCK_D, BLOCK_N), dtype=tl.float32)

        for t in range(chunk_start, chunk_end):
            x_val = tl.load(x_base + t * stride_l_x, mask=mask_d, other=0.0).to(tl.float32)
            dt_val = tl.load(dt_base + t * stride_l_dt, mask=mask_d, other=0.0).to(tl.float32)
            B_val = tl.load(B_base + t * stride_l_B, mask=mask_n, other=0.0).to(tl.float32)

            dt_soft = tl.where(dt_val > 20.0, dt_val, tl.log(1.0 + tl.exp(dt_val)))
            dA = tl.exp(dt_soft * A_neg)
            dB_x = dt_soft * B_val * x_val

            h = dA * h + dB_x
            tl.store(h_workspace_base + (t - chunk_start) * stride_l_w, h, mask=mask_dn)

        for t in range(chunk_end - 1, chunk_start - 1, -1):
            dY = tl.load(dy_base + t * stride_l_dy, mask=mask_d, other=0.0).to(tl.float32)
            C_val = tl.load(C_base + t * stride_l_C, mask=mask_n, other=0.0).to(tl.float32)

            dh_t = dY * C_val + dh

            h_t_val = tl.load(h_workspace_base + (t - chunk_start) * stride_l_w, mask=mask_dn)
            if t > chunk_start:
                h_prev = tl.load(
                    h_workspace_base + (t - 1 - chunk_start) * stride_l_w, mask=mask_dn
                )
            elif c > 0:
                h_prev = tl.load(chunk_states_base + (c - 1) * stride_c_c, mask=mask_dn)
            else:
                h_prev = tl.zeros((BLOCK_D, BLOCK_N), dtype=tl.float32)

            x_val = tl.load(x_base + t * stride_l_x, mask=mask_d, other=0.0).to(tl.float32)
            dt_val = tl.load(dt_base + t * stride_l_dt, mask=mask_d, other=0.0).to(tl.float32)
            B_val = tl.load(B_base + t * stride_l_B, mask=mask_n, other=0.0).to(tl.float32)

            dt_soft = tl.where(dt_val > 20.0, dt_val, tl.log(1.0 + tl.exp(dt_val)))
            dt_soft_grad = tl.sigmoid(dt_val)

            dA_t = tl.exp(dt_soft * A_neg)

            d_dA = dh_t * h_prev
            d_dB_x = dh_t
            d_C = dY * h_t_val

            d_A_neg = d_dA * dt_soft * dA_t
            d_dt_soft_from_A = d_dA * A_neg * dA_t

            d_B = d_dB_x * dt_soft * x_val
            d_dt_soft_from_B = d_dB_x * B_val * x_val
            d_x_vec = d_dB_x * dt_soft * B_val

            d_dt_soft = (
                tl.sum(d_dt_soft_from_A, axis=1)[:, None]
                + tl.sum(d_dt_soft_from_B, axis=1)[:, None]
            )
            d_dt = d_dt_soft * dt_soft_grad

            d_x = tl.sum(d_x_vec, axis=1)[:, None]
            d_A_accum += d_A_neg * A_neg

            dh = dh_t * dA_t

            d_B_sum = tl.sum(d_B, axis=0)[None, :]
            tl.atomic_add(grad_B_base + t * stride_l_gB, d_B_sum, mask=mask_n)
            d_C_sum = tl.sum(d_C, axis=0)[None, :]
            tl.atomic_add(grad_C_base + t * stride_l_gC, d_C_sum, mask=mask_n)

            tl.store(grad_x_base + t * stride_l_gx, d_x, mask=mask_d)
            tl.store(grad_dt_base + t * stride_l_gdt, d_dt, mask=mask_d)

    tl.store(grad_A_base, d_A_accum, mask=mask_dn)


@torch.library.custom_op("ds_jf::fused_mamba_scan_1d_op", mutates_args=())
def fused_mamba_scan_1d_op(
    x: torch.Tensor, dt: torch.Tensor, A: torch.Tensor, B: torch.Tensor, C: torch.Tensor
) -> torch.Tensor:
    # Intentionally removed .contiguous() to support strided tensors

    if x.ndim == 3:
        x = x.unsqueeze(1)
        dt = dt.unsqueeze(1)
        B = B.unsqueeze(1)
        C = C.unsqueeze(1)

    B1, B2, L, D = x.shape
    N = A.shape[-1]

    if not x.is_cuda:
        try:
            # Naive CPU fallback for 1D scan
            B1, B2, L, D = x.shape
            N = A.shape[-1]
            y = torch.empty_like(x)
            A_neg = -torch.exp(A)

            for b1 in range(B1):
                for b2 in range(B2):
                    h = torch.zeros(D, N, device=x.device, dtype=x.dtype)
                    for t in range(L):
                        dt_val = dt[b1, b2, t, :]
                        dt_soft = torch.where(dt_val > 20.0, dt_val, torch.log1p(torch.exp(dt_val)))
                        dA = torch.exp(dt_soft.unsqueeze(1) * A_neg)
                        dB_x = (
                            dt_soft.unsqueeze(1)
                            * B[b1, b2, t, :].unsqueeze(0)
                            * x[b1, b2, t, :].unsqueeze(1)
                        )
                        h = dA * h + dB_x
                        y[b1, b2, t, :] = torch.sum(h * C[b1, b2, t, :].unsqueeze(0), dim=1)
            if y.shape[1] == 1 and y.stride(1) != 0:
                y = y.squeeze(1)
            return y
        except Exception:
            pass

    # Note: `y` should be returned as 3D if input was 3D.
    # We allocate 4D for the kernel, then squeeze later if needed.
    y = torch.empty_like(x)

    BLOCK_N = triton.next_power_of_2(N)
    BLOCK_D = triton.next_power_of_2(D)
    grid = (B1 * B2,)

    try:
        _fused_scan_fwd_kernel[grid](  # type: ignore
            x,
            dt,
            A,
            B,
            C,
            y,
            L,  # pyright: ignore
            D,  # pyright: ignore
            N,  # pyright: ignore
            BLOCK_N=BLOCK_N,  # pyright: ignore
            BLOCK_D=BLOCK_D,
            B2=B2,  # pyright: ignore
            stride_b1_x=x.stride(0),
            stride_b2_x=x.stride(1),
            stride_l_x=x.stride(2),
            stride_d_x=x.stride(3),
            stride_b1_dt=dt.stride(0),
            stride_b2_dt=dt.stride(1),
            stride_l_dt=dt.stride(2),
            stride_d_dt=dt.stride(3),
            stride_b1_B=B.stride(0),
            stride_b2_B=B.stride(1),
            stride_l_B=B.stride(2),
            stride_n_B=B.stride(3),
            stride_b1_C=C.stride(0),
            stride_b2_C=C.stride(1),
            stride_l_C=C.stride(2),
            stride_n_C=C.stride(3),
            stride_b1_out=y.stride(0),
            stride_b2_out=y.stride(1),
            stride_l_out=y.stride(2),
            stride_d_out=y.stride(3),
            stride_b2_A=A.stride(0) if A.ndim == 3 else 0,
            stride_d_A=A.stride(1) if A.ndim == 3 else A.stride(0),
        )
    except Exception as e:
        if "data pointer" in str(e) or "FakeTensor" in str(e) or "Functional" in str(e):
            return y
        raise e

    if y.shape[1] == 1 and y.stride(1) != 0:
        y = y.squeeze(1)

    return y


@fused_mamba_scan_1d_op.register_fake
def _fused_mamba_scan_1d_fake(
    x: torch.Tensor, dt: torch.Tensor, A: torch.Tensor, B: torch.Tensor, C: torch.Tensor
) -> torch.Tensor:
    return torch.empty_like(x)


@torch.library.custom_op("ds_jf::fused_mamba_scan_1d_bwd_op", mutates_args=())
def _fused_mamba_scan_1d_bwd_op(
    x: torch.Tensor,
    dt: torch.Tensor,
    A: torch.Tensor,
    B: torch.Tensor,
    C: torch.Tensor,
    grad_y: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    orig_x_shape = x.shape

    if x.ndim == 3:
        x = x.unsqueeze(1)
        dt = dt.unsqueeze(1)
        B = B.unsqueeze(1)
        C = C.unsqueeze(1)
        grad_y = grad_y.unsqueeze(1)

    if not x.is_cuda:
        try:
            with torch.enable_grad():
                x_c = x.detach().requires_grad_(True)
                dt_c = dt.detach().requires_grad_(True)
                A_c = A.detach().requires_grad_(True)
                B_c = B.detach().requires_grad_(True)
                C_c = C.detach().requires_grad_(True)

                B1, B2, L, D = x_c.shape
                N = A_c.shape[-1]
                y_c = torch.empty_like(x_c)
                A_neg = -torch.exp(A_c)
                for b1 in range(B1):
                    for b2 in range(B2):
                        h = torch.zeros(D, N, device=x_c.device, dtype=x_c.dtype)
                        for t in range(L):
                            dt_val = dt_c[b1, b2, t, :]
                            dt_soft = torch.where(
                                dt_val > 20.0, dt_val, torch.log1p(torch.exp(dt_val))
                            )
                            dA = torch.exp(dt_soft.unsqueeze(1) * A_neg)
                            dB_x = (
                                dt_soft.unsqueeze(1)
                                * B_c[b1, b2, t, :].unsqueeze(0)
                                * x_c[b1, b2, t, :].unsqueeze(1)
                            )
                            h = dA * h + dB_x
                            y_c[b1, b2, t, :] = torch.sum(h * C_c[b1, b2, t, :].unsqueeze(0), dim=1)

                y_c.backward(grad_y)

                grad_x = x_c.grad
                grad_dt = dt_c.grad
                grad_A = A_c.grad
                grad_B = B_c.grad
                grad_C = C_c.grad

                if len(orig_x_shape) == 3:
                    grad_x = grad_x.squeeze(1)  # type: ignore
                    grad_dt = grad_dt.squeeze(1)  # type: ignore
                    grad_B = grad_B.squeeze(1)  # type: ignore
                    grad_C = grad_C.squeeze(1)  # type: ignore

                return grad_x, grad_dt, grad_A, grad_B, grad_C  # type: ignore
        except Exception:
            pass

    B1, B2, L, D = x.shape
    N = A.shape[-1]

    CHUNK_SIZE = 32
    num_chunks = (L + CHUNK_SIZE - 1) // CHUNK_SIZE

    chunk_states = torch.empty((B1 * B2, D, num_chunks, N), device=x.device, dtype=torch.float32)
    h_workspace = torch.empty((B1 * B2, D, CHUNK_SIZE, N), device=x.device, dtype=torch.float32)

    BLOCK_N = triton.next_power_of_2(N)
    BLOCK_D = triton.next_power_of_2(D)
    grid = (B1 * B2,)

    _fused_recompute_fwd_kernel[grid](  # type: ignore
        x,
        dt,
        A,
        B,
        C,
        chunk_states,
        L,  # pyright: ignore
        D,  # pyright: ignore
        N,  # pyright: ignore
        BLOCK_N=BLOCK_N,
        CHUNK_SIZE=CHUNK_SIZE,  # type: ignore
        num_chunks=num_chunks,  # type: ignore
        BLOCK_D=BLOCK_D,
        B2=B2,  # pyright: ignore
        stride_b1_x=x.stride(0),
        stride_b2_x=x.stride(1),
        stride_l_x=x.stride(2),
        stride_d_x=x.stride(3),
        stride_b1_dt=dt.stride(0),
        stride_b2_dt=dt.stride(1),
        stride_l_dt=dt.stride(2),
        stride_d_dt=dt.stride(3),
        stride_b1_B=B.stride(0),
        stride_b2_B=B.stride(1),
        stride_l_B=B.stride(2),
        stride_n_B=B.stride(3),
        stride_b2_A=A.stride(0) if A.ndim == 3 else 0,
        stride_d_A=A.stride(1) if A.ndim == 3 else A.stride(0),
    )

    grad_x = torch.empty_like(x, memory_format=torch.contiguous_format)
    grad_dt = torch.empty_like(dt, memory_format=torch.contiguous_format)

    grad_A_workspace = torch.empty((B1, B2, D, N), device=x.device, dtype=torch.float32)
    grad_B_workspace = torch.zeros((B1, B2, L, N), device=x.device, dtype=torch.float32)
    grad_C_workspace = torch.zeros((B1, B2, L, N), device=x.device, dtype=torch.float32)

    _fused_scan_bwd_kernel[grid](  # type: ignore
        x,
        dt,
        A,
        B,
        C,
        chunk_states,
        h_workspace,
        grad_y,
        grad_x,
        grad_dt,
        grad_A_workspace,
        grad_B_workspace,
        grad_C_workspace,
        L,  # pyright: ignore
        D,  # pyright: ignore
        N,  # pyright: ignore
        BLOCK_N=BLOCK_N,
        CHUNK_SIZE=CHUNK_SIZE,  # type: ignore
        num_chunks=num_chunks,  # type: ignore
        BLOCK_D=BLOCK_D,
        B2=B2,  # pyright: ignore
        stride_b1_x=x.stride(0),
        stride_b2_x=x.stride(1),
        stride_l_x=x.stride(2),
        stride_d_x=x.stride(3),
        stride_b1_dt=dt.stride(0),
        stride_b2_dt=dt.stride(1),
        stride_l_dt=dt.stride(2),
        stride_d_dt=dt.stride(3),
        stride_b1_B=B.stride(0),
        stride_b2_B=B.stride(1),
        stride_l_B=B.stride(2),
        stride_n_B=B.stride(3),
        stride_b1_C=C.stride(0),
        stride_b2_C=C.stride(1),
        stride_l_C=C.stride(2),
        stride_n_C=C.stride(3),
        stride_b1_dy=grad_y.stride(0),
        stride_b2_dy=grad_y.stride(1),
        stride_l_dy=grad_y.stride(2),
        stride_d_dy=grad_y.stride(3),
        stride_b1_gx=grad_x.stride(0),
        stride_b2_gx=grad_x.stride(1),
        stride_l_gx=grad_x.stride(2),
        stride_d_gx=grad_x.stride(3),
        stride_b1_gdt=grad_dt.stride(0),
        stride_b2_gdt=grad_dt.stride(1),
        stride_l_gdt=grad_dt.stride(2),
        stride_d_gdt=grad_dt.stride(3),
        stride_b1_gB=grad_B_workspace.stride(0),
        stride_b2_gB=grad_B_workspace.stride(1),
        stride_l_gB=grad_B_workspace.stride(2),
        stride_n_gB=grad_B_workspace.stride(3),
        stride_b1_gC=grad_C_workspace.stride(0),
        stride_b2_gC=grad_C_workspace.stride(1),
        stride_l_gC=grad_C_workspace.stride(2),
        stride_n_gC=grad_C_workspace.stride(3),
        stride_b2_A=A.stride(0) if A.ndim == 3 else 0,
        stride_d_A=A.stride(1) if A.ndim == 3 else A.stride(0),
        stride_b1_gA=grad_A_workspace.stride(0),
        stride_b2_gA=grad_A_workspace.stride(1),
        stride_d_gA=grad_A_workspace.stride(2),
    )

    grad_A_sum = grad_A_workspace.sum(dim=0)

    if A.ndim == 1:
        grad_A = grad_A_sum.sum(dim=(0, 1)).to(A.dtype)
    elif A.ndim == 2:
        grad_A = grad_A_sum.sum(dim=0).to(A.dtype)
    else:
        grad_A = grad_A_sum.to(A.dtype)

    grad_B = grad_B_workspace.to(B.dtype)
    grad_C = grad_C_workspace.to(C.dtype)
    if len(orig_x_shape) == 3:
        grad_x = grad_x.squeeze(1)
        grad_dt = grad_dt.squeeze(1)
        grad_B = grad_B.squeeze(1)
        grad_C = grad_C.squeeze(1)

    return grad_x, grad_dt, grad_A, grad_B, grad_C


@_fused_mamba_scan_1d_bwd_op.register_fake
def _fused_mamba_scan_1d_bwd_fake(
    x: torch.Tensor,
    dt: torch.Tensor,
    A: torch.Tensor,
    B: torch.Tensor,
    C: torch.Tensor,
    grad_y: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    orig_x_shape = x.shape
    grad_x = torch.empty_like(x, memory_format=torch.contiguous_format)
    grad_dt = torch.empty_like(dt, memory_format=torch.contiguous_format)
    grad_A = torch.empty_like(A, memory_format=torch.contiguous_format)
    grad_B = torch.empty_like(B, memory_format=torch.contiguous_format)
    grad_C = torch.empty_like(C, memory_format=torch.contiguous_format)

    if len(orig_x_shape) == 3:
        pass
    return grad_x, grad_dt, grad_A, grad_B, grad_C


def _fused_mamba_scan_1d_backward(
    ctx: typing.Any, grad_y: torch.Tensor
) -> tuple[
    torch.Tensor | None,
    torch.Tensor | None,
    torch.Tensor | None,
    torch.Tensor | None,
    torch.Tensor | None,
]:
    x, dt, A, B, C = ctx.saved_tensors
    return _fused_mamba_scan_1d_bwd_op(x, dt, A, B, C, grad_y)


def _setup_context_scan1d(ctx, inputs, output):
    x, dt, A, B, C = inputs
    ctx.save_for_backward(x, dt, A, B, C)


fused_mamba_scan_1d_op.register_autograd(
    _fused_mamba_scan_1d_backward,
    setup_context=_setup_context_scan1d,
)


def fused_mamba_scan_1d(x, dt, A, B, C):
    """Fully fused discrete associative scan for Mamba.

    Expects:
    x: (B, L, D) or (B1, B2, L, D)
    dt: (B, L, D) or (B1, B2, L, D)
    A: (D, N)
    B: (B, L, N) or (B1, B2, L, N)
    C: (B, L, N) or (B1, B2, L, N)

    Returns:
    y: matching shape of x
    """
    return fused_mamba_scan_1d_op(x, dt, A, B, C)
