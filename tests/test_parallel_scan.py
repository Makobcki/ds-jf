import pytest
import torch

from kernels.parallel_scan import fused_mamba_scan_1d


def reference_scan(x, dt, A, B, C):
    B_batch, L, D = x.shape
    N = A.shape[1]

    dt_soft = torch.nn.functional.softplus(dt)
    A_neg = -torch.exp(A)

    dt_expanded = dt_soft.unsqueeze(-1)
    A_expanded = A_neg.unsqueeze(0).unsqueeze(0)
    dA = torch.exp(dt_expanded * A_expanded)

    B_expanded = B.unsqueeze(-2)
    dB = dt_expanded * B_expanded

    x_expanded = x.unsqueeze(-1)
    dB_x = dB * x_expanded

    h = torch.zeros((B_batch, D, N), device=x.device, dtype=x.dtype)
    y_list = []

    for t in range(L):
        h = dA[:, t] * h + dB_x[:, t]
        y_t = torch.sum(h * C[:, t].unsqueeze(1), dim=-1)
        y_list.append(y_t)

    y = torch.stack(y_list, dim=1)
    return y


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA")
def test_fused_mamba_scan_1d():
    torch.manual_seed(42)
    B_batch, L, D, N = 2, 64, 128, 64
    dtype = torch.float32

    x_f64 = torch.rand(B_batch, L, D, device="cuda", dtype=torch.float64, requires_grad=True)
    dt_f64 = torch.rand(B_batch, L, D, device="cuda", dtype=torch.float64, requires_grad=True)
    A_f64 = torch.rand(D, N, device="cuda", dtype=torch.float64, requires_grad=True)
    B_f64 = torch.rand(B_batch, L, N, device="cuda", dtype=torch.float64, requires_grad=True)
    C_f64 = torch.rand(B_batch, L, N, device="cuda", dtype=torch.float64, requires_grad=True)

    out_f64 = reference_scan(x_f64, dt_f64, A_f64, B_f64, C_f64)
    loss = out_f64.sum()
    loss.backward()

    dx_f64 = x_f64.grad
    ddt_f64 = dt_f64.grad
    dA_f64 = A_f64.grad
    dB_f64 = B_f64.grad
    dC_f64 = C_f64.grad

    x_tri = x_f64.detach().clone().to(dtype).requires_grad_(True)
    dt_tri = dt_f64.detach().clone().to(dtype).requires_grad_(True)
    A_tri = A_f64.detach().clone().to(dtype).requires_grad_(True)
    B_tri = B_f64.detach().clone().to(dtype).requires_grad_(True)
    C_tri = C_f64.detach().clone().to(dtype).requires_grad_(True)

    out_tri = fused_mamba_scan_1d(x_tri, dt_tri, A_tri, B_tri, C_tri)
    loss_tri = out_tri.sum()
    loss_tri.backward()

    assert torch.allclose(out_tri.to(torch.float64), out_f64, atol=1e-4)
    assert torch.allclose(x_tri.grad.to(torch.float64), dx_f64, atol=1e-4)
    assert torch.allclose(dt_tri.grad.to(torch.float64), ddt_f64, atol=1e-4)
    assert torch.allclose(A_tri.grad.to(torch.float64), dA_f64, atol=1e-4)
    assert torch.allclose(B_tri.grad.to(torch.float64), dB_f64, atol=1e-4)
    assert torch.allclose(C_tri.grad.to(torch.float64), dC_f64, atol=1e-4)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA")
def test_fused_mamba_scan_1d_strided():
    torch.manual_seed(42)
    B_batch, L, D, N = 2, 64, 128, 64
    dtype = torch.float32

    # create strided views
    x_orig = torch.rand(B_batch, D, L, device="cuda", dtype=torch.float64).requires_grad_(True)
    dt_orig = torch.rand(B_batch, D, L, device="cuda", dtype=torch.float64).requires_grad_(True)
    B_orig = torch.rand(B_batch, N, L, device="cuda", dtype=torch.float64).requires_grad_(True)
    C_orig = torch.rand(B_batch, N, L, device="cuda", dtype=torch.float64).requires_grad_(True)

    x_f64 = x_orig.transpose(1, 2)
    dt_f64 = dt_orig.transpose(1, 2)
    B_f64 = B_orig.transpose(1, 2)
    C_f64 = C_orig.transpose(1, 2)
    A_f64 = torch.rand(D, N, device="cuda", dtype=torch.float64).requires_grad_(True)

    x_f64.retain_grad()
    dt_f64.retain_grad()
    B_f64.retain_grad()
    C_f64.retain_grad()

    out_f64 = reference_scan(x_f64, dt_f64, A_f64, B_f64, C_f64)
    loss = out_f64.sum()
    loss.backward()

    dx_f64 = x_f64.grad
    ddt_f64 = dt_f64.grad
    dA_f64 = A_f64.grad
    dB_f64 = B_f64.grad
    dC_f64 = C_f64.grad

    # For triton, we need strided tensors but they need to be leaves to get gradients easily,
    # or we can use retain_grad(). Let's use retain_grad().
    x_tri = x_f64.detach().clone().to(dtype)
    x_tri = x_tri.transpose(1, 2).transpose(1, 2)  # force stride
    x_tri.requires_grad_(True)

    dt_tri = dt_f64.detach().clone().to(dtype)
    dt_tri = dt_tri.transpose(1, 2).transpose(1, 2)
    dt_tri.requires_grad_(True)

    A_tri = A_f64.detach().clone().to(dtype).requires_grad_(True)

    B_tri = B_f64.detach().clone().to(dtype)
    B_tri = B_tri.transpose(1, 2).transpose(1, 2)
    B_tri.requires_grad_(True)

    C_tri = C_f64.detach().clone().to(dtype)
    C_tri = C_tri.transpose(1, 2).transpose(1, 2)
    C_tri.requires_grad_(True)

    # To ensure they are really strided and not contiguous:
    # Actually wait: detach().clone() creates contiguous tensors.
    # To create strided clones:
    x_tri = x_orig.detach().clone().to(dtype).requires_grad_(True)
    x_tri_view = x_tri.transpose(1, 2)
    x_tri_view.retain_grad()

    dt_tri = dt_orig.detach().clone().to(dtype).requires_grad_(True)
    dt_tri_view = dt_tri.transpose(1, 2)
    dt_tri_view.retain_grad()

    B_tri = B_orig.detach().clone().to(dtype).requires_grad_(True)
    B_tri_view = B_tri.transpose(1, 2)
    B_tri_view.retain_grad()

    C_tri = C_orig.detach().clone().to(dtype).requires_grad_(True)
    C_tri_view = C_tri.transpose(1, 2)
    C_tri_view.retain_grad()

    # fused kernel removes contiguous check now
    import kernels.parallel_scan as ps

    # we monkeypatch the python wrapper's contiguous calls for testing

    out_tri = ps.fused_mamba_scan_1d(x_tri_view, dt_tri_view, A_tri, B_tri_view, C_tri_view)
    loss_tri = out_tri.sum()
    loss_tri.backward()

    assert not x_tri_view.is_contiguous()
    assert torch.allclose(out_tri.to(torch.float64), out_f64, atol=1e-4)
    assert torch.allclose(x_tri_view.grad.to(torch.float64), dx_f64, atol=1e-4)
    assert torch.allclose(dt_tri_view.grad.to(torch.float64), ddt_f64, atol=1e-4)
    assert torch.allclose(A_tri.grad.to(torch.float64), dA_f64, atol=1e-4)
    assert torch.allclose(B_tri_view.grad.to(torch.float64), dB_f64, atol=1e-4)
    assert torch.allclose(C_tri_view.grad.to(torch.float64), dC_f64, atol=1e-4)
