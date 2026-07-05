import torch
import pytest
from kernels.fused_adaln import fused_adaln

def native_adaln(x, scale, shift, eps=1e-5):
    norm = torch.nn.functional.layer_norm(x, (x.shape[-1],), eps=eps)
    return norm * (1 + scale) + shift

@pytest.mark.parametrize("B, N, D", [(2, 64, 512), (4, 1024, 64)])
def test_fused_adaln_equivalence(B, N, D):
    torch.manual_seed(0)
    device = "cuda"
    dtype = torch.bfloat16
    
    x = torch.randn(B, N, D, device=device, dtype=dtype, requires_grad=True)
    scale = torch.randn(B, N, D, device=device, dtype=dtype, requires_grad=True)
    shift = torch.randn(B, N, D, device=device, dtype=dtype, requires_grad=True)
    
    # Native
    x_n = x.clone().detach().requires_grad_(True)
    scale_n = scale.clone().detach().requires_grad_(True)
    shift_n = shift.clone().detach().requires_grad_(True)
    
    y_native = native_adaln(x_n, scale_n, shift_n)
    y_native.sum().backward()
    
    # Triton
    y_triton = fused_adaln(x, scale, shift)
    y_triton.sum().backward()
    
    torch.testing.assert_close(y_triton, y_native, rtol=1e-2, atol=0.1)
    torch.testing.assert_close(x.grad, x_n.grad, rtol=1e-2, atol=0.1)
    torch.testing.assert_close(scale.grad, scale_n.grad, rtol=1e-2, atol=0.1)
    torch.testing.assert_close(shift.grad, shift_n.grad, rtol=1e-2, atol=0.1)
