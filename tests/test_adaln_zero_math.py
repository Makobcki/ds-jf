import torch
import torch.nn.functional as F

from models.backbones.jamba_2d import Jamba2DBlock, SpatialAdaLNZero, fused_adaln_proj


def test_spatial_adaln_zero_initialization():
    dim = 64
    B, N = 2, 10
    model = SpatialAdaLNZero(dim)

    coords = torch.randn(B, N, 2)
    cond_emb = torch.randn(B, dim)

    out = model(coords, cond_emb)

    # Check that all 9 chunks are strictly zero at initialization
    for i, chunk in enumerate(out):
        assert torch.allclose(chunk, torch.zeros_like(chunk)), f"Chunk {i} is not zero initialized"


def test_fused_adaln_proj_math_equivalence():
    dim = 64
    out_dim = 128
    B, N = 2, 10

    x = torch.randn(B, N, dim)
    coords = torch.randn(B, N, 2)
    cond_emb = torch.randn(B, dim)

    mod_proj = torch.nn.Sequential(
        torch.nn.Linear(2, dim), torch.nn.SiLU(), torch.nn.Linear(dim, 9 * dim)
    )
    cond_proj = torch.nn.Sequential(torch.nn.SiLU(), torch.nn.Linear(dim, 9 * dim))

    # We do NOT zero-initialize here to test the math under non-zero conditions
    with torch.no_grad():
        mod_proj[-1].weight.normal_()
        mod_proj[-1].bias.normal_()
        cond_proj[-1].weight.normal_()
        cond_proj[-1].bias.normal_()

    weight = torch.randn(out_dim, dim)
    bias = torch.randn(out_dim)

    # 1. Run the fused function
    qkv, chunks = fused_adaln_proj(x, coords, cond_emb, mod_proj, cond_proj, weight, bias)
    _scale_a, _shift_a = chunks[0], chunks[1]

    # 2. Run the manual reference implementation
    params = mod_proj(coords) + cond_proj(cond_emb).unsqueeze(1)
    ref_scale_a, ref_shift_a = params.chunk(9, dim=-1)[0], params.chunk(9, dim=-1)[1]

    x_norm = F.layer_norm(x, (dim,))
    x_mod = x_norm * (1 + ref_scale_a) + ref_shift_a
    ref_qkv = F.linear(x_mod, weight, bias)

    diff = (qkv - ref_qkv).abs().max().item()
    print(f"Max diff: {diff}")
    assert torch.allclose(qkv, ref_qkv, atol=1e-4), f"Output diverges. Max diff: {diff}"


def test_jamba_block_identity_at_init():
    dim = 64
    B, N = 2, 256
    block = Jamba2DBlock(dim, num_heads=2, head_dim=32, state_dim=16, block_size=16)

    x = torch.randn(B, N, dim)
    coords = torch.randn(B, N, 2)
    cond_emb = torch.randn(B, dim)

    out = block(x, coords=coords, cond_emb=cond_emb)

    diff = (out - x).abs().max().item()
    print(f"Max diff for block: {diff}")
    assert torch.allclose(out, x, atol=1e-6), (
        f"Block does not act as identity function at initialization. Max diff: {diff}"
    )
