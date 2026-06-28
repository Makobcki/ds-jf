import time

import torch

from kernels.fused_rope_attention import fused_rope_attention_fallback, fused_rope_attention_op

B, H, N, D = 4, 16, 1024, 64
q = torch.randn(B, H, N, D, device="cuda", dtype=torch.float16)
k = torch.randn(B, H, N, D, device="cuda", dtype=torch.float16)
v = torch.randn(B, H, N, D, device="cuda", dtype=torch.float16)
freqs_cos = torch.randn(B, N, D, device="cuda", dtype=torch.float16)
freqs_sin = torch.randn(B, N, D, device="cuda", dtype=torch.float16)

# warmup
for _ in range(5):
    fused_rope_attention_op(q, k, v, freqs_cos, freqs_sin)
    fused_rope_attention_fallback(q, k, v, freqs_cos, freqs_sin)
torch.cuda.synchronize()

t0 = time.time()
for _ in range(100):
    fused_rope_attention_op(q, k, v, freqs_cos, freqs_sin)
torch.cuda.synchronize()
print("fused_rope_attention_op:", time.time() - t0)

t0 = time.time()
for _ in range(100):
    fused_rope_attention_fallback(q, k, v, freqs_cos, freqs_sin)
torch.cuda.synchronize()
print("fused_rope_attention_fallback:", time.time() - t0)
