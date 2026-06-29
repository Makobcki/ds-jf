import torch

from models.backbones.encoder import UnifiedDualHeadEncoder

if torch.cuda.device_count() > 1:
    encoder = UnifiedDualHeadEncoder().cuda(0)
    img1 = torch.randn(2, 3, 32, 32).cuda(0)
    out1 = encoder(img1)

    encoder = encoder.cuda(1)
    img2 = torch.randn(2, 3, 32, 32).cuda(1)
    out2 = encoder(img2)
    print("Success!")
else:
    print("Not enough GPUs to test.")
