import torch

from models.pipeline import DSJFPipeline


def test_pipeline_cfg_uses_zeros(monkeypatch):
    pipeline = DSJFPipeline.from_config("configs/test_model_config.yaml")

    intercepted_uncond = []

    # Mock backbone to intercept uncond_embeddings
    def mock_backbone_forward(z_double, t, cond_double, **kwargs):
        # cond_double is [cond, uncond]
        b = cond_double.shape[0] // 2
        uncond = cond_double[b:]
        intercepted_uncond.append(uncond)
        return torch.randn_like(z_double)

    monkeypatch.setattr(pipeline.backbone, "forward", mock_backbone_forward)

    text_embeddings = torch.randn(1, 77, 1024)
    pipeline.generate(text_embeddings=text_embeddings, cfg_scale=2.0, num_steps=1)

    assert len(intercepted_uncond) > 0
    uncond = intercepted_uncond[0]
    assert torch.all(uncond == 0.0), "Unconditional embeddings for CFG must be purely zeros"
