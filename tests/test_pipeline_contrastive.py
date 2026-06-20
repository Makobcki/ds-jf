from models.pipeline import DSJFPipeline


def test_pipeline_uses_contrastive_loss_module():
    pipeline = DSJFPipeline.from_config("configs/test_model_config.yaml")

    assert hasattr(pipeline, "contrastive_loss_module"), (
        "Pipeline should have contrastive_loss_module instantiated"
    )
