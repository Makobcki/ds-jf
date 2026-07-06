import torch
import pytest
from models.pipeline import DSJFPipeline
from models.backbones.encoder import UnifiedDualHeadEncoder
from models.backbones.jamba_2d import DualSpaceJambaFlow, Jamba2DBackbone
from models.backbones.decoder import LatentDecoder

def test_pipeline_sem_align_loss_shapes():
    encoder = UnifiedDualHeadEncoder(spatial_dim=16, semantic_dim=256)
    backbone = DualSpaceJambaFlow(backbone=Jamba2DBackbone(dim=128, num_layers=1, block_size=16), latent_channels=16)
    decoder = LatentDecoder(spatial_dim=16)
    
    pipeline = DSJFPipeline(encoder, backbone, decoder, latent_size=16)
    
    images = torch.randn(2, 3, 64, 64)
    # Different shape to trigger the projection (semantic is 256, text is 1024)
    text_embeddings = torch.randn(2, 77, 1024)
    
    # Needs to run without crashing and NOT use zero-padding
    loss_dict = pipeline.compute_loss(images, text_embeddings)
    assert "semantic_loss" in loss_dict
    
    # We expect `sem_align_proj` to exist
    assert hasattr(pipeline, "sem_align_proj"), "Pipeline must have a sem_align_proj linear layer"
