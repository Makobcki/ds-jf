import pytest
import yaml
from models.pipeline import DSJFPipeline

def test_pipeline_sigma_min_config():
    model_cfg = {
        "model": {
            "name": "test",
            "dimension": 128,
            "num_layers": 1,
            "block_size": 1,
            "attention": {"num_heads": 2, "head_dim": 64, "linear_attention": False, "compression_ratio": 1},
            "ssm_mixer": {"state_dim": 64, "d_conv": 4, "expand": 2, "scan_directions": 4},
            "routing": {"num_routes": 2, "gumbel_temperature": 1.0, "sparsity_factor": 1.0},
            "quantization": {
                "weight_precision": "BF16",
                "activation_precision": "BF16",
                "kv_cache_precision": "BF16",
                "whitelist_layers": [],
            }
        }
    }
    train_cfg = {
        "training": {
            "flow_matching": {
                "sigma_min": 1.0e-4,
                "time_sampling": "uniform"
            }
        }
    }
    
    # We use _model_cfg and _train_cfg to avoid file reads
    pipeline = DSJFPipeline.from_config(
        model_config_path=None, 
        training_config_path=None, 
        _model_cfg=model_cfg, 
        _train_cfg=train_cfg
    )
    
    assert pipeline.cfm.sigma_min == 1.0e-4
