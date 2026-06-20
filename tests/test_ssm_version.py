from models.backbones.jamba_2d import Jamba2DBlock


def test_jamba_2d_block_uses_ssd():
    block = Jamba2DBlock(dim=128, num_heads=4, head_dim=32, state_dim=16, block_size=16)
    assert block.ssm_mixer.ssm_version == "ssd", "SSM Mixer must use ssd version"
