import yaml

from models.backbones.jamba_2d import DualSpaceJambaFlow, Jamba2DBackbone

# load the config manually
with open("configs/model_config.yaml") as f:
    cfg = yaml.safe_load(f)["model"]

backbone = Jamba2DBackbone(
    dim=cfg["dimension"],
    num_layers=cfg["num_layers"],
    num_heads=cfg["attention"]["num_heads"],
    head_dim=cfg["attention"]["head_dim"],
    state_dim=cfg["ssm_mixer"]["state_dim"],
    block_size=cfg["block_size"],
    scan_directions=cfg["ssm_mixer"]["scan_directions"],
)

model = DualSpaceJambaFlow(backbone)
total_params = sum(p.numel() for p in model.parameters())
print(f"Total parameters: {total_params / 1e6:.2f}M")
