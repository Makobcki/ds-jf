from models.modules.ssm_mixer import Mamba2DMixer

m_v1 = Mamba2DMixer(dim=512, state_dim=16, ssm_version="v1")
m_ssd = Mamba2DMixer(dim=512, state_dim=16, ssm_version="ssd")

print(f"v1 params: {sum(p.numel() for p in m_v1.parameters()) / 1e6:.2f}M")
print(f"ssd params: {sum(p.numel() for p in m_ssd.parameters()) / 1e6:.2f}M")
