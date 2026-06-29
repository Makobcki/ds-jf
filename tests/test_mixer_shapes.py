from models.modules.ssm_mixer import Mamba2DMixer

m_v1 = Mamba2DMixer(dim=512, state_dim=16, ssm_version="v1")
print("v1:")
for name, p in m_v1.named_parameters():
    print(f"  {name}: {p.shape} = {p.numel()}")

m_ssd = Mamba2DMixer(dim=512, state_dim=16, ssm_version="ssd")
print("\nssd:")
for name, p in m_ssd.named_parameters():
    print(f"  {name}: {p.shape} = {p.numel()}")
