import torch
from torch.optim.lr_scheduler import LambdaLR


def get_lr_scheduler(optimizer, num_warmup_steps, num_training_steps):
    def lr_lambda(current_step: int) -> float:
        if current_step < num_warmup_steps:
            return float(current_step + 1) / float(max(1, num_warmup_steps))
        progress = min(
            1.0,
            float(current_step - num_warmup_steps)
            / float(max(1, num_training_steps - num_warmup_steps)),
        )
        import math

        return max(0.0, 0.5 * (1.0 + math.cos(math.pi * progress)))

    return LambdaLR(optimizer, lr_lambda)


model = torch.nn.Linear(10, 10)
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
scheduler = get_lr_scheduler(optimizer, 10, 100)

for _ in range(50):
    optimizer.step()
    scheduler.step()

print("LR at step 50:", scheduler.get_last_lr())
state_dict = scheduler.state_dict()

# Simulate resume
model2 = torch.nn.Linear(10, 10)
optimizer2 = torch.optim.AdamW(model2.parameters(), lr=1e-3)
scheduler2 = get_lr_scheduler(optimizer2, 10, 100)
scheduler2.load_state_dict(state_dict)

print("LR after resume:", scheduler2.get_last_lr())

optimizer2.step()
scheduler2.step()
print("LR after step:", scheduler2.get_last_lr())
