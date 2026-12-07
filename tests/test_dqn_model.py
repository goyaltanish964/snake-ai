import torch

from src.snake_game.dqn import DQN, get_device

device = get_device()

model = DQN().to(device)

sample_state = torch.rand(1, 9).to(device)

output = model(sample_state)

print("Device:", device)
print("Input shape:", sample_state.shape)
print("Output shape:", output.shape)
print("Q-values:", output)
print("GPU:", torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU")
