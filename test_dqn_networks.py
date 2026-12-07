import torch

from src.snake_game.dqn import create_networks, get_device

device = get_device()

policy_net, target_net = create_networks(device)

print("Device:", device)
print("Policy Network:", policy_net)
print("Target Network:", target_net)

sample_state = torch.rand(1, 9, device=device)

policy_output = policy_net(sample_state)

with torch.no_grad():
    target_output = target_net(sample_state)

print("Policy output:", policy_output)
print("Target output:", target_output)

print(
    "Weights identical:",
    all(
        torch.equal(p, t)
        for p, t in zip(policy_net.parameters(), target_net.parameters())
    ),
)

print(
    "Target gradients disabled:",
    all(not p.requires_grad for p in target_net.parameters()),
)
