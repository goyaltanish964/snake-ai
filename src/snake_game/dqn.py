import torch
import torch.nn as nn


class DQN(nn.Module):
    def __init__(self, input_size=9, hidden_size=256, output_size=3):
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(input_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, output_size),
        )

    def forward(self, state):
        return self.network(state)


def get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def create_networks(device=None):
    if device is None:
        device = get_device()

    policy_net = DQN().to(device)
    target_net = DQN().to(device)

    target_net.load_state_dict(policy_net.state_dict())

    target_net.eval()

    for param in target_net.parameters():
        param.requires_grad = False

    return policy_net, target_net
