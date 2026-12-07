import random

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from .dqn import DQN, get_device


class DQNAgent:
    def __init__(
        self,
        state_size=9,
        action_size=3,
        learning_rate=0.001,
        gamma=0.99,
        epsilon=1.0,
        epsilon_min=0.01,
        epsilon_decay=0.995,
        batch_size=64,
        target_update_frequency=1000,
    ):

        self.state_size = state_size
        self.action_size = action_size

        self.gamma = gamma

        self.epsilon = epsilon
        self.epsilon_min = epsilon_min
        self.epsilon_decay = epsilon_decay

        self.batch_size = batch_size
        self.target_update_frequency = target_update_frequency

        self.device = get_device()

        self.policy_net = DQN(input_size=state_size, output_size=action_size).to(
            self.device
        )

        self.target_net = DQN(input_size=state_size, output_size=action_size).to(
            self.device
        )

        self.target_net.load_state_dict(self.policy_net.state_dict())

        self.target_net.eval()

        for param in self.target_net.parameters():
            param.requires_grad = False

        self.optimizer = optim.Adam(self.policy_net.parameters(), lr=learning_rate)

        self.loss_function = nn.SmoothL1Loss()

        self.training_steps = 0

    def select_action(self, state):

        if random.random() < self.epsilon:
            return random.randrange(self.action_size)

        state_tensor = torch.tensor(
            state, dtype=torch.float32, device=self.device
        ).unsqueeze(0)

        with torch.no_grad():
            q_values = self.policy_net(state_tensor)

        return q_values.argmax(dim=1).item()

    def train_step(self, replay_buffer):

        if len(replay_buffer) < self.batch_size:
            return None

        batch = replay_buffer.sample(self.batch_size)

        states, actions, rewards, next_states, dones = zip(*batch)

        states = torch.tensor(np.array(states), dtype=torch.float32, device=self.device)

        actions = torch.tensor(actions, dtype=torch.long, device=self.device).unsqueeze(
            1
        )

        rewards = torch.tensor(rewards, dtype=torch.float32, device=self.device)

        next_states = torch.tensor(
            np.array(next_states), dtype=torch.float32, device=self.device
        )

        dones = torch.tensor(dones, dtype=torch.float32, device=self.device)

        current_q_values = self.policy_net(states).gather(1, actions).squeeze(1)

        with torch.no_grad():
            next_actions = self.policy_net(next_states).argmax(dim=1, keepdim=True)

            next_q_values = (
                self.target_net(next_states).gather(1, next_actions).squeeze(1)
            )

            target_q_values = rewards + (self.gamma * next_q_values * (1 - dones))

        loss = self.loss_function(current_q_values, target_q_values)

        self.optimizer.zero_grad()

        loss.backward()

        torch.nn.utils.clip_grad_norm_(self.policy_net.parameters(), max_norm=10.0)

        self.optimizer.step()

        self.training_steps += 1

        if self.training_steps % self.target_update_frequency == 0:
            self.update_target_network()

        return loss.item()

    def update_target_network(self):

        self.target_net.load_state_dict(self.policy_net.state_dict())

    def decay_epsilon(self):

        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)
