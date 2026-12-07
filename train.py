import random
from pathlib import Path
from collections import deque

import numpy as np
import torch

from src.snake_game.env import SnakeEnv
from src.snake_game.agent import DQNAgent
from src.snake_game.replay_buffer import ReplayBuffer


EPISODES = 1000
BATCH_SIZE = 64
MEMORY_CAPACITY = 100000
LOG_INTERVAL = 10
SAVE_INTERVAL = 100

SEED = 42

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

env = SnakeEnv(cols=15, rows=15, seed=SEED)

agent = DQNAgent(
    batch_size=BATCH_SIZE,
    learning_rate=0.001,
    gamma=0.99,
    epsilon=1.0,
    epsilon_min=0.01,
    epsilon_decay=0.995,
    target_update_frequency=1000,
)

memory = ReplayBuffer(capacity=MEMORY_CAPACITY)

checkpoint_dir = Path("checkpoints")
checkpoint_dir.mkdir(exist_ok=True)

recent_scores = deque(maxlen=100)

best_average_score = float("-inf")
global_step = 0


def save_checkpoint(filename, episode):
    checkpoint = {
        "episode": episode,
        "policy_net": agent.policy_net.state_dict(),
        "target_net": agent.target_net.state_dict(),
        "optimizer": agent.optimizer.state_dict(),
        "epsilon": agent.epsilon,
        "training_steps": agent.training_steps,
        "best_average_score": best_average_score,
    }

    torch.save(checkpoint, checkpoint_dir / filename)


print("Starting Snake DQN Training")
print("Device:", agent.device)
print("Episodes:", EPISODES)

for episode in range(1, EPISODES + 1):
    state, info = env.reset()

    total_reward = 0.0
    episode_loss = []
    done = False

    while not done:
        action = agent.select_action(state)

        next_state, reward, terminated, truncated, info = env.step(action)

        done = terminated or truncated

        memory.push(state, action, reward, next_state, done)

        state = next_state

        total_reward += reward
        global_step += 1

        if len(memory) >= BATCH_SIZE:
            loss = agent.train_step(memory)

            if loss is not None:
                episode_loss.append(loss)

    agent.decay_epsilon()

    score = info["score"]
    recent_scores.append(score)

    average_score = sum(recent_scores) / len(recent_scores)

    if average_score > best_average_score:
        best_average_score = average_score
        save_checkpoint("best_model.pth", episode)

    if episode % LOG_INTERVAL == 0:
        average_loss = sum(episode_loss) / len(episode_loss) if episode_loss else 0.0

        print(
            f"Episode: {episode}/{EPISODES} | "
            f"Score: {score} | "
            f"Average Score: {average_score:.2f} | "
            f"Reward: {total_reward:.2f} | "
            f"Loss: {average_loss:.4f} | "
            f"Epsilon: {agent.epsilon:.4f} | "
            f"Memory: {len(memory)}"
        )

    if episode % SAVE_INTERVAL == 0:
        save_checkpoint("latest_checkpoint.pth", episode)

save_checkpoint("final_model.pth", EPISODES)

print("\nTraining completed!")
print("Best average score:", best_average_score)
print("Final model saved in:", checkpoint_dir)
