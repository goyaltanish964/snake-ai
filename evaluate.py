import statistics
import torch

from src.snake_game.env import SnakeEnv
from src.snake_game.agent import DQNAgent


EPISODES = 100
SEED = 1000

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

agent = DQNAgent()
checkpoint = torch.load(
    "checkpoints/best_model.pth", map_location=device, weights_only=True
)

agent.policy_net.load_state_dict(checkpoint["policy_net"])
agent.policy_net.eval()

# Disable random exploration
agent.epsilon = 0.0

env = SnakeEnv(cols=15, rows=15)

scores = []

print("Evaluating trained Snake AI...")
print("Device:", device)
print("Episodes:", EPISODES)

for episode in range(EPISODES):
    state, info = env.reset(seed=SEED + episode)
    done = False

    while not done:
        action = agent.select_action(state)

        state, reward, terminated, truncated, info = env.step(action)

        done = terminated or truncated

    score = info["score"]
    scores.append(score)

    if (episode + 1) % 10 == 0:
        print(f"Episode {episode + 1}/{EPISODES} | Score: {score}")

print("\n========== EVALUATION RESULTS ==========")

print("Average Score:", round(statistics.mean(scores), 2))
print("Median Score:", statistics.median(scores))
print("Best Score:", max(scores))
print("Worst Score:", min(scores))
print("Episodes:", len(scores))
