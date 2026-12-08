import csv
import statistics
from pathlib import Path

import torch
import matplotlib.pyplot as plt

from src.snake_game.env import SnakeEnv, Action
from src.snake_game.baselines import RandomAgent, GreedyAgent, run_episode
from src.snake_game.agent import DQNAgent


# ==========================================
# EXPERIMENT CONFIGURATION
# ==========================================

COLS = 15
ROWS = 15
EPISODES = 500
SEED = 1000

RESULTS_DIR = Path("results")
RESULTS_DIR.mkdir(exist_ok=True)


# ==========================================
# DQN ADAPTER
# ==========================================


class DQNAdapter:
    def __init__(self, agent):
        self.agent = agent

    def act(self, obs):
        return Action(self.agent.select_action(obs))


# ==========================================
# CONFIDENCE INTERVAL
# ==========================================


def confidence_interval(scores):

    n = len(scores)
    mean = statistics.mean(scores)

    if n < 2:
        return mean, mean

    std = statistics.stdev(scores)

    # Approximate 95% confidence interval for large samples
    margin = 1.96 * std / (n**0.5)

    return mean - margin, mean + margin


# ==========================================
# EVALUATION
# ==========================================


def evaluate_agent(env, agent, name, writer):

    scores = []
    rewards = []

    print(f"\nEvaluating {name} agent...")

    for episode in range(EPISODES):
        seed = SEED + episode

        result = run_episode(env, agent, seed)

        score = result["score"]
        reward = result["reward"]

        scores.append(score)
        rewards.append(reward)

        writer.writerow(
            {
                "agent": name,
                "episode": episode + 1,
                "seed": seed,
                "score": score,
                "reward": reward,
                "steps": result["steps"],
                "outcome": result["outcome"],
            }
        )

        if (episode + 1) % 50 == 0:
            print(f"{name}: {episode + 1}/{EPISODES} episodes completed")

    mean = statistics.mean(scores)
    median = statistics.median(scores)
    std = statistics.stdev(scores)

    ci_low, ci_high = confidence_interval(scores)

    return {
        "scores": scores,
        "rewards": rewards,
        "mean": mean,
        "median": median,
        "std": std,
        "best": max(scores),
        "worst": min(scores),
        "mean_reward": statistics.mean(rewards),
        "ci_low": ci_low,
        "ci_high": ci_high,
    }


# ==========================================
# LOAD TRAINED DQN
# ==========================================

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

dqn = DQNAgent()

checkpoint = torch.load(
    "checkpoints/best_model.pth", map_location=device, weights_only=True
)

dqn.policy_net.load_state_dict(checkpoint["policy_net"])
dqn.policy_net.eval()

dqn.epsilon = 0.0


# ==========================================
# CREATE ENVIRONMENT AND AGENTS
# ==========================================

env = SnakeEnv(cols=COLS, rows=ROWS)

agents = {
    "Random": RandomAgent(seed=SEED),
    "Greedy": GreedyAgent(scale=max(COLS, ROWS)),
    "DQN": DQNAdapter(dqn),
}


# ==========================================
# RUN EXPERIMENT AND SAVE CSV
# ==========================================

csv_path = RESULTS_DIR / "comparison_results.csv"

results = {}

with open(csv_path, "w", newline="") as file:
    fieldnames = ["agent", "episode", "seed", "score", "reward", "steps", "outcome"]

    writer = csv.DictWriter(file, fieldnames=fieldnames)

    writer.writeheader()

    print("\n========== SNAKE AI EXPERIMENT ==========")
    print("Board:", f"{COLS}x{ROWS}")
    print("Episodes per agent:", EPISODES)
    print("Device:", device)

    for name, agent in agents.items():
        results[name] = evaluate_agent(env, agent, name, writer)


# ==========================================
# PRINT RESULTS
# ==========================================

print("\n========== FINAL RESULTS ==========")

for name, r in results.items():
    print(f"\n{name}")

    print("Average Score:", round(r["mean"], 2))
    print("Median Score:", r["median"])
    print("Standard Deviation:", round(r["std"], 2))
    print("Best Score:", r["best"])
    print("Worst Score:", r["worst"])
    print("Average Reward:", round(r["mean_reward"], 2))

    print("95% Confidence Interval:", f"[{r['ci_low']:.2f}, {r['ci_high']:.2f}]")


# ==========================================
# GENERATE COMPARISON GRAPH
# ==========================================

names = list(results.keys())

means = [results[name]["mean"] for name in names]

errors = [
    (
        results[name]["mean"] - results[name]["ci_low"],
        results[name]["ci_high"] - results[name]["mean"],
    )
    for name in names
]

lower_errors = [e[0] for e in errors]
upper_errors = [e[1] for e in errors]

plt.figure(figsize=(9, 5))

plt.bar(names, means, yerr=[lower_errors, upper_errors], capsize=8)

plt.title("Snake AI Agent Performance Comparison")
plt.xlabel("Agent")
plt.ylabel("Average Apples Collected")
plt.tight_layout()

graph_path = RESULTS_DIR / "agent_comparison.png"

plt.savefig(graph_path, dpi=300)
plt.close()


# ==========================================
# SCORE DISTRIBUTION GRAPH
# ==========================================

plt.figure(figsize=(9, 5))

plt.boxplot([results[name]["scores"] for name in names], tick_labels=names)

plt.title("Score Distribution Across Agents")
plt.xlabel("Agent")
plt.ylabel("Apples Collected")
plt.tight_layout()

boxplot_path = RESULTS_DIR / "score_distribution.png"

plt.savefig(boxplot_path, dpi=300)
plt.close()


print("\n========== EXPERIMENT COMPLETED ==========")
print("CSV saved:", csv_path)
print("Comparison graph saved:", graph_path)
print("Score distribution saved:", boxplot_path)
