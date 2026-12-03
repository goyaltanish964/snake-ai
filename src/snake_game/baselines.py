"""Hand-written (non-learning) agents plus an evaluation loop.

These exist to validate the environment *before* training anything:
 - RandomAgent is the floor any learned model must beat.
 - GreedyAgent only reads the observation vector. If it plays sensibly, the
   observation contains enough information to learn from.

Run:  python -m snake_game.baselines --cols 10 --rows 10 --episodes 100
"""

from __future__ import annotations

import argparse
import random
from collections import Counter
from typing import Dict, List, Optional, Sequence

from .env import NUM_ACTIONS, Action, SnakeEnv
from .observation import Observation


class RandomAgent:
    def __init__(self, seed: Optional[int] = None) -> None:
        self._rng = random.Random(seed)

    def act(self, obs: Observation) -> Action:
        return Action(self._rng.randrange(NUM_ACTIONS))


class GreedyAgent:
    """Take the safe move that gets closest to the apple. No lookahead."""

    def __init__(self, scale: int) -> None:
        self.scale = scale  # max(cols, rows): undoes the observation's normalization

    def act(self, obs: Observation) -> Action:
        d_straight, d_left, d_right, _, _, _, food_fwd, food_right, _ = obs
        f = round(food_fwd * self.scale)
        r = round(food_right * self.scale)
        options = [  # (distance to apple after the move, preference, action, deadly?)
            (abs(f - 1) + abs(r), 0, Action.STRAIGHT, d_straight),
            (abs(f) + abs(r + 1), 1, Action.LEFT, d_left),
            (abs(f) + abs(r - 1), 2, Action.RIGHT, d_right),
        ]
        safe = [o for o in options if o[3] == 0.0]
        if not safe:
            return Action.STRAIGHT  # trapped
        return min(safe, key=lambda o: (o[0], o[1]))[2]


def run_episode(env: SnakeEnv, agent, seed: int, max_frames: int = 0) -> Dict:
    obs, info = env.reset(seed=seed)
    frames: List[str] = [env.render()] if max_frames else []
    total_reward = 0.0
    while True:
        obs, reward, terminated, truncated, info = env.step(agent.act(obs))
        total_reward += reward
        if len(frames) < max_frames:
            frames.append(env.render())
        if terminated or truncated:
            outcome = "STARVED" if truncated else info["event"]
            return {"score": info["score"], "steps": info["steps"],
                    "reward": total_reward, "outcome": outcome, "frames": frames}


def evaluate(env: SnakeEnv, agent, episodes: int, seed: int = 0) -> Dict:
    results = [run_episode(env, agent, seed + i) for i in range(episodes)]
    n = len(results)
    return {
        "mean_score": sum(r["score"] for r in results) / n,
        "max_score": max(r["score"] for r in results),
        "mean_steps": sum(r["steps"] for r in results) / n,
        "mean_reward": sum(r["reward"] for r in results) / n,
        "outcomes": dict(Counter(r["outcome"] for r in results)),
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    p = argparse.ArgumentParser(description="Evaluate non-learning baseline agents.")
    p.add_argument("--cols", type=int, default=15)
    p.add_argument("--rows", type=int, default=15)
    p.add_argument("--episodes", type=int, default=100)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--render", type=int, default=0, metavar="N",
                   help="print the first N frames of one greedy episode")
    args = p.parse_args(argv)

    env = SnakeEnv(args.cols, args.rows)
    agents = {"random": RandomAgent(args.seed), "greedy": GreedyAgent(max(args.cols, args.rows))}
    print(f"grid {args.cols}x{args.rows}, {args.episodes} episodes, seed {args.seed}")
    for name, agent in agents.items():
        s = evaluate(env, agent, args.episodes, args.seed)
        print(f"{name:>7}: score mean {s['mean_score']:.2f} max {s['max_score']} | "
              f"steps {s['mean_steps']:.0f} | reward {s['mean_reward']:.1f} | {s['outcomes']}")
    if args.render:
        for frame in run_episode(env, agents["greedy"], args.seed, args.render)["frames"]:
            print(frame, end="\n\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
