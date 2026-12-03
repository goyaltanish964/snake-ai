"""RL-style environment around :class:`Game`.

The API follows Gymnasium (``reset`` / ``step`` returning
``obs, reward, terminated, truncated, info``) without depending on it, so it can
be wrapped later with a few lines. See docs/ENVIRONMENT.md for the full spec.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from enum import IntEnum
from typing import Any, Dict, Optional, Tuple

from .game import Direction, Event, Game, Turn
from .observation import OBSERVATION_SIZE, Observation, build_observation


class Action(IntEnum):
    STRAIGHT = 0  # keep heading (the human game's "press nothing")
    LEFT = 1      # turn left, then move
    RIGHT = 2     # turn right, then move


NUM_ACTIONS = len(Action)

Info = Dict[str, Any]
StepResult = Tuple[Observation, float, bool, bool, Info]


@dataclass(frozen=True)
class RewardConfig:
    apple: float = 10.0       # ate an apple
    death: float = -10.0      # hit a wall or itself
    win: float = 10.0         # bonus on top of `apple` for filling the board
    step: float = -0.01       # paid every step: discourages dawdling
    shaping: float = 0.1      # x (distance_before - distance_after) to the apple, Manhattan
    starvation: float = -5.0  # episode cut off for going too long without eating


def _manhattan(a: Tuple[int, int], b: Optional[Tuple[int, int]]) -> int:
    return 0 if b is None else abs(a[0] - b[0]) + abs(a[1] - b[1])


class SnakeEnv:
    num_actions = NUM_ACTIONS
    observation_size = OBSERVATION_SIZE

    def __init__(
        self,
        cols: int = 15,
        rows: int = 15,
        rewards: Optional[RewardConfig] = None,
        max_steps_without_food: Optional[int] = None,
        seed: Optional[int] = None,
    ) -> None:
        self.rewards = rewards or RewardConfig()
        self._rng = random.Random(seed)
        self.game = Game(cols, rows, rng=self._rng)
        self.max_steps_without_food = (
            2 * cols * rows if max_steps_without_food is None else max_steps_without_food
        )
        if self.max_steps_without_food < 1:
            raise ValueError("max_steps_without_food must be at least 1")
        self.steps = 0
        self.steps_since_food = 0
        self._done = True  # reset() must be called first

    # ------------------------------------------------------------------ API
    def reset(self, seed: Optional[int] = None) -> Tuple[Observation, Info]:
        """Start a new episode. Passing `seed` makes the episode reproducible."""
        if seed is not None:
            self._rng.seed(seed)
        self.game.reset()
        self.steps = 0
        self.steps_since_food = 0
        self._done = False
        return build_observation(self.game), self._info(None)

    def step(self, action: int) -> StepResult:
        """Apply one action. Returns (obs, reward, terminated, truncated, info).

        terminated: the game ended (death or win).
        truncated:  the episode was cut off (starvation limit); the snake is still alive.
        """
        if self._done:
            raise RuntimeError("Episode is over; call reset() before step().")
        try:
            action = Action(action)
        except ValueError:
            raise ValueError(
                f"Invalid action {action!r}; expected 0 (straight), 1 (left) or 2 (right)"
            ) from None

        g, r = self.game, self.rewards
        distance_before = _manhattan(g.snake[0], g.apple)

        if action is Action.LEFT:
            g.turn(Turn.LEFT)
        elif action is Action.RIGHT:
            g.turn(Turn.RIGHT)
        event = g.step()

        self.steps += 1
        self.steps_since_food += 1
        reward = r.step
        terminated = g.is_over
        truncated = False

        if event is Event.ATE:
            reward += r.apple
            self.steps_since_food = 0
        elif event is Event.WON:
            reward += r.apple + r.win
        elif event in (Event.HIT_WALL, Event.HIT_SELF):
            reward += r.death
        else:  # MOVED: reward getting closer, punish getting farther
            reward += r.shaping * (distance_before - _manhattan(g.snake[0], g.apple))

        info = self._info(event)
        if not terminated and self.steps_since_food >= self.max_steps_without_food:
            truncated = True
            reward += r.starvation
            info["truncation_reason"] = "starvation"

        self._done = terminated or truncated
        return build_observation(g), reward, terminated, truncated, info

    def render(self) -> str:
        """ASCII picture of the board, handy for debugging."""
        g = self.game
        arrows = {Direction.UP: "^", Direction.RIGHT: ">", Direction.DOWN: "v", Direction.LEFT: "<"}
        grid = [["." for _ in range(g.cols)] for _ in range(g.rows)]
        for x, y in g.snake[1:]:
            grid[y][x] = "o"
        hx, hy = g.snake[0]
        grid[hy][hx] = arrows[g.direction]
        if g.apple is not None:
            grid[g.apple[1]][g.apple[0]] = "A"
        border = "+" + "-" * g.cols + "+"
        lines = [border] + ["|" + "".join(row) + "|" for row in grid] + [border]
        lines.append(f"score={g.score} length={len(g.snake)} steps={self.steps}")
        return "\n".join(lines)

    # -------------------------------------------------------------- helpers
    def _info(self, event: Optional[Event]) -> Info:
        return {
            "event": event.name if event else None,
            "score": self.game.score,
            "length": len(self.game.snake),
            "steps": self.steps,
            "steps_since_food": self.steps_since_food,
        }
