"""Observation design for the AI environment.

The observation is *egocentric*: everything is described relative to the
snake's heading (straight / left / right), never in absolute screen
directions. Two benefits:

* The agent doesn't have to learn the same lesson four times (once per heading).
* The vector has a fixed size and uses normalized values, so one model can be
  trained and tested on different grid sizes.
"""

from __future__ import annotations

from typing import List, Set, Tuple

from .game import DELTAS, Cell, Game

# Order matters: this is the layout of the vector.
OBSERVATION_NAMES = (
    "danger_straight",  # 1.0 if the next cell ahead is deadly, else 0.0
    "danger_left",      # same, one cell to the left of the heading
    "danger_right",     # same, one cell to the right of the heading
    "free_straight",    # empty cells before an obstacle, straight ahead / max(cols, rows)
    "free_left",
    "free_right",
    "food_forward",     # apple offset along the heading / max(cols, rows); negative = behind
    "food_right",       # apple offset to the right of the heading / max(cols, rows); negative = left
    "length_fraction",  # snake length / number of cells (how full the board is)
)
OBSERVATION_SIZE = len(OBSERVATION_NAMES)

Observation = Tuple[float, ...]


def right_of(v: Tuple[int, int]) -> Tuple[int, int]:
    """Vector pointing to the right of v (screen coordinates, y grows downward)."""
    return (-v[1], v[0])


def left_of(v: Tuple[int, int]) -> Tuple[int, int]:
    return (v[1], -v[0])


def _free_cells(game: Game, head: Cell, v: Tuple[int, int], blocked: Set[Cell]) -> int:
    x, y = head
    n = 0
    while True:
        x += v[0]
        y += v[1]
        if not (0 <= x < game.cols and 0 <= y < game.rows) or (x, y) in blocked:
            return n
        n += 1


def build_observation(game: Game) -> Observation:
    head = game.snake[0]
    forward = DELTAS[game.direction]
    right = right_of(forward)
    rays = (forward, left_of(forward), right)  # straight, left, right

    # The tail cell is treated as free: it moves away on the next step, which
    # matches the collision rule in Game.step().
    blocked = set(game.snake[:-1])
    scale = max(game.cols, game.rows)

    free: List[int] = [_free_cells(game, head, v, blocked) for v in rays]
    danger = [1.0 if n == 0 else 0.0 for n in free]

    if game.apple is None:  # board is full (win)
        food_fwd = food_right = 0.0
    else:
        dx, dy = game.apple[0] - head[0], game.apple[1] - head[1]
        food_fwd = (dx * forward[0] + dy * forward[1]) / scale
        food_right = (dx * right[0] + dy * right[1]) / scale

    length_fraction = len(game.snake) / (game.cols * game.rows)

    return tuple(danger) + tuple(n / scale for n in free) + (food_fwd, food_right, length_fraction)
