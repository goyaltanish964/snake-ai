"""Immutable snapshot of a Snake game state."""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Optional

from ...game import Direction, Event, Status, Turn

Cell = tuple[int, int]
RandomState = object


@dataclass(frozen=True, slots=True)
class GameState:
    """Read-only snapshot sufficient to reproduce game transitions."""

    cols: int
    rows: int
    snake: tuple[Cell, ...]
    direction: Direction
    apple: Optional[Cell]
    score: int
    status: Status
    last_event: Optional[Event]
    pending_turns: tuple[Turn, ...]
    rng_state: RandomState

    @classmethod
    def from_game(cls, game) -> "GameState":
        """Capture a Game instance without modifying it."""

        return cls(
            cols=game.cols,
            rows=game.rows,
            snake=tuple(game.snake),
            direction=Direction(game.direction),
            apple=game.apple,
            score=game.score,
            status=game.status,
            last_event=game.last_event,
            pending_turns=tuple(game._turns),
            rng_state=game._rng.getstate(),
        )

    def clone_rng(self) -> random.Random:
        """Return an independent RNG at the captured random state."""

        rng = random.Random()
        rng.setstate(self.rng_state)
        return rng

    def validate(self) -> None:
        """Raise ValueError if the snapshot violates basic invariants."""

        if self.cols <= 0 or self.rows <= 0:
            raise ValueError("Board dimensions must be positive.")

        if not self.snake:
            raise ValueError("Snake must contain at least one segment.")

        if len(set(self.snake)) != len(self.snake):
            raise ValueError("Snake segments must occupy unique cells.")

        for x, y in self.snake:
            if not (0 <= x < self.cols and 0 <= y < self.rows):
                raise ValueError(f"Snake cell {(x, y)} is outside the board.")

        if self.apple is not None:
            x, y = self.apple

            if not (0 <= x < self.cols and 0 <= y < self.rows):
                raise ValueError("Apple is outside the board.")

            if self.apple in self.snake:
                raise ValueError("Apple cannot overlap the snake.")

        if len(self.pending_turns) > 2:
            raise ValueError("Too many pending turns.")

        if any(turn not in (Turn.LEFT, Turn.RIGHT) for turn in self.pending_turns):
            raise ValueError("Invalid pending turn.")
