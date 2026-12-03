"""Pure game logic. No UI code lives here, so it is easy to test."""

from __future__ import annotations

import random
from enum import Enum, IntEnum
from typing import List, Optional, Tuple

MIN_SIZE = 5
MAX_SIZE = 40

Cell = Tuple[int, int]  # (x, y), with (0, 0) at the top-left


class Direction(IntEnum):
    """Clockwise order, so turning right is +1 and turning left is -1."""

    UP = 0
    RIGHT = 1
    DOWN = 2
    LEFT = 3


class Turn(IntEnum):
    LEFT = -1
    RIGHT = 1


class Status(Enum):
    PLAYING = "playing"
    GAME_OVER = "game_over"
    WON = "won"


_DELTAS = {
    Direction.UP: (0, -1),
    Direction.RIGHT: (1, 0),
    Direction.DOWN: (0, 1),
    Direction.LEFT: (-1, 0),
}


class Game:
    """Snake on a cols x rows grid. The snake always moves forward;
    the player can only turn left or right relative to its heading."""

    MAX_QUEUED_TURNS = 2  # buffer quick key presses, but not unlimited

    def __init__(
        self,
        cols: int = 15,
        rows: int = 15,
        rng: Optional[random.Random] = None,
    ) -> None:
        for name, value in (("cols", cols), ("rows", rows)):
            if not MIN_SIZE <= value <= MAX_SIZE:
                raise ValueError(
                    f"{name} must be between {MIN_SIZE} and {MAX_SIZE}, got {value}"
                )
        self.cols = cols
        self.rows = rows
        self._rng = rng or random.Random()
        self.reset()

    def reset(self) -> None:
        cx, cy = self.cols // 2, self.rows // 2
        self.snake: List[Cell] = [(cx, cy), (cx - 1, cy), (cx - 2, cy)]  # head first
        self.direction = Direction.RIGHT
        self.score = 0
        self.status = Status.PLAYING
        self._turns: List[Turn] = []
        self.apple: Optional[Cell] = self._random_free_cell()

    @property
    def is_over(self) -> bool:
        return self.status is not Status.PLAYING

    def get_state(self) -> dict:
        """Return a read-only snapshot suitable for an AI agent or logger.

        Coordinates are returned as tuples so callers cannot mutate the game's
        internal snake list through this snapshot.
        """
        return {
            "snake": tuple(self.snake),
            "direction": self.direction,
            "apple": self.apple,
            "score": self.score,
            "status": self.status,
            "cols": self.cols,
            "rows": self.rows,
        }

    def turn(self, turn: Turn) -> None:
        """Queue a left or right turn; it is applied on the next step."""
        if not self.is_over and len(self._turns) < self.MAX_QUEUED_TURNS:
            self._turns.append(turn)

    def step(self) -> None:
        """Advance the game by one tick."""
        if self.is_over:
            return

        # Apply at most one queued turn per tick.
        if self._turns:
            self.direction = Direction((self.direction + self._turns.pop(0)) % 4)

        dx, dy = _DELTAS[self.direction]
        head = (self.snake[0][0] + dx, self.snake[0][1] + dy)

        # Game over: hit a wall.
        if not (0 <= head[0] < self.cols and 0 <= head[1] < self.rows):
            self.status = Status.GAME_OVER
            return

        ate = head == self.apple

        # Game over: hit itself. The tail cell is free this tick unless we grow.
        body = self.snake if ate else self.snake[:-1]
        if head in body:
            self.status = Status.GAME_OVER
            return

        self.snake.insert(0, head)
        if ate:  # grow by keeping the tail
            self.score += 1
            self.apple = self._random_free_cell()
            if self.apple is None:
                self.status = Status.WON
        else:
            self.snake.pop()

    def _random_free_cell(self) -> Optional[Cell]:
        occupied = set(self.snake)
        free = [
            (x, y)
            for x in range(self.cols)
            for y in range(self.rows)
            if (x, y) not in occupied
        ]
        return self._rng.choice(free) if free else None
