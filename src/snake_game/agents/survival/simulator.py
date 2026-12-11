"""Pure Snake game simulator.

Simulates one Game.step() transition without modifying the real game.
"""

from __future__ import annotations

import random
from dataclasses import replace
from typing import Optional

from ...game import (
    Direction,
    Event,
    Game,
    Status,
    Turn,
    DELTAS,
)
from .state import GameState


def _spawn_apple(
    state: GameState,
    snake: tuple[tuple[int, int], ...],
    rng: random.Random,
) -> Optional[tuple[int, int]]:
    """Reproduce Game._random_free_cell() exactly."""

    occupied = set(snake)

    free = [
        (x, y)
        for x in range(state.cols)
        for y in range(state.rows)
        if (x, y) not in occupied
    ]

    return rng.choice(free) if free else None


def simulate_step(
    state: GameState,
    turn: Optional[Turn] = None,
) -> GameState:
    """Simulate one Game.step(), optionally queueing a new turn.

    The original Game.turn() behavior is reproduced:
    - Turns are accepted only while playing.
    - At most two turns may be queued.
    - At most one queued turn is consumed per step.

    The supplied GameState is never modified.
    """

    if state.status is not Status.PLAYING:
        return state

    pending = list(state.pending_turns)

    # Reproduce Game.turn().
    if turn is not None:
        if turn not in (Turn.LEFT, Turn.RIGHT):
            raise ValueError("Turn must be LEFT, RIGHT or None.")

        if len(pending) < Game.MAX_QUEUED_TURNS:
            pending.append(turn)

    direction = state.direction

    # Reproduce Game.step(): consume at most one queued turn.
    if pending:
        direction = Direction((direction + pending.pop(0)) % 4)

    dx, dy = DELTAS[direction]
    head = (state.snake[0][0] + dx, state.snake[0][1] + dy)

    # Wall collision.
    if not (0 <= head[0] < state.cols and 0 <= head[1] < state.rows):
        return replace(
            state,
            direction=direction,
            pending_turns=tuple(pending),
            status=Status.GAME_OVER,
            last_event=Event.HIT_WALL,
        )

    # Determine whether the snake will eat.
    ate = head == state.apple

    # The tail moves away unless the snake grows.
    body = state.snake if ate else state.snake[:-1]

    # Body collision.
    if head in body:
        return replace(
            state,
            direction=direction,
            pending_turns=tuple(pending),
            status=Status.GAME_OVER,
            last_event=Event.HIT_SELF,
        )

    # Move the head.
    new_snake = (head,) + state.snake

    if ate:
        # Keep the tail: snake grows.
        new_score = state.score + 1

        # Clone RNG so the real game remains untouched.
        rng = state.clone_rng()

        new_apple = _spawn_apple(state, new_snake, rng)
        new_rng_state = rng.getstate()

        if new_apple is None:
            return replace(
                state,
                snake=new_snake,
                direction=direction,
                apple=None,
                score=new_score,
                status=Status.WON,
                pending_turns=tuple(pending),
                rng_state=new_rng_state,
                last_event=Event.WON,
            )

        return replace(
            state,
            snake=new_snake,
            direction=direction,
            apple=new_apple,
            score=new_score,
            status=Status.PLAYING,
            pending_turns=tuple(pending),
            rng_state=new_rng_state,
            last_event=Event.ATE,
        )

    # Normal movement: remove the tail.
    new_snake = new_snake[:-1]

    return replace(
        state,
        snake=new_snake,
        direction=direction,
        status=Status.PLAYING,
        pending_turns=tuple(pending),
        last_event=Event.MOVED,
    )
