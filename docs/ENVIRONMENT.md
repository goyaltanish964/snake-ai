# AI environment spec

`SnakeEnv` (in `src/snake_game/env.py`) wraps the game rules in `game.py` with a reinforcement-learning interface.
It follows the Gymnasium API but has no dependencies, so it can be wrapped later.

```python
from snake_game.env import SnakeEnv, Action

env = SnakeEnv(cols=15, rows=15, seed=0)
obs, info = env.reset(seed=0)
obs, reward, terminated, truncated, info = env.step(Action.LEFT)
print(env.render())
```

## Actions (3, relative to the snake's heading)

| Value | Name       | Meaning                          |
|-------|------------|----------------------------------|
| 0     | `STRAIGHT` | keep going (human: press nothing) |
| 1     | `LEFT`     | turn left, then move             |
| 2     | `RIGHT`    | turn right, then move            |

The human game has only two buttons, but "do nothing" is a third choice the AI must be able to make explicitly.
There is no "reverse" action, so the snake can never turn into its own neck.

## Observation (9 floats, egocentric)

Everything is relative to the heading, never to the screen, and normalized by `max(cols, rows)`,
so the same model can be tried on different grid sizes.

| Index | Name              | Range      | Meaning                                                    |
|-------|-------------------|------------|------------------------------------------------------------|
| 0     | `danger_straight` | {0, 1}     | the next cell straight ahead is a wall or body             |
| 1     | `danger_left`     | {0, 1}     | same, one cell to the left                                 |
| 2     | `danger_right`    | {0, 1}     | same, one cell to the right                                |
| 3     | `free_straight`   | [0, 1)     | empty cells before an obstacle, straight ahead             |
| 4     | `free_left`       | [0, 1)     | same, to the left                                          |
| 5     | `free_right`      | [0, 1)     | same, to the right                                         |
| 6     | `food_forward`    | [-1, 1]    | apple offset along the heading (negative = behind)         |
| 7     | `food_right`      | [-1, 1]    | apple offset to the right (negative = to the left)         |
| 8     | `length_fraction` | (0, 1]     | snake length / total cells                                 |

The tail cell counts as free, because it moves away on the next step. This matches the collision rule in `Game.step()`.

**Known limitation:** the vector cannot see enclosed space, so it can't tell that a move leads into a dead-end pocket.
The hand-written baseline dies by hitting itself in about 90% of games for exactly this reason. If a trained agent
plateaus at a similar score, extend the observation (for example, flood-fill free area per direction) before blaming the algorithm.

## Rewards (`RewardConfig`, all adjustable)

| Event / term               | Default | Notes                                                          |
|----------------------------|---------|----------------------------------------------------------------|
| every step                 | -0.01   | discourages dawdling                                           |
| ate an apple               | +10     |                                                                |
| hit wall or self           | -10     | ends the episode (`terminated`)                                |
| filled the whole board     | +10     | on top of the apple reward (`terminated`)                      |
| shaping                    | 0.1 x (distance before - distance after) | Manhattan distance to the apple; skipped on eating or death |
| starvation                 | -5      | no apple for `max_steps_without_food` steps (`truncated`)      |

The shaping term has the form "potential after minus potential before", so moving away and coming back nets zero
(tested in `test_shaping_has_no_loop_exploit`). Set `shaping=0.0` to train on sparse rewards and compare.

## Episode ending

- `terminated=True`: the snake died or won.
- `truncated=True`: the snake is alive but made no progress for `max_steps_without_food` steps
  (default `2 * cols * rows`). Without this, a snake that circles forever would never end its episode.
- Calling `step()` after either, or before `reset()`, raises `RuntimeError`.

## Info dict

`event` (`MOVED`, `ATE`, `HIT_WALL`, `HIT_SELF`, `WON`; `None` after reset), `score`, `length`, `steps`,
`steps_since_food`, plus `truncation_reason` when truncated.

## Reproducibility

`env.reset(seed=n)` reseeds the apple generator, so the same seed and the same actions always give the same episode.

## Testing without a model

```bash
python -m unittest discover -s tests -v
python -m snake_game.baselines --cols 10 --rows 10 --episodes 100 --render 5
```

- `tests/test_observation.py`: the vector is correct, and the same scene looks identical whichever way the snake faces.
- `tests/test_env.py`: reset/step contract, every reward term, truncation, winning, determinism, and a fuzz test
  (random play on 5x5 to 40x40 grids checks invariants every step).
- `baselines.py`: a random agent (the floor) and a greedy agent that reads only the observation.
  If the greedy agent scores far above random, the observation carries enough information to learn from.
