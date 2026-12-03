# Snake (two-button edition)

A Snake game with a customizable grid and only two controls: **turn left** and **turn right**.
The snake always moves forward and grows each time it eats an apple. The game ends when it hits a wall or itself.

Built with Python and tkinter. No third-party dependencies.

## Requirements

- Python 3.9 or newer
- tkinter (included with Python on Windows and macOS; on Debian/Ubuntu run `sudo apt install python3-tk`)

## Run

```bash
git clone <your-repo-url>
cd snake-game
pip install -e .
snake-game
```

Or without installing:

```bash
PYTHONPATH=src python -m snake_game        # macOS / Linux
set PYTHONPATH=src && python -m snake_game  # Windows (cmd)
```

## Options

```bash
snake-game --cols 20 --rows 12 --speed 120
```

| Option    | Meaning                                  | Range  | Default |
|-----------|------------------------------------------|--------|---------|
| `--cols`  | Grid columns                             | 5-40   | 15      |
| `--rows`  | Grid rows                                | 5-40   | 15      |
| `--speed` | Milliseconds per step (lower is faster)  | 50-600 | 180     |

## Controls

| Key           | Action                                     |
|---------------|--------------------------------------------|
| Left / A      | Turn left (relative to where it is facing) |
| Right / D     | Turn right                                 |
| Space         | Restart                                    |
| Esc           | Quit                                       |

## Project layout

```
snake-game/
├── src/snake_game/
│   ├── game.py         # game rules, no UI (grid, turning, growth, collisions)
│   ├── ui.py           # tkinter drawing and key handling
│   ├── cli.py          # command-line options
│   ├── observation.py  # AI: state vector (egocentric, grid-size independent)
│   ├── env.py          # AI: reset() / step(action) / rewards
│   └── baselines.py    # AI: random + greedy agents for sanity checks
├── docs/ENVIRONMENT.md # AI environment spec (actions, observation, rewards)
├── tests/
├── .github/workflows/ci.yml
└── pyproject.toml
```

The rules in `game.py` are separate from the window code in `ui.py`, so you can test them without a display
or swap tkinter for pygame later.

## Tests

```bash
pip install -e .
python -m unittest discover -s tests -v
```

## How it works

- Directions are numbered clockwise (up, right, down, left), so turning right adds 1 and turning left subtracts 1, wrapping at 4.
- Each tick the head moves one cell. If it lands outside the grid or on a body cell, the game ends.
- If the head lands on the apple, the tail is kept (the snake grows) and a new apple appears on a random empty cell. Otherwise the tail is removed.
- Quick key presses are queued (up to two), and one turn is applied per tick, so a fast double tap can't flip the snake into itself.

## AI environment

`SnakeEnv` exposes the game as a reinforcement-learning environment (Gymnasium-style `reset` / `step`).
No model is included yet; the environment is validated with tests and hand-written agents first.

```python
from snake_game.env import SnakeEnv, Action

env = SnakeEnv(cols=10, rows=10)
obs, info = env.reset(seed=0)
obs, reward, terminated, truncated, info = env.step(Action.RIGHT)
print(env.render())
```

```bash
python -m snake_game.baselines --cols 10 --rows 10 --episodes 100
```

See [docs/ENVIRONMENT.md](docs/ENVIRONMENT.md) for the action space, observation vector, and reward table.

## License

MIT
