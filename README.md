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
│   ├── game.py      # game rules, no UI (grid, turning, growth, collisions)
│   ├── ui.py        # tkinter drawing and key handling
│   └── cli.py       # command-line options
├── tests/test_game.py
├── .github/workflows/ci.yml
└── pyproject.toml
```

The rules in `game.py` are separate from the window code in `ui.py`, so you can test them without a display
or swap tkinter for pygame later. The `Game.get_state()` method provides an immutable snapshot of the
snake, direction, apple, score, status, and board dimensions for a future AI agent. The game does not
include a trained AI model yet; this repository is the playable game foundation for that next stage.

## Tests

Install the project first so Python can find the `src/` package, then run the built-in test suite:

```bash
pip install -e .
python -m unittest discover -s tests -v
```

On Windows PowerShell, use `py -m pip install -e .` and then `py -m unittest discover -s tests -v`.

## How it works

- Directions are numbered clockwise (up, right, down, left), so turning right adds 1 and turning left subtracts 1, wrapping at 4.
- Each tick the head moves one cell. If it lands outside the grid or on a body cell, the game ends.
- If the head lands on the apple, the tail is kept (the snake grows) and a new apple appears on a random empty cell. Otherwise the tail is removed.
- Quick key presses are queued (up to two), and one turn is applied per tick, so a fast double tap can't flip the snake into itself.

## License

MIT
