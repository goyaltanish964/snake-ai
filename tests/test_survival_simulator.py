import random
import unittest

from snake_game.game import Direction, Event, Game, Status, Turn
from snake_game.agents.survival.state import GameState
from snake_game.agents.survival.simulator import simulate_step


class TestSimulatorEquivalence(unittest.TestCase):
    def assert_matches_real_game(self, game, turn=None):
        """Compare one simulated transition with the real game."""

        state = GameState.from_game(game)

        # Advance the real game.
        if turn is not None:
            game.turn(turn)

        real_event = game.step()

        # Advance the independent simulator.
        predicted = simulate_step(state, turn)

        # Compare every relevant game field.
        self.assertEqual(predicted.snake, tuple(game.snake))
        self.assertEqual(predicted.direction, game.direction)
        self.assertEqual(predicted.apple, game.apple)
        self.assertEqual(predicted.score, game.score)
        self.assertEqual(predicted.status, game.status)
        self.assertEqual(predicted.pending_turns, tuple(game._turns))
        self.assertEqual(predicted.last_event, real_event)
        self.assertEqual(predicted.rng_state, game._rng.getstate())

    def test_normal_movement(self):
        game = Game(10, 8, random.Random(42))
        self.assert_matches_real_game(game)

    def test_left_turn(self):
        game = Game(10, 8, random.Random(42))
        self.assert_matches_real_game(game, Turn.LEFT)

    def test_right_turn(self):
        game = Game(10, 8, random.Random(42))
        self.assert_matches_real_game(game, Turn.RIGHT)

    def test_apple_consumption_and_random_spawn(self):
        game = Game(10, 8, random.Random(42))
        game.apple = (6, 4)

        self.assert_matches_real_game(game)

        self.assertEqual(game.score, 1)
        self.assertEqual(game.last_event, Event.ATE)

    def test_wall_collision(self):
        game = Game(10, 8, random.Random(42))
        game.snake = [(9, 4), (8, 4), (7, 4)]
        game.direction = Direction.RIGHT
        game.apple = (0, 0)

        self.assert_matches_real_game(game)

        self.assertEqual(game.status, Status.GAME_OVER)
        self.assertEqual(game.last_event, Event.HIT_WALL)

    def test_body_collision(self):
        game = Game(10, 8, random.Random(42))
        game.snake = [(5, 4), (4, 4), (4, 5), (5, 5)]
        game.direction = Direction.LEFT
        game.apple = (0, 0)

        self.assert_matches_real_game(game)

        self.assertEqual(game.status, Status.GAME_OVER)
        self.assertEqual(game.last_event, Event.HIT_SELF)

    def test_moving_into_tail_is_legal(self):
        game = Game(10, 8, random.Random(42))
        game.snake = [(2, 2), (2, 3), (1, 3), (1, 2)]
        game.direction = Direction.LEFT
        game.apple = (8, 6)

        self.assert_matches_real_game(game)

        self.assertEqual(game.status, Status.PLAYING)
        self.assertEqual(game.last_event, Event.MOVED)
        self.assertEqual(game.snake[0], (1, 2))

    def test_existing_turn_queue(self):
        game = Game(10, 8, random.Random(42))
        game.turn(Turn.LEFT)

        self.assert_matches_real_game(game, Turn.RIGHT)

    def test_full_turn_queue_ignores_new_turn(self):
        game = Game(10, 8, random.Random(42))
        game.turn(Turn.LEFT)
        game.turn(Turn.RIGHT)

        self.assert_matches_real_game(game, Turn.LEFT)

    def test_randomized_transition_equivalence(self):
        """Compare real and simulated transitions across seeds and boards."""

        board_sizes = [
            (5, 8),
            (8, 5),
            (10, 12),
            (15, 9),
        ]

        for cols, rows in board_sizes:
            for seed in range(8):
                with self.subTest(cols=cols, rows=rows, seed=seed):
                    game = Game(
                        cols=cols,
                        rows=rows,
                        rng=random.Random(seed),
                    )

                    action_rng = random.Random(seed + 1000)

                    for _ in range(200):
                        if game.is_over:
                            break

                        turn = action_rng.choice([None, None, Turn.LEFT, Turn.RIGHT])

                        self.assert_matches_real_game(game, turn)

    def test_winning_when_last_empty_cell_is_eaten(self):
        game = Game(5, 5, random.Random(42))

        # Build a continuous snake occupying 24 of 25 cells.
        path = []

        for y in range(5):
            xs = range(5) if y % 2 == 0 else range(4, -1, -1)
            path.extend((x, y) for x in xs)

        path = path[:-1]

        game.snake = list(reversed(path))
        game.direction = Direction.RIGHT
        game.apple = (4, 4)

        self.assert_matches_real_game(game)

        self.assertEqual(game.status, Status.WON)
        self.assertEqual(game.score, 1)
        self.assertIsNone(game.apple)
        self.assertEqual(len(game.snake), 25)

if __name__ == "__main__":
    unittest.main()
