import random
import unittest
from dataclasses import FrozenInstanceError, replace

from snake_game.game import Game
from snake_game.agents.survival.state import GameState


class TestGameState(unittest.TestCase):
    def setUp(self):
        game = Game(cols=10, rows=8, rng=random.Random(42))
        self.state = GameState.from_game(game)

    def test_capture_game_state(self):
        self.state.validate()

        self.assertEqual(self.state.cols, 10)
        self.assertEqual(self.state.rows, 8)
        self.assertEqual(len(self.state.snake), 3)
        self.assertEqual(self.state.score, 0)

    def test_capture_does_not_modify_game(self):
        game = Game(cols=10, rows=8, rng=random.Random(42))

        original_snake = list(game.snake)
        original_apple = game.apple
        original_score = game.score

        GameState.from_game(game)

        self.assertEqual(game.snake, original_snake)
        self.assertEqual(game.apple, original_apple)
        self.assertEqual(game.score, original_score)

    def test_state_is_immutable(self):
        with self.assertRaises(FrozenInstanceError):
            self.state.score = 10

    def test_duplicate_snake_cells_rejected(self):
        invalid = replace(self.state, snake=(self.state.snake[0], self.state.snake[0]))

        with self.assertRaises(ValueError):
            invalid.validate()

    def test_empty_snake_rejected(self):
        invalid = replace(self.state, snake=())

        with self.assertRaises(ValueError):
            invalid.validate()

    def test_out_of_bounds_snake_cell_rejected(self):
        invalid = replace(self.state, snake=((10, 4),) + self.state.snake[1:])

        with self.assertRaises(ValueError):
            invalid.validate()

    def test_out_of_bounds_apple_rejected(self):
        invalid = replace(self.state, apple=(10, 8))

        with self.assertRaises(ValueError):
            invalid.validate()

    def test_apple_overlapping_snake_rejected(self):
        invalid = replace(self.state, apple=self.state.snake[0])

        with self.assertRaises(ValueError):
            invalid.validate()

    def test_missing_apple_is_allowed(self):
        invalid = replace(self.state, apple=None)
        invalid.validate()

    def test_clone_rng_matches_captured_random_state(self):
        cloned_rng = self.state.clone_rng()

        expected_rng = random.Random()
        expected_rng.setstate(self.state.rng_state)

        self.assertEqual(cloned_rng.random(), expected_rng.random())

    def test_clone_rng_does_not_modify_original_rng(self):
        game = Game(cols=10, rows=8, rng=random.Random(42))

        original_rng_state = game._rng.getstate()
        state = GameState.from_game(game)

        cloned_rng = state.clone_rng()
        cloned_rng.random()
        cloned_rng.random()

        self.assertEqual(game._rng.getstate(), original_rng_state)


if __name__ == "__main__":
    unittest.main()
