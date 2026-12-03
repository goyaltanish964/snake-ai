import random
import unittest

from snake_game.game import DELTAS, Direction, Game
from snake_game.observation import (
    OBSERVATION_NAMES,
    OBSERVATION_SIZE,
    build_observation,
    left_of,
    right_of,
)


def make_game(cols=15, rows=15):
    return Game(cols, rows, rng=random.Random(1))


def obs_dict(game):
    return dict(zip(OBSERVATION_NAMES, build_observation(game)))


class TestLayout(unittest.TestCase):
    def test_size_and_names(self):
        self.assertEqual(len(OBSERVATION_NAMES), OBSERVATION_SIZE)
        self.assertEqual(len(build_observation(make_game())), OBSERVATION_SIZE)

    def test_right_and_left_vectors(self):
        # Facing right on screen, "right" is down (y grows downward).
        self.assertEqual(right_of(DELTAS[Direction.RIGHT]), DELTAS[Direction.DOWN])
        self.assertEqual(left_of(DELTAS[Direction.RIGHT]), DELTAS[Direction.UP])
        self.assertEqual(right_of(DELTAS[Direction.UP]), DELTAS[Direction.RIGHT])


class TestValues(unittest.TestCase):
    def test_open_board_has_no_danger(self):
        g = make_game()
        o = obs_dict(g)
        self.assertEqual((o["danger_straight"], o["danger_left"], o["danger_right"]), (0, 0, 0))

    def test_free_distances(self):
        g = make_game()  # head (7, 7) facing right on 15x15
        o = obs_dict(g)
        self.assertAlmostEqual(o["free_straight"], 7 / 15)  # cells x=8..14
        self.assertAlmostEqual(o["free_left"], 7 / 15)      # cells y=6..0
        self.assertAlmostEqual(o["free_right"], 7 / 15)     # cells y=8..14

    def test_wall_ahead_is_danger(self):
        g = make_game()
        g.snake = [(14, 7), (13, 7), (12, 7)]
        o = obs_dict(g)
        self.assertEqual(o["danger_straight"], 1.0)
        self.assertEqual(o["free_straight"], 0.0)

    def test_left_means_left_of_heading(self):
        g = make_game()
        g.snake = [(0, 7), (0, 8), (0, 9)]  # facing up along the left wall
        g.direction = Direction.UP
        o = obs_dict(g)
        self.assertEqual(o["danger_left"], 1.0)   # screen-left is the wall
        self.assertEqual(o["danger_right"], 0.0)
        self.assertEqual(o["danger_straight"], 0.0)

    def test_own_body_is_danger(self):
        g = make_game()
        g.snake = [(5, 5), (5, 6), (4, 6), (4, 5), (4, 4)]  # facing up, body to the left
        g.direction = Direction.UP
        o = obs_dict(g)
        self.assertEqual(o["danger_left"], 1.0)

    def test_tail_cell_is_not_danger(self):
        g = make_game()
        g.snake = [(5, 5), (5, 6), (4, 6), (4, 5)]  # tail at (4, 5) moves away
        g.direction = Direction.UP
        self.assertEqual(obs_dict(g)["danger_left"], 0.0)

    def test_food_offsets(self):
        g = make_game()  # head (7, 7) facing right
        g.apple = (10, 9)
        o = obs_dict(g)
        self.assertAlmostEqual(o["food_forward"], 3 / 15)
        self.assertAlmostEqual(o["food_right"], 2 / 15)   # right of "facing right" is down
        g.apple = (5, 5)
        o = obs_dict(g)
        self.assertAlmostEqual(o["food_forward"], -2 / 15)  # behind
        self.assertAlmostEqual(o["food_right"], -2 / 15)    # to the left

    def test_length_fraction(self):
        self.assertAlmostEqual(obs_dict(make_game(10, 10))["length_fraction"], 3 / 100)

    def test_no_apple_when_board_full(self):
        g = make_game()
        g.apple = None
        o = obs_dict(g)
        self.assertEqual((o["food_forward"], o["food_right"]), (0.0, 0.0))


class TestEgocentric(unittest.TestCase):
    def test_same_scene_rotated_gives_same_observation(self):
        """The same situation seen while heading up/right/down/left must look identical."""
        observations = []
        for direction in Direction:
            h = DELTAS[direction]
            r = right_of(h)
            g = make_game()
            head = (7, 7)
            g.snake = [head, (head[0] - h[0], head[1] - h[1]), (head[0] - 2 * h[0], head[1] - 2 * h[1])]
            g.direction = direction
            g.apple = (head[0] + 3 * h[0] + 2 * r[0], head[1] + 3 * h[1] + 2 * r[1])
            observations.append(build_observation(g))
        for o in observations[1:]:
            self.assertEqual(o, observations[0])


if __name__ == "__main__":
    unittest.main()
