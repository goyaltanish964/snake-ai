import random
import unittest

from snake_game.game import Direction, Event, Game, Status, Turn


def make_game(cols=15, rows=15):
    return Game(cols, rows, rng=random.Random(1))


class TestSetup(unittest.TestCase):
    def test_default_snake(self):
        g = make_game()
        self.assertEqual(len(g.snake), 3)
        self.assertEqual(g.direction, Direction.RIGHT)
        self.assertEqual(g.status, Status.PLAYING)
        self.assertNotIn(g.apple, g.snake)

    def test_grid_size_validation(self):
        with self.assertRaises(ValueError):
            Game(4, 10)
        with self.assertRaises(ValueError):
            Game(10, 41)

    def test_non_square_grid(self):
        g = make_game(cols=8, rows=20)
        self.assertEqual((g.cols, g.rows), (8, 20))


class TestMovement(unittest.TestCase):
    def test_moves_forward(self):
        g = make_game()
        g.apple = (0, 0)
        head = g.snake[0]
        g.step()
        self.assertEqual(g.snake[0], (head[0] + 1, head[1]))
        self.assertEqual(len(g.snake), 3)

    def test_turn_right_then_left(self):
        g = make_game()
        g.apple = (0, 0)
        g.turn(Turn.RIGHT)
        g.step()
        self.assertEqual(g.direction, Direction.DOWN)
        g.turn(Turn.LEFT)
        g.step()
        self.assertEqual(g.direction, Direction.RIGHT)

    def test_turn_wraps_around(self):
        g = make_game()
        g.apple = (0, 0)
        g.turn(Turn.LEFT)  # RIGHT -> UP
        g.step()
        self.assertEqual(g.direction, Direction.UP)
        g.turn(Turn.LEFT)  # UP -> LEFT (wraps from 0 to 3)
        g.step()
        self.assertEqual(g.direction, Direction.LEFT)

    def test_turn_queue_is_limited(self):
        g = make_game()
        for _ in range(10):
            g.turn(Turn.RIGHT)
        self.assertEqual(len(g._turns), Game.MAX_QUEUED_TURNS)


class TestApple(unittest.TestCase):
    def test_eating_grows_snake_and_scores(self):
        g = make_game()
        hx, hy = g.snake[0]
        g.apple = (hx + 1, hy)
        g.step()
        self.assertEqual(len(g.snake), 4)
        self.assertEqual(g.score, 1)
        self.assertNotIn(g.apple, g.snake)

    def test_apple_never_spawns_on_snake(self):
        g = make_game(cols=5, rows=5)
        for _ in range(50):
            g.apple = g._random_free_cell()
            self.assertNotIn(g.apple, g.snake)


class TestGameOver(unittest.TestCase):
    def test_wall_hit(self):
        g = make_game(cols=5, rows=5)
        g.apple = (0, 0)
        for _ in range(10):
            g.step()
        self.assertEqual(g.status, Status.GAME_OVER)

    def test_self_hit(self):
        g = make_game()
        g.apple = (0, 0)
        g.snake = [(5, 5), (5, 6), (4, 6), (4, 5), (4, 4)]
        g.direction = Direction.UP
        g.turn(Turn.LEFT)  # head would move onto (4, 5), a body cell
        g.step()
        self.assertEqual(g.status, Status.GAME_OVER)

    def test_moving_into_tail_cell_is_allowed(self):
        g = make_game()
        g.apple = (0, 0)
        g.snake = [(5, 5), (5, 6), (4, 6), (4, 5)]  # tail at (4, 5) moves away
        g.direction = Direction.LEFT
        g.step()
        self.assertEqual(g.status, Status.PLAYING)

    def test_no_movement_after_game_over(self):
        g = make_game(cols=5, rows=5)
        g.apple = (0, 0)
        for _ in range(10):
            g.step()
        snapshot = list(g.snake)
        g.step()
        g.turn(Turn.LEFT)
        self.assertEqual(g.snake, snapshot)

    def test_reset(self):
        g = make_game(cols=5, rows=5)
        for _ in range(10):
            g.step()
        g.reset()
        self.assertEqual(g.status, Status.PLAYING)
        self.assertEqual(g.score, 0)


class TestEvents(unittest.TestCase):
    def test_moved(self):
        g = make_game()
        g.apple = (0, 0)
        self.assertEqual(g.step(), Event.MOVED)

    def test_ate(self):
        g = make_game()
        hx, hy = g.snake[0]
        g.apple = (hx + 1, hy)
        self.assertEqual(g.step(), Event.ATE)

    def test_hit_wall(self):
        g = make_game(cols=5, rows=5)
        g.apple = (0, 0)
        events = [g.step() for _ in range(5)]
        self.assertIn(Event.HIT_WALL, events)
        self.assertEqual(g.last_event, Event.HIT_WALL)

    def test_hit_self(self):
        g = make_game()
        g.apple = (0, 0)
        g.snake = [(5, 5), (5, 6), (4, 6), (4, 5), (4, 4)]
        g.direction = Direction.UP
        g.turn(Turn.LEFT)
        self.assertEqual(g.step(), Event.HIT_SELF)

    def test_step_after_game_over_repeats_last_event(self):
        g = make_game(cols=5, rows=5)
        g.apple = (0, 0)
        for _ in range(5):
            g.step()
        self.assertEqual(g.step(), Event.HIT_WALL)


if __name__ == "__main__":
    unittest.main()
