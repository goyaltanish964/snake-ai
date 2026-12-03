"""Environment tests. None of these train or load a model."""

import math
import random
import unittest

from snake_game.baselines import GreedyAgent, RandomAgent, evaluate
from snake_game.env import NUM_ACTIONS, Action, RewardConfig, SnakeEnv
from snake_game.game import Direction, Event
from snake_game.observation import OBSERVATION_NAMES, OBSERVATION_SIZE

# Round numbers make the expected rewards easy to read in the tests.
R = RewardConfig(apple=10, death=-10, win=20, step=-0.01, shaping=0.1, starvation=-5)


def make_env(cols=15, rows=15, **kw):
    env = SnakeEnv(cols, rows, rewards=R, **kw)
    env.reset(seed=0)
    return env


class TestReset(unittest.TestCase):
    def test_returns_obs_and_info(self):
        env = SnakeEnv(10, 10)
        obs, info = env.reset(seed=1)
        self.assertEqual(len(obs), OBSERVATION_SIZE)
        self.assertEqual(info["score"], 0)
        self.assertEqual(info["length"], 3)
        self.assertEqual(info["steps"], 0)
        self.assertIsNone(info["event"])

    def test_reset_starts_a_fresh_episode(self):
        env = make_env()
        for _ in range(50):
            _, _, term, trunc, _ = env.step(Action.STRAIGHT)
            if term or trunc:
                break
        env.reset()
        self.assertEqual(env.game.score, 0)
        self.assertEqual(len(env.game.snake), 3)
        self.assertEqual(env.steps, 0)
        env.step(Action.STRAIGHT)  # usable again

    def test_same_seed_same_episode(self):
        a, b = SnakeEnv(10, 10), SnakeEnv(10, 10)
        a.reset(seed=42)
        b.reset(seed=42)
        policy = random.Random(7)
        for _ in range(100):
            act = policy.randrange(NUM_ACTIONS)
            ra, rb = a.step(act), b.step(act)
            self.assertEqual(ra, rb)
            if ra[2] or ra[3]:
                break
        self.assertEqual(a.game.apple, b.game.apple)

    def test_seeds_change_the_apple(self):
        env = SnakeEnv(15, 15)
        apples = set()
        for seed in range(20):
            env.reset(seed=seed)
            apples.add(env.game.apple)
        self.assertGreater(len(apples), 5)


class TestStepContract(unittest.TestCase):
    def test_step_before_reset_raises(self):
        with self.assertRaises(RuntimeError):
            SnakeEnv(10, 10).step(0)

    def test_step_after_episode_over_raises(self):
        env = make_env(5, 5)
        env.game.apple = (0, 0)
        for _ in range(5):
            env.step(Action.STRAIGHT)
            if env._done:
                break
        with self.assertRaises(RuntimeError):
            env.step(Action.STRAIGHT)

    def test_invalid_action_raises(self):
        env = make_env()
        for bad in (-1, 3, 99, "left"):
            with self.assertRaises(ValueError):
                env.step(bad)

    def test_plain_ints_work(self):
        env = make_env()
        env.step(0)
        env.step(1)
        env.step(2)

    def test_actions_are_relative_to_heading(self):
        env = make_env()
        env.game.apple = (0, 0)
        env.step(Action.RIGHT)   # facing RIGHT -> DOWN
        self.assertEqual(env.game.direction, Direction.DOWN)
        env.step(Action.RIGHT)   # DOWN -> LEFT
        self.assertEqual(env.game.direction, Direction.LEFT)
        env.step(Action.LEFT)    # LEFT -> DOWN
        self.assertEqual(env.game.direction, Direction.DOWN)
        env.step(Action.STRAIGHT)
        self.assertEqual(env.game.direction, Direction.DOWN)

    def test_info_fields(self):
        env = make_env()
        _, _, _, _, info = env.step(Action.STRAIGHT)
        self.assertEqual(set(info), {"event", "score", "length", "steps", "steps_since_food"})
        self.assertEqual(info["event"], "MOVED")
        self.assertEqual(info["steps"], 1)


class TestRewards(unittest.TestCase):
    def test_eating_apple(self):
        env = make_env()
        hx, hy = env.game.snake[0]
        env.game.apple = (hx + 1, hy)
        _, reward, term, trunc, info = env.step(Action.STRAIGHT)
        self.assertAlmostEqual(reward, R.step + R.apple)  # no shaping on the eating step
        self.assertFalse(term or trunc)
        self.assertEqual(info["event"], "ATE")
        self.assertEqual(info["score"], 1)
        self.assertEqual(info["length"], 4)

    def test_eating_resets_starvation_counter(self):
        env = make_env()
        env.game.apple = (0, 0)
        env.step(Action.STRAIGHT)
        self.assertEqual(env.steps_since_food, 1)
        hx, hy = env.game.snake[0]
        env.game.apple = (hx + 1, hy)
        env.step(Action.STRAIGHT)
        self.assertEqual(env.steps_since_food, 0)

    def test_wall_death(self):
        env = make_env(5, 5)
        env.game.apple = (0, 0)
        result = None
        for _ in range(5):
            result = env.step(Action.STRAIGHT)
            if result[2]:
                break
        _, reward, term, trunc, info = result
        self.assertTrue(term)
        self.assertFalse(trunc)
        self.assertEqual(info["event"], "HIT_WALL")
        self.assertAlmostEqual(reward, R.step + R.death)

    def test_self_death(self):
        env = make_env()
        env.game.apple = (0, 0)
        env.game.snake = [(5, 5), (5, 6), (4, 6), (4, 5), (4, 4)]
        env.game.direction = Direction.UP
        _, reward, term, _, info = env.step(Action.LEFT)
        self.assertTrue(term)
        self.assertEqual(info["event"], "HIT_SELF")
        self.assertAlmostEqual(reward, R.step + R.death)

    def test_shaping_rewards_approach_and_punishes_retreat(self):
        env = make_env()
        hx, hy = env.game.snake[0]
        env.game.apple = (hx + 3, hy)
        _, closer, _, _, _ = env.step(Action.STRAIGHT)       # distance 3 -> 2
        self.assertAlmostEqual(closer, R.step + R.shaping)

        env = make_env()
        hx, hy = env.game.snake[0]
        env.game.apple = (hx + 3, hy)
        _, farther, _, _, _ = env.step(Action.RIGHT)          # now heading down: 3 -> 4
        self.assertAlmostEqual(farther, R.step - R.shaping)

    def test_shaping_has_no_loop_exploit(self):
        """Going away then coming back must not net any shaping reward."""
        env = make_env()
        env.game.apple = (0, 0)
        hx, hy = env.game.snake[0]
        env.game.apple = (hx + 6, hy + 6)
        total = 0.0
        for act in (Action.STRAIGHT, Action.RIGHT, Action.LEFT, Action.STRAIGHT):
            _, reward, _, _, _ = env.step(act)
            total += reward - R.step
        # Net displacement is 2 right, 2 down => distance 12 -> 8 => +4 * shaping
        self.assertAlmostEqual(total, 4 * R.shaping)

    def test_shaping_can_be_disabled(self):
        env = SnakeEnv(15, 15, rewards=RewardConfig(shaping=0.0, step=0.0))
        env.reset(seed=0)
        env.game.apple = (0, 0)
        _, reward, _, _, _ = env.step(Action.STRAIGHT)
        self.assertEqual(reward, 0.0)

    def test_starvation_truncates_without_terminating(self):
        env = make_env(15, 15, max_steps_without_food=5)
        env.game.apple = (0, 0)
        result = None
        for _ in range(5):
            result = env.step(Action.STRAIGHT)
        _, reward, term, trunc, info = result
        self.assertFalse(term)
        self.assertTrue(trunc)
        self.assertEqual(info["truncation_reason"], "starvation")
        self.assertTrue(info["event"] == "MOVED")
        # step cost + starvation penalty + shaping for moving one cell farther from the apple
        self.assertAlmostEqual(reward, R.step + R.starvation - R.shaping)
        with self.assertRaises(RuntimeError):
            env.step(Action.STRAIGHT)

    def test_winning_fills_the_board(self):
        """Build a 5x5 board with one empty cell and an apple on it."""
        env = make_env(5, 5)
        path = []
        for y in range(5):
            xs = range(5) if y % 2 == 0 else range(4, -1, -1)
            path.extend((x, y) for x in xs)
        g = env.game
        g.snake = [path[i] for i in range(23, -1, -1)]  # 24 cells, head at path[23] = (3, 4)
        g.direction = Direction.RIGHT
        g.apple = path[24]                                # (4, 4), the last free cell
        _, reward, term, trunc, info = env.step(Action.STRAIGHT)
        self.assertTrue(term)
        self.assertFalse(trunc)
        self.assertEqual(info["event"], "WON")
        self.assertEqual(info["score"], 1)
        self.assertAlmostEqual(reward, R.step + R.apple + R.win)


class TestRender(unittest.TestCase):
    def test_render_shape(self):
        env = make_env(8, 6)
        lines = env.render().splitlines()
        self.assertEqual(len(lines), 6 + 2 + 1)
        self.assertEqual(len(lines[0]), 8 + 2)
        text = "\n".join(lines[:-1])  # grid only, not the score footer
        self.assertEqual(text.count("A"), 1)
        self.assertEqual(text.count("o"), 2)
        self.assertEqual(text.count(">"), 1)


class TestInvariants(unittest.TestCase):
    """Fuzz: random play on several grid shapes must never break the rules."""

    def check(self, env, obs):
        g = env.game
        self.assertEqual(len(obs), OBSERVATION_SIZE)
        for name, v in zip(OBSERVATION_NAMES, obs):
            self.assertTrue(math.isfinite(v), name)
        for v in obs[:3]:
            self.assertIn(v, (0.0, 1.0))
        for v in obs[3:6]:
            self.assertTrue(0.0 <= v < 1.0)
        for v in obs[6:8]:
            self.assertTrue(-1.0 <= v <= 1.0)
        self.assertTrue(0.0 < obs[8] <= 1.0)
        self.assertEqual(len(set(g.snake)), len(g.snake), "snake overlaps itself")
        for x, y in g.snake:
            self.assertTrue(0 <= x < g.cols and 0 <= y < g.rows)
        if g.apple is not None:
            self.assertNotIn(g.apple, g.snake)
            self.assertTrue(0 <= g.apple[0] < g.cols and 0 <= g.apple[1] < g.rows)
        self.assertEqual(len(g.snake), 3 + g.score)

    def test_random_play(self):
        for cols, rows in [(5, 5), (8, 12), (15, 15), (40, 40)]:
            env = SnakeEnv(cols, rows)
            policy = random.Random(cols * 100 + rows)
            for episode in range(15):
                obs, _ = env.reset(seed=episode)
                self.check(env, obs)
                for _ in range(10_000):
                    obs, reward, term, trunc, info = env.step(policy.randrange(NUM_ACTIONS))
                    self.check(env, obs)
                    self.assertTrue(math.isfinite(reward))
                    self.assertFalse(term and trunc)
                    if term or trunc:
                        break
                else:
                    self.fail("episode never ended")

    def test_looping_policy_is_truncated_not_infinite(self):
        """Circling in a 2x2 pattern never dies but must still end via starvation."""
        env = SnakeEnv(15, 15, max_steps_without_food=100)
        env.reset(seed=3)
        env.game.apple = (0, 0)
        pattern = [Action.RIGHT, Action.RIGHT, Action.RIGHT, Action.RIGHT]
        for i in range(100):
            _, _, term, trunc, _ = env.step(pattern[i % 4])
            if term or trunc:
                break
        self.assertTrue(term or trunc)


class TestObservationIsInformative(unittest.TestCase):
    """A hand-written agent that sees only the observation must beat random play by a lot.
    If this fails, the observation (not the learning algorithm) is the problem."""

    def test_greedy_beats_random(self):
        env = SnakeEnv(10, 10)
        random_stats = evaluate(env, RandomAgent(0), episodes=30, seed=100)
        greedy_stats = evaluate(env, GreedyAgent(10), episodes=30, seed=100)
        self.assertLess(random_stats["mean_score"], 2.0)
        self.assertGreater(greedy_stats["mean_score"], 8.0)


if __name__ == "__main__":
    unittest.main()
