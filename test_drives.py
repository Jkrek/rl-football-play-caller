import unittest
from benchmark import fixture_env, measure


class DriveTests(unittest.TestCase):
    def setUp(self):
        self.env = fixture_env()

    def test_fourth_down(self):
        self.env.outcome_model.sample_yards = lambda **kw: 0
        for i in range(4):
            _, reward, done, _, _ = self.env.step(0)
            self.assertEqual(done, i == 3)
        self.assertEqual(reward, -3)

    def test_field_goal_boundary(self):
        for yards, expected in [(40, 3), (41, 0)]:
            self.env.reset()
            self.env.yards_to_goal = yards
            _, reward, done, _, _ = self.env.step(3)
            self.assertTrue(done)
            self.assertEqual(reward, expected)

    def test_repeatability(self):
        def run():
            return measure(self.env, lambda obs, rng: rng.randrange(5), 50)
        self.assertEqual(run(), run())

    def test_touchdown(self):
        self.env.outcome_model.sample_yards = lambda **kw: 80
        _, reward, done, _, _ = self.env.step(1)
        self.assertTrue(done)
        self.assertEqual(reward, 7)
