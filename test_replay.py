import json
from pathlib import Path
import unittest

import numpy as np

from drive_sim import saved
from drive_sim.data import DEEP, FIELD_GOAL, PUNT, RUN, SHORT
from drive_sim.outcomes import GAINS, LOW, TURNOVER
from drive_sim.simulator import SHAPE, START, TO_GO, TO_GOAL

AT = (START[0] - 1, START[1], START[2])
REPORT = json.loads(Path("benchmarks/drive-sim.json").read_text())
REPLAY = json.loads(Path("docs/drives.json").read_text())


class SimulatorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.sim, cls.coaches = saved.simulator(), saved.coaches()
        cls.q, cls.policy = saved.agent()

    def test_outcomes_are_probabilities(self):
        np.testing.assert_allclose(self.sim.p.sum(-1), 1, atol=1e-5)

    def test_short_and_deep_passes_differ(self):
        p = self.sim.p[self.sim.index(*START)]
        chance = lambda call, low: p[call, :TURNOVER][GAINS >= low].sum()
        self.assertGreater(chance(DEEP, 20), 2 * chance(SHORT, 20))
        self.assertGreater(p[DEEP, -LOW], p[SHORT, -LOW])  # more incompletions
        self.assertGreater(p[DEEP, TURNOVER], p[SHORT, TURNOVER])

    def test_longer_kicks_are_harder(self):
        self.assertTrue((np.diff(self.sim.make_kick) <= 1e-9).all())
        self.assertGreater(self.sim.make_kick[2], .97)
        self.assertLess(self.sim.make_kick[42], .6)

    def test_coaches_score_what_real_teams_score(self):
        """An outside check: nflverse's expected points for the same field position."""
        ours, theirs = self.sim.evaluate(self.coaches)[AT], self.sim.value_for_opponent[START[2]]
        self.assertAlmostEqual(ours, theirs, delta=.15)

    def test_sampled_drives_agree_with_exact_values(self):
        rng, n = np.random.default_rng(0), 20_000
        state, total, playing = np.full(n, self.sim.index(*START)), np.zeros(n), np.ones(n, bool)
        table = self.coaches.reshape(-1, 5).cumsum(1)
        while playing.any():
            i = np.flatnonzero(playing)
            call = np.minimum((table[state[i]] < rng.random(len(i))[:, None]).sum(1), 4)
            following, reward, done = self.sim.sample(state[i], call, rng)
            total[i] += reward
            state[i] = following
            playing[i[done]] = False
        self.assertAlmostEqual(total.mean(), self.sim.evaluate(self.coaches)[AT], delta=.09)

    def test_agent_is_close_to_the_exact_best(self):
        value = self.sim.evaluate(self.policy)[AT]
        self.assertAlmostEqual(value, REPORT["policies"]["agent"]["train"], places=3)
        self.assertGreater(value, REPORT["policies"]["exact best near coaches"]["train"] - .03)

    def test_agent_kicks_and_punts_when_it_should(self):
        self.assertEqual(self.policy[3, 9, 20].argmax(), FIELD_GOAL)
        self.assertEqual(self.policy[3, 10, 80].argmax(), PUNT)
        self.assertEqual(self.policy[3, 1, 45].argmax(), RUN)


class ReplayTests(unittest.TestCase):
    def test_recorded_drives_follow_the_rules(self):
        sim = saved.simulator()
        for group in REPLAY["drives"]:
            for name, drive in group.items():
                with self.subTest(seed=drive["seed"], policy=name):
                    here = START
                    for i, play in enumerate(drive["plays"]):
                        self.assertEqual((play["down"], play["toGo"], play["yardsToGoal"]), tuple(here))
                        if play["action"] < 3 and "turnover" not in play:
                            g = play["yards"] - LOW
                            s = sim.index(*here)
                            last = i == len(drive["plays"]) - 1
                            self.assertEqual(bool(sim.ends[s, g]), last)
                            n = int(sim.next[s, g])
                            here = (n // (TO_GO * TO_GOAL) + 1, n // TO_GOAL % TO_GO, n % TO_GOAL)
                        else:
                            self.assertEqual(i, len(drive["plays"]) - 1)

    def test_page_shows_the_saved_models(self):
        q, mix = saved.agent()
        coaches = saved.coaches()
        for group in REPLAY["drives"]:
            for play in group["agent"]["plays"]:
                s = (play["down"] - 1, play["toGo"], play["yardsToGoal"])
                np.testing.assert_allclose(play["q"], q[s], atol=2e-3)
                np.testing.assert_allclose(play["mix"], mix[s], atol=2e-3)
            for play in group["coaches"]["plays"]:
                np.testing.assert_allclose(play["mix"], coaches[play["down"] - 1, play["toGo"], play["yardsToGoal"]], atol=2e-3)
        self.assertEqual(q.shape, SHAPE + (5,))


if __name__ == "__main__":
    unittest.main()
