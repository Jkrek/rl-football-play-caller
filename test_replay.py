import json
from pathlib import Path
import unittest

import numpy as np

from drive_sim import saved
from drive_sim.agent import CAUTION
from drive_sim.data import DEEP, FIELD_GOAL, PUNT, RUN, SHORT
from drive_sim.outcomes import GAINS, LOW, TURNOVER
from drive_sim.simulator import START, TO_GO, TO_GOAL
from export_replay import Callers

AT = (START[0] - 1, START[1], START[2])
REPORT = json.loads(Path("benchmarks/drive-sim.json").read_text())
REPLAY = json.loads(Path("docs/drives.json").read_text())


class SimulatorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.sim, cls.coaches = saved.simulator(), saved.coaches()
        cls.q, cls.policy = saved.agent("agent.pt")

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


class DefenseTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.contest, cls.coaches = saved.contest(), saved.coaches()
        cls.first, cls.wary = saved.agent("agent.pt")[1], saved.agent()[1]
        cls.report = json.loads(Path("benchmarks/adjusting-defense.json").read_text())["policies"]
        cls.adjusted = {n: cls.contest.evaluate(p, cls.contest.counter(p, CAUTION))[AT] for n, p in
                        (("coaches", cls.coaches), ("first network", cls.first), ("agent", cls.wary))}

    def test_usual_looks_give_back_the_plain_simulator(self):
        for policy in (self.coaches,):
            self.assertAlmostEqual(self.contest.evaluate(policy, self.contest.real)[AT], self.contest.sim.evaluate(policy)[AT], delta=.003)

    def test_adjusting_never_helps_the_offense(self):
        for policy in (self.coaches, self.first, self.wary):
            usual = self.contest.evaluate(policy, self.contest.real)[AT]
            self.assertLess(self.contest.evaluate(policy, self.contest.counter(policy, CAUTION))[AT], usual)

    def test_results_match_the_report(self):
        for name, value in self.adjusted.items():
            self.assertAlmostEqual(value, self.report[name]["defense adjusts"], places=3)

    def test_the_network_that_faced_this_defense_does_best(self):
        self.assertGreater(self.adjusted["agent"], self.adjusted["first network"] + .04)
        self.assertGreater(self.adjusted["agent"], self.adjusted["coaches"] + .08)
        self.assertGreater(self.adjusted["agent"], self.report["exact best"]["defense adjusts"] - .02)

    def test_it_learned_to_throw_deep_less(self):
        self.assertLess(self.wary[AT][DEEP], self.first[AT][DEEP] - .05)


class ReplayTests(unittest.TestCase):
    def test_recorded_drives_follow_the_rules(self):
        sim = saved.simulator()
        for start, group in zip(REPLAY["contexts"], REPLAY["drives"]):
            for name, drive in group.items():
                with self.subTest(start=start["label"], policy=name):
                    here, left = (start["down"], start["toGo"], start["yardsToGoal"]), start["left"]
                    for i, play in enumerate(drive["plays"]):
                        last = i == len(drive["plays"]) - 1
                        self.assertEqual((play["down"], play["toGo"], play["yardsToGoal"]), here)
                        self.assertEqual((play["lead"], play["half"]), (start["lead"], start["half"]))
                        self.assertTrue(play["left"] == left if i == 0 else 0 < play["left"] < left)
                        left = play["left"]
                        if play["action"] < 3 and "turnover" not in play:
                            g, s = play["yards"] - LOW, sim.index(*here)
                            if not last:
                                self.assertFalse(sim.ends[s, g])
                            else:
                                self.assertTrue(sim.ends[s, g] or drive["result"] == "time ran out")
                            n = int(sim.next[s, g])
                            here = (n // (TO_GO * TO_GOAL) + 1, n // TO_GOAL % TO_GO, n % TO_GOAL)
                        else:
                            self.assertTrue(last)

    def test_page_shows_the_saved_models(self):
        callers = Callers()
        for start, group in zip(REPLAY["contexts"], REPLAY["drives"]):
            for name, drive in group.items():
                for play in drive["plays"]:
                    mix, q = callers(name, play)
                    np.testing.assert_allclose(play["mix"], mix, atol=2e-3)
                    if name == "agent":
                        np.testing.assert_allclose(play["q"], q, atol=2e-3)

    def test_page_claims_match_the_report(self):
        report = json.loads(Path("benchmarks/whole-game.json").read_text())["2020-2023"]
        for ours, theirs in (("network", "network"), ("fourth", "coaches, network on 4th down"),
                             ("blind", "network that ignores score and clock"), ("best", "exact best")):
            self.assertAlmostEqual(REPLAY["games"][ours], report[theirs], places=4)


if __name__ == "__main__":
    unittest.main()
