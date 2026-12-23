"""Checks on the whole-game model. The solver needs a C compiler, as on most Linux and Mac machines."""
import ctypes
import json
from pathlib import Path
import unittest

import numpy as np
import torch

from drive_sim import saved
from drive_sim.game import D, HALF, LEAD, Game, caller
from drive_sim.win import inputs, network_caller, pointer, respond

REPORT = json.loads(Path("benchmarks/whole-game.json").read_text())


class Enough(Exception):
    pass


def spot(down, to_go, to_goal):
    return ((down - 1) * 31 + to_go) * 100 + to_goal


class SolverTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.agent, cls.coach = saved.game_networks()
        cls.wear = np.load(saved.MODELS / "film.npz")["rate"]
        parts = np.load(saved.MODELS / "clock.npz")
        cls.clock, cls.two = parts["clock"], parts["two"]
        cls.game = Game(saved.simulator(), cls.clock, cls.wear)
        cls.coaches = staticmethod(caller(cls.coach))
        cls.tables = {}

        def watch(half, step, receives, mine, theirs, calls, worth):
            if step in (6, 12):
                cls.tables[step] = mine.copy(), theirs.copy()
            if step == 12:
                raise Enough
        try:
            cls.game.play(cls.coaches, watch=watch)
        except Enough:
            pass

    def test_chances_are_sensible(self):
        for mine, _ in self.tables.values():
            at = spot(1, 10, 50)
            # Not strictly rising: down one late, real coaches run for a field goal about twice as often as down two.
            self.assertTrue((np.diff(mine[:, at]) > -.06).all(), "a bigger lead should not hurt much")
            self.assertGreater(np.corrcoef(mine[:, at], np.arange(len(mine)))[0, 1], .8)
            self.assertGreater(mine[LEAD + 3, at], .8)
            self.assertLess(mine[LEAD - 9, at], .05)

    def test_playing_it_out_agrees_with_the_exact_answer(self):
        rng, n = np.random.default_rng(3), 30_000
        for step, lead, down, to_go, to_goal in ((12, -4, 1, 10, 70), (12, 0, 2, 7, 45), (6, -2, 1, 10, 40)):
            games = np.tile(np.array([1, step, lead, down, to_go, to_goal, 1, 1], np.int32), (n, 1))
            seeds = rng.integers(1, 2 ** 63, n).astype(np.uint64)
            result, live = np.full(n, np.nan), np.arange(n)
            world, _hold = self.game._world(1, 100)
            clock, two = np.ascontiguousarray(self.clock), np.ascontiguousarray(self.two)
            while len(live):
                now, s = games[live].copy(), seeds[live].copy()
                with torch.inference_mode():
                    p = self.coach(inputs(now)).softmax(-1).numpy()
                calls = np.minimum((np.cumsum(p, 1) < rng.random(len(live))[:, None]).sum(1), 4).astype(np.int32)
                done, won = np.zeros(len(live), np.uint8), np.zeros(len(live), np.float32)
                self.game.c.snap(ctypes.byref(world), pointer(clock), pointer(two), len(live), pointer(now), pointer(calls), pointer(done), pointer(won), pointer(s))
                games[live], seeds[live] = now, s
                result[live[done == 1]] = won[done == 1]
                live = live[done == 0]
            exact = self.tables[step][0][LEAD + lead, spot(down, to_go, to_goal)]
            self.assertAlmostEqual(result.mean(), exact, delta=.012, msg=f"{step * 5} s left, lead {lead}")

    def test_the_network_knows_what_time_it_is(self):
        calls = network_caller(self.agent, self.coaches, self.wear)
        going = lambda left, half, lead, *s: calls(left, half)[LEAD + lead, spot(*s)][:3].sum()
        self.assertGreater(going(120, 1, -4, 4, 8, 65), .9)       # losing late: go
        self.assertLess(going(1800, 0, 0, 4, 8, 65), .2)          # tied early: punt
        self.assertLess(going(60, 1, 5, 4, 5, 50), .2)            # winning late: punt
        table = calls(10, 1)
        self.assertGreater(table[LEAD - 2, spot(1, 10, 20)][3], .8)  # down two, last play, in range: kick

    def test_the_network_beats_coaches_and_the_exact_best_beats_it(self):
        for season in ("2020-2023", "2024"):
            self.assertGreater(REPORT[season]["network"], .53)
        self.assertGreater(REPORT["2020-2023"]["exact best"], REPORT["2020-2023"]["network"])
        self.assertGreater(REPORT["2020-2023"]["network"], REPORT["2020-2023"]["network that ignores score and clock"])

    def test_win_chances_match_real_games(self):
        check = REPORT["win chance check on 2024 plays (Brier score, lower is better)"]
        self.assertLess(check["ours"], check["nflverse"] + .003)


if __name__ == "__main__":
    unittest.main()
