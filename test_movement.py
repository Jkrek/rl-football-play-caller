import json
from pathlib import Path
import unittest

import torch

from movement.data import AFTER, BEFORE, PLAYERS, ROUTES, SECONDS
from movement.generate import GROUP, LINE_UP, SLOT, load_model
from movement.model import TOP_SPEED
from movement.train import run


def formation(land, frames=(28, 12), target=SLOT):
    """The page's formation with one receiver targeted. Uses no tracking data."""
    role = torch.full((1, PLAYERS), 3); role[:, 0], role[:, 1:6], role[:, target] = 0, 2, 1
    return {"track": torch.zeros(1, BEFORE + AFTER, PLAYERS, 2), "seen": torch.ones(1, BEFORE + AFTER, PLAYERS, dtype=torch.bool),
            "frames": torch.tensor([frames]), "role": role, "group": GROUP[None], "route": torch.full((1, PLAYERS), ROUTES),
            "land": torch.tensor([land], dtype=torch.float32), "start": torch.tensor(LINE_UP)[None], "edge": torch.tensor([[-26.67, 26.67]]),
            "back": torch.tensor([70.0]), "present": torch.ones(1, PLAYERS, dtype=torch.bool)}


class MovementTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = load_model()[0]

    @torch.no_grad()
    def play(self, land):
        batch = formation(land)
        places, _ = run(self.model, batch, follow=False)
        return torch.stack([batch["start"][0]] + [p[0] for p in places if p is not None])

    def test_target_reaches_the_ball(self):
        for land in [(12.0, -6.0), (9.0, -12.0)]:
            self.assertLess(float((self.play(land)[-1, SLOT] - torch.tensor(land)).norm()), 2)

    def test_players_move_like_people(self):
        path = self.play((12.0, -6.0))
        speed = path.diff(dim=0).norm(dim=-1) / SECONDS
        self.assertLess(float(speed.max()), TOP_SPEED + .1)
        self.assertGreater(float(speed.max()), 5)

    def test_coverage_closes_on_the_ball_after_the_throw(self):
        land = torch.tensor([12.0, -6.0])
        path = self.play(tuple(land.tolist()))
        gap = (path[:, 6:] - land).norm(dim=-1).sort(-1).values[:, :3].mean(-1)
        self.assertLess(float(gap[-1]), float(gap[27]))

    def test_model_beats_simple_guesses_on_held_out_weeks(self):
        report = json.loads(Path("benchmarks/movement.json").read_text())
        self.assertLess(report["model"]["all"], .5 * report["same velocity, target runs to the ball"])
        self.assertFalse(set(report["train_weeks"]) & set(report["held_out_weeks"]))


if __name__ == "__main__":
    unittest.main()
