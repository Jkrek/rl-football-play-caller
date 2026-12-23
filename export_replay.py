"""Record drives for the 3D replay in docs/ from the game simulator.

Every call, number and result comes from the simulator and the saved models. Player
movement is added by the page. Needs only the base requirements and PyTorch.
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from drive_sim import saved
from drive_sim.data import FIELD_GOAL, PUNT, RUN
from drive_sim.game import CAUGHT, CHANGED, KICKED, LOST, MISSED, PUNTED, RAN, SCORED, SOON, STEP
from drive_sim.win import inputs, respond, POINT

# Hand-picked situations and seeds where the score and the clock change what the network does.
CONTEXTS = [
    {"label": "Down 10, 6:00 left", "down": 4, "toGo": 4, "yardsToGoal": 62, "lead": -10, "left": 360, "half": 1, "seed": 105},
    {"label": "Tied, 1:10 left", "down": 1, "toGo": 10, "yardsToGoal": 75, "lead": 0, "left": 70, "half": 1, "seed": 78},
    {"label": "Down 4, 2:00 left", "down": 1, "toGo": 10, "yardsToGoal": 70, "lead": -4, "left": 120, "half": 1, "seed": 59},
    {"label": "Tied, second quarter", "down": 4, "toGo": 1, "yardsToGoal": 60, "lead": 0, "left": 900, "half": 0, "seed": 84},
]


class Callers:
    """Each returns call shares, and what the network thinks each call is worth, for one down."""

    def __init__(self):
        self.agent, self.coach = saved.game_networks()
        self.wear = torch.tensor(np.load(saved.MODELS / "film.npz")["rate"], dtype=torch.float32)
        self.old = saved.agent()[1]

    def spot(self, p):
        return np.array([[p["half"], p["left"] / STEP, p["lead"], p["down"], p["toGo"], p["yardsToGoal"]]])

    @torch.inference_mode()
    def __call__(self, name, p):
        x = self.spot(p)
        coaches = self.coach(inputs(x)).softmax(-1)
        if name == "coaches":
            return coaches[0].double().numpy(), None
        if name == "blind":
            return self.old[p["down"] - 1, p["toGo"], p["yardsToGoal"]], None
        best = lambda shift: self.agent(inputs(x, shift)).sigmoid().max(1).values
        q = self.agent(inputs(x)).sigmoid()
        mix, _ = respond(q, coaches, ((best(4) - best(-4)) / 8).clamp(min=POINT), self.wear)
        return mix[0].double().numpy(), q[0].double().numpy()


def record(simulator, clock, callers, name, context, seed, limit=40):
    """Play one drive from a score, time and spot."""
    # One stream for calls, one for results and one for time, so policies face comparable luck.
    calls, results, time = (np.random.default_rng([seed, k]) for k in range(3))
    p = {k: context[k] for k in ("down", "toGo", "yardsToGoal", "lead", "left", "half")}
    plays, result = [], "play limit"
    pick = lambda shares, rng: min(int((np.cumsum(shares) < rng.random() * np.sum(shares)).sum()), len(shares) - 1)
    for _ in range(limit):
        mix, q = callers(name, p)
        call = pick(mix, calls)
        play = {**p, "action": call, "yards": 0, "mix": np.round(mix, 3).tolist()}
        if q is not None:
            play["q"] = np.round(q, 4).tolist()
        plays.append(play)
        one = simulator.step((p["down"], p["toGo"], p["yardsToGoal"]), call, results)
        play.update({k: one[k] for k in ("yards", "good", "opponentStart", "turnover") if k in one})
        pace = sum(p["left"] <= s for s in SOON)
        kind = {FIELD_GOAL: KICKED, PUNT: PUNTED}.get(call, CHANGED if "turnover" in one or one["result"] in ("safety", "turnover on downs") else SCORED if one["result"] else
                                                      RAN if call == RUN else LOST if one["yards"] < 0 else MISSED if one["yards"] == 0 else CAUGHT)
        left = p["left"] - STEP * pick(clock[p["half"], pace, int(np.sign(p["lead"])) + 1, kind], time)
        if one["result"]:
            result = one["result"]
            break
        if left <= 0:
            result = "time ran out"
            break
        down, to_go, to_goal = one["next"]
        p = {**p, "down": down, "toGo": to_go, "yardsToGoal": to_goal, "left": left}
    return {"seed": seed, "result": result, "plays": plays}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--drives", type=int, default=4_000)
    cli.add_argument("--out", default="docs/drives.json")
    args = cli.parse_args()
    simulator, clock, callers = saved.simulator(), np.load(saved.MODELS / "clock.npz")["clock"], Callers()
    report = json.loads(Path("benchmarks/whole-game.json").read_text())["2020-2023"]
    # How the network's drives end from one spot, which the browser version is tested against.
    test = CONTEXTS[0]
    ends = Counter(record(simulator, clock, callers, "agent", test, seed)["result"] for seed in range(args.drives))
    replay = {
        "source": "nflverse play-by-play, 2020-2023",
        "models": {f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in sorted(saved.MODELS.iterdir())},
        "games": {"network": round(report["network"], 4), "fourth": round(report["coaches, network on 4th down"], 4),
                  "blind": round(report["network that ignores score and clock"], 4), "best": round(report["exact best"], 4)},
        "ends": {"drives": args.drives, "results": dict(ends.most_common())},
        "contexts": [{k: v for k, v in c.items() if k != "seed"} for c in CONTEXTS],
        "drives": [{n: record(simulator, clock, callers, n, c, c["seed"]) for n in ("agent", "blind", "coaches")} for c in CONTEXTS],
    }
    Path(args.out).write_text(json.dumps(replay, indent=1) + "\n")
    print(json.dumps(replay["games"]), json.dumps(replay["ends"]))


if __name__ == "__main__":
    main()
