"""Record drives for the 3D replay in docs/ from the drive simulator.

Every call, number and result comes from the simulator and the saved models. Player
movement is added by the page. Needs only the base requirements and PyTorch.
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np

from drive_sim import saved
from drive_sim.baselines import original_q
from drive_sim.simulator import START

# Hand-picked: a touchdown the others miss, a fourth-down gamble, a field goal, and a drive
# where the agent does worst of the three. The summary covers every seed.
SEEDS = [231, 155, 318, 484]


def policies():
    q, mix = saved.agent()
    old = original_q()
    coaches = saved.coaches()

    def pick(p, rng):
        return min(int((np.cumsum(p) < rng.random()).sum()), 4)

    # Each returns the call and what the page shows beside it.
    return {
        "agent": lambda s, rng: (pick(mix[s], rng), {"q": q[s].round(3).tolist(), "mix": mix[s].round(3).tolist()}),
        "original": lambda s, rng: (int(old[s].argmax()), {"q": old[s].round(3).tolist()}),
        "coaches": lambda s, rng: (pick(coaches[s], rng), {"mix": coaches[s].round(3).tolist()}),
    }


def record(simulator, policy, seed):
    # One stream for calls and one for results, so policies face comparable luck.
    calls, results = np.random.default_rng([seed, 0]), np.random.default_rng([seed, 1])
    shown = []

    def choose(down, to_go, to_goal):
        call, beside = policy((down - 1, to_go, to_goal), calls)
        shown.append(beside)
        return call

    drive = simulator.drive(choose, results)
    for play, beside in zip(drive["plays"], shown):
        play.update(beside)
    return {"seed": seed, **drive}


def summarize(simulator, policy, value, drives):
    results, calls = Counter(), Counter()
    for seed in range(drives):
        drive = record(simulator, policy, seed)
        results[drive["result"]] += 1
        calls.update(p["action"] for p in drive["plays"])
    return {"drives": drives, "results": dict(results.most_common()), "calls": [calls[a] for a in range(5)], "value": round(value, 3)}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--drives", type=int, default=10_000)
    cli.add_argument("--out", default="docs/drives.json")
    args = cli.parse_args()
    simulator, choices = saved.simulator(), policies()
    at = (START[0] - 1, START[1], START[2])
    tables = {"agent": saved.agent()[1], "original": original_q().argmax(-1), "coaches": saved.coaches()}
    replay = {
        "source": "nflverse play-by-play, 2020-2023", "start": START,
        "models": {f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in sorted(saved.MODELS.iterdir())},
        "summary": {n: summarize(simulator, p, float(simulator.evaluate(tables[n])[at]), args.drives) for n, p in choices.items()},
        "drives": [{n: record(simulator, p, seed) for n, p in choices.items()} for seed in SEEDS],
    }
    Path(args.out).write_text(json.dumps(replay, indent=1) + "\n")
    print(json.dumps(replay["summary"], indent=1))
