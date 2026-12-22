"""Fit the simulator on 2020-2023, train five agents, and grade them on 2024.

    python -m drive_sim.train

Values are exact, from solving each simulator, so they carry no simulation noise. The
range on the 2024 result comes from refitting the 2024 simulator on resampled games.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from . import agent, outcomes
from .baselines import always_run, original_agent, situational
from .data import CALLS, TEST, TRAIN, load
from .simulator import SHAPE, START, DriveSimulator, near_policy, table

MODELS = Path("models")
AT = (START[0] - 1, START[1], START[2])


def build(plays, seed=0):
    model = outcomes.fit(plays, seed=seed)
    return model, DriveSimulator.from_plays(model, plays)


def resample(plays, rng):
    games = {g: rows for g, rows in plays.groupby("game_id")}
    picked = rng.choice(list(games), len(games))
    return pd.concat([games[g] for g in picked], ignore_index=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--seeds", type=int, default=5)
    cli.add_argument("--resamples", type=int, default=20)
    cli.add_argument("--out", default="benchmarks/drive-sim.json")
    args = cli.parse_args()
    MODELS.mkdir(exist_ok=True)

    plays, held_out = load(TRAIN), load(TEST)
    model, simulator = build(plays)
    test_model, test = build(held_out)
    coach_net = outcomes.fit_coaches(plays)
    coaches = torch.tensor(table(coach_net)).softmax(-1).numpy()
    prior = np.log(coaches.reshape(-1, 5) + 1e-9)
    torch.save(model.state_dict(), MODELS / "outcomes.pt")
    torch.save(coach_net.state_dict(), MODELS / "coaches.pt")
    np.savez_compressed(MODELS / "simulator.npz", **simulator.parts)

    best_q, best = simulator.solve_near(coaches, agent.PENALTY)
    policies = {"coaches": coaches, "original agent": original_agent(), "always run": always_run(), "situational rule": situational(),
                "exact best near coaches": best, "exact best, unrestricted": simulator.solve().argmax(-1)}
    nets, runs = [], []
    for seed in range(args.seeds):
        net = agent.train(simulator, prior, seed)
        q = table(net)
        policy = near_policy(q.reshape(-1, 5), prior, agent.PENALTY).reshape(*SHAPE, 5)
        off = np.abs(q - best_q)[simulator.valid].mean(0)
        runs.append({"seed": seed, "train": float(simulator.evaluate(policy)[AT]), "held_out_2024": float(test.evaluate(policy)[AT]),
                     "mean_q_error": dict(zip(CALLS, off.round(3).tolist()))})
        nets.append((net, policy))
        print(json.dumps(runs[-1]), flush=True)
    # Ship the seed that is best in training. The 2024 numbers play no part in the choice.
    shipped = int(np.argmax([r["train"] for r in runs]))
    torch.save(nets[shipped][0].state_dict(), MODELS / "agent.pt")
    policies = {"agent": nets[shipped][1], **policies}

    rng = np.random.default_rng(0)
    spread = {name: [] for name in policies}
    for k in range(args.resamples):
        _, again = build(resample(held_out, rng), seed=k)
        for name, policy in policies.items():
            spread[name].append(again.evaluate(policy)[AT])
    edge = lambda name: np.array(spread[name]) - np.array(spread["coaches"])
    results = {name: {"train": float(simulator.evaluate(p)[AT]), "held_out_2024": float(test.evaluate(p)[AT]),
                      "edge_over_coaches_2024_90pct": np.percentile(edge(name), [5, 95]).round(3).tolist()}
               for name, p in policies.items()}
    report = {"metric": "net expected points per drive from 1st and 10 at the own 25",
              "train_seasons": TRAIN, "held_out_season": TEST, "train_plays": len(plays), "held_out_plays": len(held_out),
              "nflverse_expected_points_at_start": float(simulator.value_for_opponent[START[2]]),
              "outcome_model_held_out_loss": outcomes.score(model, held_out),
              "penalty": agent.PENALTY, "shipped_seed": shipped, "seeds": runs, "policies": results}
    Path(args.out).write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
