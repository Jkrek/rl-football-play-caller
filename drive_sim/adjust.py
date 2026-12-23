"""Fit the adjusting defense on 2020-2023, train agents against it, and grade everyone on it.

    python -m drive_sim.adjust

Run drive_sim.train first. Values are exact. On 2024, the results and looks are refit on that
season alone. The range comes from refitting on resampled games, and from drawing the wear
rate anew each time, since that is the least certain number here.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from . import agent, film, looks, saved
from .baselines import original_agent, situational
from .data import CALLS, TEST, TRAIN, add_looks, load
from .defense import Contest, fit_real
from .simulator import SHAPE, START, near_policy, table
from .train import MODELS, build, resample

AT = (START[0] - 1, START[1], START[2])


def probabilities(policy):
    return np.eye(5)[policy] if policy.shape == SHAPE else policy


def grade(contest, policies):
    """Value of each policy once the defense has adjusted to it."""
    return {n: float(contest.evaluate(p, contest.counter(p, agent.CAUTION))[AT]) for n, p in policies.items()}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--seeds", type=int, default=3)
    cli.add_argument("--resamples", type=int, default=20)
    cli.add_argument("--out", default="benchmarks/adjusting-defense.json")
    args = cli.parse_args()

    plays, held_out = load(TRAIN), load(TEST)
    lined_up = add_looks(plays)
    simulator, coaches = saved.simulator(), saved.coaches()
    prior = np.log(coaches.reshape(-1, 5) + 1e-9)
    worn = film.wear(plays, coaches)
    rate, error = (np.array([worn[c][k] for c in CALLS[:3]]) for k in ("rate", "error"))
    rate = np.maximum(rate, 0)
    look_model, blind, real = looks.fit(lined_up), looks.fit(lined_up, looks=False), fit_real(lined_up)
    torch.save(look_model.state_dict(), MODELS / "looks.pt")
    torch.save(real.state_dict(), MODELS / "real-looks.pt")
    np.savez(MODELS / "film.npz", rate=rate, error=error)
    contest = Contest(simulator, look_model, real, coaches, rate)

    _, unopposed = saved.agent("agent.pt")
    fourth, early = coaches.copy(), coaches.copy()
    fourth[3], early[:3] = unopposed[3], unopposed[:3]
    policies = {"coaches": coaches, "first network": unopposed, "coaches, first network on 4th down": fourth, "coaches, first network on downs 1-3": early,
                "situational rule": probabilities(situational()), "original agent": probabilities(original_agent())}
    settled, _ = contest.settle(coaches, agent.PENALTY, agent.CAUTION)
    nets, runs = [], []
    for seed in range(args.seeds):
        net = agent.train(simulator, prior, seed, rival=contest)
        policy = near_policy(table(net).reshape(-1, 5), prior, agent.PENALTY).reshape(*SHAPE, 5)
        runs.append(grade(contest, {"value": policy})["value"])
        nets.append((net, policy))
        print(f"seed {seed}: {runs[-1]:.3f}", flush=True)
    best = int(np.argmax(runs))  # chosen on training seasons only
    torch.save(nets[best][0].state_dict(), MODELS / "agent-adjusted.pt")
    policies = {"agent": nets[best][1], **policies, "exact best": settled}

    def world(rows, wear_rate, seed=0):
        _, sim = build(rows, seed)
        seen = add_looks(rows)
        return Contest(sim, looks.fit(seen, seed=seed), fit_real(seen, seed=seed), coaches, wear_rate)

    test = world(held_out, rate)
    results = {n: {"defense as usual": float(simulator.evaluate(p)[AT]), "defense adjusts": v} for n, (p, v) in
               {n: (policies[n], v) for n, v in grade(contest, policies).items()}.items()}
    for n, v in grade(test, policies).items():
        results[n]["2024, as usual"], results[n]["2024, adjusts"] = float(test.sim.evaluate(policies[n])[AT]), v
    rng = np.random.default_rng(0)
    main_ones = {n: policies[n] for n in ("agent", "coaches", "first network", "coaches, first network on 4th down")}
    spread = []
    for k in range(args.resamples):
        spread.append(grade(world(resample(held_out, rng), np.maximum(rng.normal(rate, error), 0), k), main_ones))
        print(k, {n: round(v, 3) for n, v in spread[-1].items()}, flush=True)
    for n in main_ones:
        if n != "coaches":
            results[n]["edge over coaches, 2024, 90%"] = np.percentile([s[n] - s["coaches"] for s in spread], [5, 95]).round(3).tolist()

    scale = {}
    for times in (0, .5, 1, 1.5, 2, 3):
        contest.film = rate * times
        v = grade(contest, main_ones)
        scale[times] = {n: v[n] - v["coaches"] for n in main_ones if n != "coaches"}
    report = {"metric": "net expected points per drive from 1st and 10 at the own 25", "train_seasons": TRAIN, "held_out_season": TEST,
              "wear": worn, "wear_unit": "points lost per call for each unit of share above coaches", "window_games": film.WINDOW,
              "look_model_2024_loss": dict(zip(["run", "short", "deep", "deep or short"], looks.score(look_model, add_looks(held_out)))),
              "without_looks_2024_loss": dict(zip(["run", "short", "deep", "deep or short"], looks.score(blind, add_looks(held_out), looks=False))),
              "penalty": agent.PENALTY, "caution": agent.CAUTION, "seeds": runs, "shipped_seed": best, "policies": results, "edge_by_wear_multiple": scale}
    Path(args.out).write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps(report["policies"], indent=1), json.dumps(scale, indent=1), json.dumps(worn))


if __name__ == "__main__":
    main()
