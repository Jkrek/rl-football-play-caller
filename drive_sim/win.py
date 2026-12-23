"""Train a network to win games, not just drives, and grade it exactly.

    python -m drive_sim.win

Run drive_sim.train and drive_sim.adjust first. The network learns by Q-learning from
simulated games against real coaches' calls, and never sees the exact solution. game.py
then works out its true chance of winning, with equal teams on both sides.
"""
import argparse
import ctypes
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn

from . import game, saved
from .data import TEST, TRAIN, load
from .game import D, HALF, LEAD, S, STEP, WHOLE, Game, caller, network, pressure
from .outcomes import features
from .simulator import TO_GOAL, every_state
from .train import MODELS, build, resample

PENALTY = .3         # points per nat of difference from coaches, as before
POINT = .002         # a point is never worth less than this much win chance
KICKOFF = 10 * TO_GOAL + 75
pointer = lambda a: a.ctypes.data_as(ctypes.c_void_p)


def inputs(spots, shift=0):
    """Network inputs for rows of (half, steps left, lead, down, to go, to goal, ...)."""
    lead = np.clip(spots[:, 2] + shift, -LEAD, LEAD)
    return torch.cat([features(spots[:, 3], spots[:, 4], spots[:, 5]), pressure(lead, spots[:, 1] * STEP, spots[:, 0])], 1)


def respond(q, coaches, point, wear, turns=16):
    """Call shares near coaches' that make the most of `q`, and what they are worth.

    `point` is the win chance one more point is worth, which turns costs in points into win
    chance. The offense knows that a call it leans on wears out for every time it is used.
    """
    share = lambda p: p[:, :3] / (p[:, :3].sum(1, keepdim=True) + 1e-9)
    usual, mix, prior = share(coaches), coaches.clone(), (coaches + 1e-9).log()
    gain = prior + q / point[:, None] / PENALTY
    for _ in range(turns):
        now = share(mix)
        over = now - usual
        crowd = wear * now * (over / .02).clamp(0, 1)
        cost = wear * over.clamp(min=0) + crowd - (now * crowd).sum(1, keepdim=True)
        mix = .65 * mix + .35 * torch.cat([gain[:, :3] - cost / PENALTY, gain[:, 3:]], 1).softmax(-1)
    worn = (mix[:, :3] * wear * (share(mix) - usual).clamp(min=0)).sum(1) * point
    return mix, ((mix * q).sum(1) - worn).clamp(0, 1)


def conversions(contest, coaches):
    """When to go for two after a touchdown: [half, steps left, lead with six added]."""
    two = np.zeros((2, HALF + 1, D), np.uint8)

    def watch(half, step, receives, mine, theirs, calls, worth):
        if receives in (None, True):
            chance, i = 1 - theirs[::-1, KICKOFF], np.arange(D)
            up = lambda n: chance[np.minimum(i + n, D - 1)]
            two[half, step] = WHOLE[1] * up(2) + (1 - WHOLE[1]) * chance > WHOLE[0] * up(1) + (1 - WHOLE[0]) * chance
    contest.play(coaches, watch=watch)
    return two


def fresh(n, rng):
    """New games. Most start at a random score, time and spot so that rare ones get practice."""
    spots = np.zeros((n, 8), np.int32)
    spots[:, 1], spots[:, 3], spots[:, 4], spots[:, 5] = HALF, 1, 10, 75
    spots[:, 6] = rng.random(n) < .5
    spots[:, 7] = 1 - spots[:, 6]
    where = np.flatnonzero(rng.random(n) < .7)
    m = len(where)
    some = np.zeros((m, 8), np.int32)
    some[:, 0] = rng.random(m) < .65
    some[:, 1] = np.where(rng.random(m) < .45, rng.integers(1, 61, m), rng.integers(1, HALF + 1, m))
    some[:, 2] = np.clip(np.rint(rng.normal(0, 9, m)), -24, 24)
    some[:, 3] = rng.choice(4, m, p=[.3, .2, .2, .3]) + 1
    some[:, 5] = rng.integers(1, 100, m)
    some[:, 4] = np.minimum(np.where(some[:, 3] == 1, 10, rng.integers(1, 16, m)), some[:, 5])
    some[:, 6], some[:, 7] = rng.random(m) < .7, rng.random(m) < .5
    spots[where] = some
    return spots


def train(contest, coach_net, two, wear, seed=0, steps=80_000, games=1024, batch=4096, memory=2_000_000, log=None):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    wear = torch.tensor(np.asarray(wear), dtype=torch.float32)
    online, target = network(128), network(128)
    target.load_state_dict(online.state_dict())
    average = network(128)  # a slow average of the weights, which smooths out the luck of single games
    average.load_state_dict(online.state_dict())
    optimizer = torch.optim.Adam(online.parameters(), lr=1.5e-3)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, steps, eta_min=2e-5)
    was, then = np.zeros((memory, 8), np.int32), np.zeros((memory, 8), np.int32)
    chose, won_, over = np.zeros(memory, np.int64), np.zeros(memory, np.float32), np.zeros(memory, bool)
    size = head = 0
    spots = fresh(games, rng)
    asked, call = np.zeros((games, 8), np.int32), np.full(games, -1)
    done, won = np.zeros(games, np.uint8), np.zeros(games, np.float32)
    seeds = rng.integers(1, 2 ** 63, games).astype(np.uint64)
    world, _keep = contest._world(1, 1800)
    clock = np.ascontiguousarray(contest.clock)

    def plan(net, s):
        with torch.no_grad():
            best = lambda shift: net(inputs(s, shift)).sigmoid().max(1).values
            point = ((best(4) - best(-4)) / 8).clamp(min=POINT)
            return respond(net(inputs(s)).sigmoid(), coach_net(inputs(s)).softmax(-1), point, wear)

    def remember(i, ended, result):
        nonlocal head, size
        k = (head + np.arange(len(i))) % memory
        was[k], chose[k], then[k], over[k], won_[k] = asked[i], call[i], spots[i], ended, result
        head, size = (head + len(i)) % memory, min(size + len(i), memory)

    for step in range(steps):
        mine = spots[:, 6] == 1
        p = np.empty((games, 5), np.float32)
        with torch.no_grad():
            p[~mine] = coach_net(inputs(spots[~mine])).softmax(-1).numpy()
        p[mine] = .65 * plan(online, spots[mine])[0].numpy() + .35 / 5  # keep trying every call
        calls = np.minimum((np.cumsum(p, 1) < rng.random(games)[:, None]).sum(1), 4).astype(np.int32)
        # Each of my calls is judged by where I next have the ball, or by the final score.
        remember(np.flatnonzero(mine & (call >= 0)), False, 0)
        asked[mine], call[mine] = spots[mine], calls[mine]
        contest.c.snap(ctypes.byref(world), pointer(clock), pointer(two), games, pointer(spots), pointer(calls), pointer(done), pointer(won), pointer(seeds))
        ended = np.flatnonzero(done)
        known = ended[call[ended] >= 0]
        remember(known, True, won[known])
        if len(ended):
            spots[ended], call[ended] = fresh(len(ended), rng), -1
        if size < 20_000:
            continue
        i = rng.integers(size, size=batch)
        goal = torch.where(torch.tensor(over[i]), torch.tensor(won_[i]), plan(target, then[i])[1])
        guess = online(inputs(was[i])).gather(1, torch.tensor(chose[i])[:, None])[:, 0]
        loss = nn.functional.binary_cross_entropy_with_logits(guess, goal)
        optimizer.zero_grad(); loss.backward()
        nn.utils.clip_grad_norm_(online.parameters(), 1.0)
        optimizer.step(); schedule.step()
        with torch.no_grad():
            for a, b in zip(target.parameters(), online.parameters()):
                a.lerp_(b, .01)
            for a, b in zip(average.parameters(), online.parameters()):
                a.lerp_(b, .0005)
        if log and step % 10_000 == 9_999:
            log(step + 1, average)
    return average.eval()


class Remembered:
    """Call shares worked out once per time and kept, since several worlds are graded on them."""

    def __init__(self, make):
        self.make, self.kept = make, {}

    def __call__(self, left, half):
        if (left, half) not in self.kept:
            self.kept[left, half] = np.round(self.make(left, half) * 255).astype(np.uint8)
        p = self.kept[left, half].astype(np.float32)
        return p / p.sum(-1, keepdims=True)


def network_caller(net, coaches, wear):
    """The trained network's call shares over every score and state."""
    down, to_go, to_goal = every_state()
    real = np.flatnonzero((to_go >= 1) & (to_goal >= 1) & (to_go <= to_goal))
    spots, lead = features(down[real], to_go[real], to_goal[real]), np.arange(-LEAD, LEAD + 1)
    high, low = np.minimum(np.arange(D) + 4, D - 1), np.maximum(np.arange(D) - 4, 0)
    wear = torch.tensor(np.asarray(wear), dtype=torch.float32)

    def shares(left, half):
        out = coaches(left, half).copy()
        with torch.inference_mode():
            when = pressure(lead, np.full(D, left), np.full(D, half))
            q = torch.stack([net(torch.cat([spots, w.expand(len(real), -1)], 1)).sigmoid() for w in when])
            best = q.max(-1).values
            point = ((best[high] - best[low]) / torch.tensor(high - low)[:, None]).clamp(min=POINT)
            for k in range(D):
                out[k, real] = respond(q[k], torch.tensor(out[k, real]), point[k], wear)[0].numpy()
        return np.ascontiguousarray(out)
    return Remembered(shares)


def mixed(coaches, other, downs):
    """Coaches, except on the given downs."""
    size = S // 4

    def shares(left, half):
        out, new = coaches(left, half).copy(), other(left, half)
        for down in downs:
            out[:, (down - 1) * size:down * size] = new[:, (down - 1) * size:down * size]
        return out
    return shares


def fixed(table):
    """A policy that ignores score and clock."""
    calls = np.ascontiguousarray(np.broadcast_to(table.reshape(1, S, 5), (D, S, 5)), np.float32)
    return lambda left, half: calls


def calibration(contest, coaches, d):
    """Compare the solved game's win chances with who really won, and with nflverse's model."""
    d = d[d.score_differential.notna() & d.game_half.isin(["Half1", "Half2"]) & d.wp.notna()].reset_index(drop=True)
    step = np.clip(np.round(d.half_seconds_remaining / STEP), 1, HALF).astype(int)
    half, lead = (d.game_half == "Half2").astype(int), np.clip(d.score_differential, -LEAD, LEAD).astype(int) + LEAD
    state = (((d.down - 1) * 31 + d.ydstogo.clip(upper=30)) * 100 + d.yardline_100).astype(int)
    ours, groups = np.full(len(d), np.nan), {k: v.index.to_numpy() for k, v in d.groupby([half, step])}

    def watch(h, t, receives, mine, theirs, calls, worth):
        rows = groups.get((h, t))
        if rows is not None:
            rows = rows if receives is None else rows[d.receives.to_numpy()[rows] == receives]
            ours[rows] = mine[lead[rows], state[rows]]
    contest.play(coaches, watch=watch)
    won = np.where(d.posteam == d.home_team, d.result > 0, d.result < 0) + .5 * (d.result == 0)
    late = (half == 1) & (step <= 60)
    brier = lambda p, at: float(((p - won) ** 2)[at].mean())
    everything = np.ones(len(d), bool)
    bins = np.clip((ours * 10).astype(int), 0, 9)
    return {"plays": len(d), "ours": brier(ours, everything), "nflverse": brier(d.wp, everything), "ours, last five minutes": brier(ours, late), "nflverse, last five minutes": brier(d.wp, late),
            "by tenth": [[round(float(ours[bins == b].mean()), 3), round(float(won[bins == b].mean()), 3), int((bins == b).sum())] for b in range(10)]}


def fit_chance(contest, coaches, policy, samples=1500, epochs=6):
    """A small network for my chance of winning while the other side has the ball."""
    rng, xs, ys = np.random.default_rng(0), [], []
    down, to_go, to_goal = every_state()
    opening = np.flatnonzero((down == 1) & (to_go == np.minimum(10, to_goal)) & (to_goal >= 1))

    def watch(half, step, receives, mine, theirs, calls, worth):
        i, s = rng.integers(D, size=samples), rng.choice(opening, samples)
        spots = np.stack([np.full(samples, half), np.full(samples, step), i - LEAD, down[s], to_go[s], to_goal[s]], 1)
        xs.append(inputs(spots)); ys.append(torch.tensor(1 - theirs[i, s]))
    contest.play(coaches, policy, watch=watch)
    x, y = torch.cat(xs), torch.cat(ys)
    torch.manual_seed(0)
    net = network(32, 1)
    optimizer = torch.optim.Adam(net.parameters(), lr=3e-3)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs * (len(x) // 1024 + 1))
    for _ in range(epochs):
        for i in torch.randperm(len(x)).split(1024):
            loss = nn.functional.binary_cross_entropy_with_logits(net(x[i])[:, 0], y[i])
            optimizer.zero_grad(); loss.backward(); optimizer.step(); schedule.step()
    with torch.inference_mode():
        return net.eval(), float((net(x)[:, 0].sigmoid() - y).abs().mean())


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--resamples", type=int, default=5)
    cli.add_argument("--keep", action="store_true", help="grade the saved network instead of training one")
    cli.add_argument("--out", default="benchmarks/whole-game.json")
    args = cli.parse_args()
    began = time.time()
    say = lambda *a: print(*a, flush=True)

    plays, held_out = load(TRAIN, late=True), load(TEST, late=True)
    wear, clock, coach_net = np.load(MODELS / "film.npz")["rate"], game.measure_clock(plays), game.fit_coaches(plays)
    torch.save(coach_net.state_dict(), MODELS / "game-coaches.pt")
    contest, coaches = Game(saved.simulator(), clock, wear, PENALTY), Remembered(caller(coach_net))
    if args.keep:
        net = network(128)
        net.load_state_dict(torch.load(MODELS / "game-agent.pt", weights_only=True))
        net.eval()
    else:
        two = conversions(contest, coaches)
        np.savez_compressed(MODELS / "clock.npz", clock=clock, two=two)
        net = train(contest, coach_net, two, wear, log=lambda step, _: say("step", step, round(time.time() - began)))
        torch.save(net.state_dict(), MODELS / "game-agent.pt")
    policy = network_caller(net, coaches, wear)
    results = {"network": contest.play(coaches, policy)}
    say(results)
    chance, error = fit_chance(contest, coaches, policy)
    torch.save(chance.state_dict(), MODELS / "game-chance.pt")
    results["exact best"] = contest.play(coaches, learn=2)
    results["coaches, network on 4th down"] = contest.play(coaches, mixed(coaches, policy, [4]))
    results["coaches, network on downs 1-3"] = contest.play(coaches, mixed(coaches, policy, [1, 2, 3]))
    results["network that ignores score and clock"] = contest.play(coaches, fixed(saved.agent()[1]))
    results["coaches' average calls, ignoring score and clock"] = contest.play(coaches, fixed(saved.coaches()))
    say(results)
    by_wear = {}
    for times in (0, 3):
        contest.wear = np.asarray(wear * times, np.float32)
        by_wear[times] = contest.play(coaches, policy)
    say(by_wear)

    def world(rows, seed=0):
        early = rows[rows.half_seconds_remaining > 120]
        _, simulator = build(early, seed)
        return Game(simulator, game.measure_clock(rows), wear, PENALTY), Remembered(caller(game.fit_coaches(rows, seed=seed)))
    test, test_coaches = world(held_out)
    checked = calibration(contest, coaches, held_out)
    say(checked)
    later = {"network": test.play(test_coaches, policy), "coaches, network on 4th down": test.play(test_coaches, mixed(test_coaches, policy, [4]))}
    say(later)
    rng, spread = np.random.default_rng(0), []
    for k in range(args.resamples):
        again, their = world(resample(held_out, rng), k)
        spread.append(again.play(their, policy))
        say(k, spread[-1])
    report = {"metric": "chance of winning from a tied opening kickoff, with equal teams, against real coaches' calls (0.5 is even)",
              "train_seasons": TRAIN, "held_out_season": TEST, "situations": 2 * 3 * HALF * D * 4 * sum(100 - go for go in range(1, 31)), "step_seconds": STEP,
              "2020-2023": results, "by wear multiple": by_wear, "2024": later, "2024 resamples": spread,
              "win chance check on 2024 plays (Brier score, lower is better)": checked, "chance network error": error}
    Path(args.out).write_text(json.dumps(report, indent=1) + "\n")


if __name__ == "__main__":
    main()
