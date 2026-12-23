"""A whole game with score and clock, solved exactly by working back from the final whistle.

The state is who has the ball, the score, the time left, and down, distance and field
position: about 1.2 billion situations in 5-second steps. What each call does comes from the
drive simulator. How long it takes, and what coaches call at each score and time, are
measured from the same seasons.

A call that is used more than coaches use it loses value, as in defense.py. The score
converts points into win chance: it takes what one more point is worth at that moment.

Not modelled: timeouts, onside kicks, penalties and team strength. Timeouts show up only
through how long plays take on average.
"""
import ctypes
from pathlib import Path
import subprocess
import tempfile

import numpy as np
import torch
from torch import nn

from .data import DEEP, FIELD_GOAL, KICKOFF_START, NO_THROW, PUNT, RUN, SHORT
from .outcomes import features
from .simulator import TO_GO, TO_GOAL, every_state

STEP, BINS, LEAD, HALF = 5, 13, 27, 360
D, S = 2 * LEAD + 1, 4 * TO_GO * TO_GOAL
RAN, MISSED, CAUGHT, LOST, SCORED, KICKED, PUNTED, CHANGED = range(8)
SOON = (120, 300, 600)       # seconds left in the half where the pace changes
WHOLE = 0.9445, 0.478        # extra points and two-point tries, 2020-2024
FLOATS = np.ctypeslib.ndpointer(np.float32, flags="C")


def _build():
    source = Path(__file__).with_name("game.c")
    out = Path(tempfile.gettempdir()) / f"football-game-{source.stat().st_mtime_ns}.so"
    if not out.exists():
        subprocess.run(["cc", "-O3", "-march=native", "-ffast-math", "-fopenmp", "-shared", "-fPIC", "-o", str(out), str(source), "-lm"], check=True)
    return ctypes.CDLL(str(out))


class _World(ctypes.Structure):
    _fields_ = [(n, ctypes.c_void_p) for n in ("p", "fg", "punt", "punt_td", "lost", "lost_td", "clock")] + [
        ("extra", ctypes.c_float), ("two", ctypes.c_float), ("kickoff", ctypes.c_int), ("free_kick", ctypes.c_int)]


# -- score and clock ------------------------------------------------------------
def pressure(score, half_left, second_half):
    """Score and time as twelve numbers, for the coaches' model and the agent."""
    score, left, second = (torch.as_tensor(np.asarray(v), dtype=torch.float32) for v in (score, half_left, second_half))
    game = left + 1800 * (1 - second)
    late, soon = torch.exp(-game / 240), torch.exp(-left / 90)
    return torch.stack([score / 14, torch.tanh(score / 4), (score.abs() <= 3).float(), ((score < 0) & (score >= -8)).float(), second, left / 1800,
                        soon, late, late * torch.tanh(score / 4), late * score / 14, torch.exp(-game / 900) * torch.tanh(score / 7), soon * torch.tanh(score / 4)], -1)


def situation(down, to_go, to_goal, score, half_left, second_half):
    return torch.cat([features(down, to_go, to_goal), pressure(score, half_left, second_half)], 1)


def network(hidden, outputs=5):
    return nn.Sequential(nn.Linear(23, hidden), nn.SiLU(), nn.Linear(hidden, hidden), nn.SiLU(), nn.Linear(hidden, outputs))


def rows(d):
    d = d[d.score_differential.notna() & d.game_half.isin(["Half1", "Half2"])]
    return d, situation(d.down, d.ydstogo, d.yardline_100, d.score_differential, d.half_seconds_remaining, d.game_half == "Half2")


def fit_coaches(d, epochs=20, seed=0, batch=1024, hidden=64):
    """What real coaches call, given the situation, the score and the time."""
    torch.manual_seed(seed)
    d, x = rows(d)
    thrown = d[d.call.isin([SHORT, DEEP])]
    deep = float((thrown.call == DEEP).mean())
    target = np.zeros((len(d), 5), np.float32)
    call = d.call.to_numpy()
    known = call != NO_THROW
    target[np.flatnonzero(known), call[known]] = 1
    target[~known, SHORT], target[~known, DEEP] = 1 - deep, deep
    target, net = torch.tensor(target), network(hidden)
    optimizer = torch.optim.AdamW(net.parameters(), lr=3e-3, weight_decay=1e-3)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs * (len(x) // batch + 1))
    for _ in range(epochs):
        for i in torch.randperm(len(x)).split(batch):
            loss = -(net(x[i]).log_softmax(-1) * target[i]).sum(1).mean()
            optimizer.zero_grad(); loss.backward(); optimizer.step(); schedule.step()
    return net.eval()


def measure_clock(d):
    """Share of plays that use each 5-second step: [half, pace, who leads, result, steps]."""
    d = d[d.seconds.between(0, 90) & d.score_differential.notna() & d.game_half.isin(["Half1", "Half2"])]
    gained = d.yards_gained.fillna(0)
    result = np.select([d.offense_td | d.defense_td, d.call == FIELD_GOAL, d.call == PUNT, d.next_team.notna() & (d.next_team != d.posteam), d.call == RUN, gained == 0, gained > 0],
                       [SCORED, KICKED, PUNTED, CHANGED, RAN, MISSED, CAUGHT], LOST)
    pace = np.digitize(-d.half_seconds_remaining, [-s for s in SOON[::-1]])  # 0 is early, 3 the last two minutes
    who = np.sign(d.score_differential).astype(int) + 1
    half = (d.game_half == "Half2").astype(int)
    steps = np.clip(d.seconds / STEP, 1, BINS - 1.001)
    low, part = steps.astype(int), steps % 1
    out = np.zeros((2, 4, 3, 8, BINS))
    for shift, weight in ((0, 1 - part), (1, part)):
        np.add.at(out, (half, pace, who, result, low + shift), weight)
    # Thin cells borrow from the same result at any score and time.
    whole = out.sum((0, 1, 2), keepdims=True)
    out += 20 * whole / whole.sum(-1, keepdims=True)
    return (out / out.sum(-1, keepdims=True)).astype(np.float32)


class Game:
    def __init__(self, simulator, clock, wear=(0, 0, 0), penalty=.3):
        self.c, self.wear, self.penalty = _build(), np.asarray(wear, np.float32), penalty
        goal = np.arange(TO_GOAL)
        lost, lost_td = np.zeros((3, 100, 100), np.float32), np.zeros((3, 100), np.float32)
        punt, punt_td = np.zeros((100, 100), np.float32), np.zeros(100, np.float32)
        for y in goal[1:]:
            for call in (RUN, SHORT, DEEP):
                start, scored = simulator.turnover_starts(call, y)
                np.add.at(lost[call, y], np.rint(start[scored == 0]).astype(int), 1 / len(start))
                lost_td[call, y] = scored.mean()
            start, scored = simulator._punts[y].T
            np.add.at(punt[y], np.clip(np.rint(start[scored == 0]), 1, 99).astype(int), 1 / len(start))
            punt_td[y] = scored.mean()
        self.parts = dict(p=np.ascontiguousarray(simulator.p, np.float32), fg=np.ascontiguousarray(simulator.make_kick, np.float32), punt=punt, punt_td=punt_td, lost=lost, lost_td=lost_td)
        self.clock = clock

    def _world(self, half, left):
        clock = np.ascontiguousarray(self.clock[half, sum(left <= s for s in SOON)])
        world = _World(**{n: v.ctypes.data for n, v in self.parts.items()}, clock=clock.ctypes.data, extra=WHOLE[0], two=WHOLE[1], kickoff=KICKOFF_START, free_kick=65)
        return world, clock

    @staticmethod
    def times():
        """When policies are refreshed: every step late in a half, less often before that."""
        return [t for t in range(1, HALF + 1) if t <= 24 or (t <= 60 and t % 3 == 0) or t % 12 == 0]

    def play(self, coaches, policy=None, learn=0, watch=None):
        """Solve a game between a side using `policy` and one using `coaches`.

        Both are functions of (seconds left in the half, second half?) that return call shares
        [score, state, call]. With `learn`, the first side instead finds its own best calls.
        Returns its chance of winning from a tied kickoff. `watch(half, step, receives, mine,
        theirs, calls, worth)` is called after every step.
        """
        kick = 10 * TO_GOAL + KICKOFF_START  # 1st and 10 after a kickoff
        lead = np.arange(-LEAD, LEAD + 1)
        final = np.repeat(np.select([lead > 0, lead == 0], [1, .5], 0)[:, None], S, 1).astype(np.float32)
        nothing = np.zeros(3, np.float32)
        ended = {}
        for half in (1, 0):
            cases = [None] if half else [True, False]        # does my side get the ball after halftime?
            mine = {c: [None] * (HALF + 1) for c in cases}
            theirs = {c: [None] * (HALF + 1) for c in cases}
            for c in cases:
                if half:
                    mine[c][0], theirs[c][0] = final, final
                else:
                    my, their = ended["mine"][:, kick], ended["theirs"][:, kick]
                    chance = my if c else 1 - their[::-1]
                    mine[c][0] = np.repeat(chance[:, None], S, 1).astype(np.float32)
                    theirs[c][0] = np.repeat(1 - chance[::-1, None], S, 1).astype(np.float32)
            nodes, mix = self.times(), {}
            for t in range(1, HALF + 1):
                if t == 1 or t - 1 in nodes:
                    node = min(n for n in nodes if n >= t)
                    base = coaches(node * STEP, half)
                    calls = base if policy is None else policy(node * STEP, half)
                world, hold = self._world(half, t * STEP)
                for c in cases:
                    if learn:
                        calls = mix.setdefault(c, base.copy())
                    worth = np.empty((D, S, 5), np.float32) if watch else None
                    new = []
                    for a, b, use, turns, wear, q in ((mine, theirs, calls, learn * (4 if t == 1 else 1), self.wear, worth), (theirs, mine, base, 0, nothing, None)):
                        out = np.empty((D, S), np.float32)
                        later = lambda table: (ctypes.c_void_p * BINS)(None, *[table[c][max(t - k, 0)].ctypes.data for k in range(1, BINS)])
                        self.c.step(ctypes.byref(world), later(a), later(b), base.ctypes.data_as(ctypes.c_void_p), use.ctypes.data_as(ctypes.c_void_p), ctypes.c_int(turns),
                                    ctypes.c_float(self.penalty), wear.ctypes.data_as(ctypes.c_void_p), out.ctypes.data_as(ctypes.c_void_p), None if q is None else q.ctypes.data_as(ctypes.c_void_p))
                        new.append(out)
                    mine[c][t], theirs[c][t] = new
                    if t > BINS:  # nothing looks further back than this
                        mine[c][t - BINS] = theirs[c][t - BINS] = None
                    if watch:
                        watch(half, t, c, new[0], new[1], calls, worth)
            if half:
                ended = {"mine": mine[None][HALF], "theirs": theirs[None][HALF]}
        # Receive the opening kickoff or kick off, equally often.
        return float((mine[False][HALF][LEAD, kick] + 1 - theirs[True][HALF][LEAD, kick]) / 2)


def caller(net, softmax=True):
    """A network's call shares over every score and state, as Game.play wants them."""
    down, to_go, to_goal = every_state()
    spots = features(down, np.maximum(to_go, 1), np.maximum(to_goal, 1))
    lead = np.arange(-LEAD, LEAD + 1)

    def shares(left, half):
        with torch.inference_mode():
            when = pressure(lead, np.full(D, left), np.full(D, half))
            out = [net(torch.cat([spots, w.expand(S, -1)], 1)).softmax(-1) for w in when]
        return np.ascontiguousarray(torch.stack(out).numpy())
    return shares
