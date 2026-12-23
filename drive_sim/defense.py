"""A defense that adjusts to the offense it faces, in two ways.

It picks its look. Both sides act at once: the defense knows how often this offense makes
each call in this situation, but not which call is coming, and mixes the six looks in looks.py.

It studies film. A call loses value in proportion to how much more often than coaches the
offense makes it. film.py measures how fast from real teams' last four games.

With real defenses' own mix of looks this is exactly the simulator the agent was trained in,
so any drop in a policy's value is the defense adjusting to it.
"""
import copy

import numpy as np
import torch
from torch import nn

from . import looks
from .data import DEEP, RUN, SHORT
from .outcomes import TURNOVER, features
from .simulator import SHAPE, every_state

EASE = .02  # the offense learns the cost of overuse as a ramp, so training settles
RARE = .03  # looks real defenses use less than this in a situation are not on the menu


def look_network():
    """P(box), then P(two deep) for each box."""
    return nn.Sequential(nn.Linear(11, 32), nn.SiLU(), nn.Linear(32, 6))


def split(out):
    box, deep = out[:, :3].softmax(-1), out[:, 3:].sigmoid()
    return torch.stack([box * (1 - deep), box * deep], -1).flatten(1)


def fit_real(d, epochs=12, seed=0, batch=1024):
    """How often real defenses show each look. Coverage is only charted on passes, but the
    defense does not know the call when it lines up, so passes speak for runs too."""
    torch.manual_seed(seed)
    x, box = features(d.down, d.ydstogo, d.yardline_100), torch.tensor(d.box.to_numpy())
    deep = torch.tensor(d.deep.to_numpy(), dtype=torch.float32)
    net = look_network()
    optimizer = torch.optim.AdamW(net.parameters(), lr=3e-3, weight_decay=1e-3)
    for _ in range(epochs):
        for i in torch.randperm(len(x)).split(batch):
            out, seen = net(x[i]), deep[i] >= 0
            loss = nn.functional.cross_entropy(out[:, :3], box[i])
            loss = loss + nn.functional.binary_cross_entropy_with_logits(out[seen].gather(1, 3 + box[i][seen][:, None])[:, 0], deep[i][seen])
            optimizer.zero_grad(); loss.backward(); optimizer.step()
    return net.eval()


class Contest:
    """The drive simulator with a defense that chooses its look."""

    def __init__(self, simulator, look_model, real_net, coaches, film=(0, 0, 0)):
        self.sim, self.film = simulator, np.asarray(film, float)
        self.normal = self.share(coaches.reshape(-1, 5))
        down, to_go, to_goal = every_state()
        clean = down, np.maximum(to_go, 1), np.maximum(to_goal, 1)
        n = len(down)
        with torch.inference_mode():
            real = split(real_net(features(*clean))).double().numpy()
            s = looks.situation(*clean)
            tilt = torch.stack([look_model.tilt(s, looks.ALL[k].expand(n, 3)) for k in range(6)], 1).double().numpy()
            take = torch.stack([torch.einsum("bs,l,sl->b", s, looks.ALL[k], look_model.take) for k in range(6)], 1).double().numpy()
        self.menu = real >= RARE
        self.real = np.where(self.menu, real, 0)
        self.real /= self.real.sum(1, keepdims=True)
        # Results under each look, scaled so real defenses' mix gives back the simulator's own results.
        p = simulator.p[:, None] * np.exp(tilt)
        for _ in range(12):
            p *= (simulator.p / np.maximum(np.einsum("sl,slag->sag", self.real, p), 1e-12))[:, None]
            p /= p.sum(-1, keepdims=True)
        self.p = p.astype(np.float32)
        # How often a planned deep throw is there, against 1 on average.
        c = coaches.reshape(-1, 5)
        share = np.clip(c[:, DEEP] / (c[:, SHORT] + c[:, DEEP]), 1e-3, .6)
        odds = (share / (1 - share))[:, None] * np.exp(take)
        reach = odds / (1 + odds)
        self.reach = reach / (self.real * reach).sum(1, keepdims=True)

    @staticmethod
    def share(policy):
        """Run, short and deep as a share of plays with the offense on the field."""
        return policy[:, :3] / np.maximum(policy[:, :3].sum(1, keepdims=True), 1e-9)

    def studied(self, policy):
        """Points each call loses because the defense has seen too much of it."""
        return self.film * np.maximum(self.share(policy) - self.normal, 0)

    def payoff(self, v):
        """Value of (run, short, deep) against each look before film study, and of the two kicks."""
        sim = self.sim
        future = np.where(sim.ends, sim.reward, v[sim.next]).astype(np.float32)
        a = np.einsum("slag,sg->sla", self.p[..., :TURNOVER], future, optimize=True) + self.p[..., TURNOVER] * sim.turnover_value[:, None]
        # Deep throws that are not there become short ones.
        a[..., DEEP] = self.reach * a[..., DEEP] + (1 - self.reach) * a[..., SHORT]
        return a.astype(float), sim.kick_value

    def respond(self, hurt, caution):
        """The defense's mix, given what each look gives up. `caution` is what it costs, in
        points per nat, to stray from what real defenses do; at zero it just takes the best."""
        if caution is None:
            return self.real
        if caution == 0:
            return np.eye(6)[np.where(self.menu, hurt, np.inf).argmin(1)]
        z = np.where(self.menu, np.log(np.maximum(self.real, 1e-12)) - hurt / caution, -np.inf)
        z = np.exp(z - z.max(1, keepdims=True))
        return z / z.sum(1, keepdims=True)

    def _loop(self, step, tolerance=1e-6, limit=300):
        v = np.zeros(len(self.real))
        for _ in range(limit):
            new = step(v)
            if np.abs(new - v)[self.sim.valid.ravel()].max() < tolerance:
                break
            v = new
        return new

    def counter(self, policy, caution):
        """The defense's best answer to a fixed offense."""
        policy = policy.reshape(-1, 5)
        snap = np.maximum(policy[:, :3].sum(1), 1e-9)  # it can see when the kicking team is on
        found, studied = {}, self.studied(policy)[:, None]

        def step(v):
            a, kick = self.payoff(v)
            a = a - studied
            gives = np.einsum("sla,sa->sl", a, policy[:, :3])
            mix = found["mix"] = self.respond(gives / snap[:, None], caution)
            cost = 0 if not caution else caution * (mix * np.log(np.maximum(mix, 1e-12) / np.maximum(self.real, 1e-12))).sum(1) * snap
            return (gives * mix).sum(1) + (kick * policy[:, 3:]).sum(1) + cost
        self._loop(step)
        return found["mix"]

    def evaluate(self, policy, defense):
        """Exact value of an offense against a defense, by state."""
        policy = policy.reshape(-1, 5)
        studied = self.studied(policy)

        def step(v):
            a, kick = self.payoff(v)
            return ((np.einsum("sla,sl->sa", a, defense) - studied) * policy[:, :3]).sum(1) + (kick * policy[:, 3:]).sum(1)
        return self._loop(step).reshape(SHAPE)

    def settle(self, coaches, penalty, caution):
        """Both sides adjust until neither gains by changing. Returns offense and defense.

        The offense knows it is being studied, so it counts what one more deep pass costs all
        of its deep passes. `penalty` keeps it near coaches where the data runs thin.
        """
        base = coaches.reshape(-1, 5)
        prior = np.log(base + 1e-9)
        now = {"offense": base.copy(), "defense": self.real.copy()}
        kl = lambda p, q: (p * np.log(np.maximum(p, 1e-12) / np.maximum(q, 1e-12))).sum(1)

        def step(v):
            raw, kick = self.payoff(v)
            for _ in range(20):  # move part of the way each time, or the two sides chase each other
                worth = np.einsum("sla,sl->sa", raw, now["defense"]) - self.studied(now["offense"]) - self.crowding(now["offense"])
                z = prior + np.concatenate([worth, kick], 1) / penalty
                z = np.exp(z - z.max(1, keepdims=True))
                now["offense"] = .9 * now["offense"] + .1 * z / z.sum(1, keepdims=True)
                a = raw - self.studied(now["offense"])[:, None]
                snap = np.maximum(now["offense"][:, :3].sum(1), 1e-9)
                hurt = np.einsum("sla,sa->sl", a, now["offense"][:, :3]) / snap[:, None]
                now["defense"] = .9 * now["defense"] + .1 * self.respond(hurt, caution)
            q = np.concatenate([np.einsum("sla,sl->sa", a, now["defense"]), kick], 1)
            return (q * now["offense"]).sum(1) - penalty * kl(now["offense"], base) + caution * kl(now["defense"], self.real) * snap
        self._loop(step)
        return now["offense"].reshape(*SHAPE, 5), now["defense"]

    def crowding(self, policy):
        """What making a call a little more often costs the times it was already being made."""
        share = self.share(policy)
        cost = self.film * share * np.clip((share - self.normal) / EASE, 0, 1)
        return cost - (cost * share).sum(1, keepdims=True)

    def against(self, policy, defense):
        """The plain simulator with this defense's results built in, and what film study costs
        each call. Training samples drives from it."""
        sim = copy.copy(self.sim)
        p = np.einsum("slag,sl->sag", self.p, defense)
        there = self.p[:, :, DEEP] * self.reach[..., None] + self.p[:, :, SHORT] * (1 - self.reach)[..., None]
        p[:, DEEP] = np.clip(np.einsum("slg,sl->sg", there, defense), 0, None)
        sim.p = p / p.sum(-1, keepdims=True)
        sim.__dict__.pop("cdf", None)
        return sim, np.pad(self.studied(policy) + self.crowding(policy), ((0, 0), (0, 2)))
