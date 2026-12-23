"""What defensive looks do to each call, measured from how real defenses lined up.

A look is how many defenders are in the box (fewer, as many or more than usual against that
formation) and how many safeties are deep (one or two): six in all. A look changes a call in
two ways. It tilts the results, and it changes how often a deep throw is there to be made.

Offenses pick formations that go with the call, and defenses react to formations, so every
fit controls for formation, personnel and season.
"""
import numpy as np
import torch
from torch import nn

from .data import DEEP, NO_THROW, RUN, SHORT
from .outcomes import GAINS, TURNOVER, OutcomeModel, features, log_likelihood, scrimmage_rows

BOXES, SHELLS = ["Light box", "Normal box", "Loaded box"], ["one deep", "two deep"]
LOOKS = [f"{b}, {s}" for b in BOXES for s in SHELLS]
# Results fall in eight groups. A look makes whole groups more or less likely.
EDGES = [-3, 0, 1, 4, 10, 20]
GROUP = np.append(np.digitize(GAINS, EDGES), len(EDGES) + 1)
GROUPS = len(EDGES) + 2


def coded(box, deep):
    """Two numbers for the box and one for the safeties, zero where unknown."""
    box, deep = np.asarray(box), np.asarray(deep)
    return torch.tensor(np.stack([box == 0, box == 2, np.select([deep == 0, deep == 1], [-.5, .5], 0)], 1), dtype=torch.float32)


ALL = coded(np.repeat([0, 1, 2], 2), np.tile([0, 1], 3))


def situation(down, to_go, to_goal):
    """A few plain numbers. Look effects are small, so they get few ways to vary."""
    down, to_go, to_goal = (torch.tensor(np.asarray(v), dtype=torch.float32) for v in (down, to_go, to_goal))
    return torch.stack([torch.ones_like(down), (down >= 3).float(), to_go.clamp(max=20) / 10 - .8, (to_go <= 2).float(), (20 - to_goal).clamp(min=0) / 20], 1)


def controls(d):
    big = np.eye(4)[d.big.to_numpy(int) - 1]
    return torch.tensor(np.column_stack([d.shotgun, big, d.season >= 2023]), dtype=torch.float32)


class LookModel(nn.Module):
    """Results given the situation, formation and look. Only `tilt` is used afterwards."""

    def __init__(self, hidden=64):
        super().__init__()
        self.trunk = nn.Sequential(nn.Linear(17, hidden), nn.SiLU(), nn.Linear(hidden, hidden), nn.SiLU())
        self.heads = nn.Linear(hidden, 3 * (TURNOVER + 1))
        self.effect = nn.Parameter(torch.zeros(3, 5, 3, GROUPS))      # call, situation, look, result group
        self.reach = nn.Sequential(nn.Linear(17, 32), nn.SiLU(), nn.Linear(32, 1))
        self.take = nn.Parameter(torch.zeros(5, 3))                   # what a look does to the odds of a deep throw

    def tilt(self, s, look):
        return torch.einsum("bs,bl,cslg->bcg", s, look, self.effect)[..., torch.tensor(GROUP)]

    def forward(self, x, s, look):
        return (self.heads(self.trunk(x)).view(-1, 3, TURNOVER + 1) + self.tilt(s, look)).log_softmax(-1)

    def deep_odds(self, x, s, look):
        return self.reach(x)[:, 0] + torch.einsum("bs,bl,sl->b", s, look, self.take)


def rows(d):
    base = scrimmage_rows(d)
    # scrimmage_rows lists thrown and run plays first, then sacks twice, as short and as deep.
    known, lost = np.flatnonzero(d.call.to_numpy() != NO_THROW), np.flatnonzero(d.call.to_numpy() == NO_THROW)
    order = np.concatenate([known, lost, lost])
    extra = lambda t: t[torch.tensor(order)]
    x = torch.cat([base[0], extra(controls(d))], 1)
    return x, extra(situation(d.down, d.ydstogo, d.yardline_100)), extra(coded(d.box, d.deep)), *base[1:]


def fit(d, epochs=20, seed=0, batch=1024, looks=True, ridge=3e-3):
    torch.manual_seed(seed)
    x, s, look, call, result, at_least, weight = rows(d)
    look = look if looks else torch.zeros_like(look)
    model = LookModel()
    small = [model.effect, model.take]
    rest = [p for n, p in model.named_parameters() if n not in ("effect", "take")]
    optimizer = torch.optim.AdamW([{"params": rest, "weight_decay": 1e-3}, {"params": small, "weight_decay": 0}], lr=3e-3)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs * (len(x) // batch + 1))
    thrown = (call != RUN) & (weight == 1)
    for _ in range(epochs):
        for i in torch.randperm(len(x)).split(batch):
            fitness = (log_likelihood(model(x[i], s[i], look[i]), call[i], result[i], at_least[i]) * weight[i]).sum() / weight[i].sum()
            t = i[thrown[i]]
            deep = nn.functional.binary_cross_entropy_with_logits(model.deep_odds(x[t], s[t], look[t]), (call[t] == DEEP).float())
            loss = -fitness + deep + ridge * (model.effect.square().sum() + model.take.square().sum())
            optimizer.zero_grad(); loss.backward(); optimizer.step(); schedule.step()
    return model.eval()


@torch.inference_mode()
def score(model, d, looks=True):
    """Held-out loss for the results of each call and for whether a pass goes deep."""
    x, s, look, call, result, at_least, weight = rows(d)
    look = look if looks else torch.zeros_like(look)
    fitness = log_likelihood(model(x, s, look), call, result, at_least) * weight
    out = [float(-fitness[call == c].sum() / weight[call == c].sum()) for c in (RUN, SHORT, DEEP)]
    t = (call != RUN) & (weight == 1)
    return out + [float(nn.functional.binary_cross_entropy_with_logits(model.deep_odds(x[t], s[t], look[t]), (call[t] == DEEP).float()))]
