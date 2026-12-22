"""A learned model of what one call does: P(result | down, distance, field position, call).

The result is a single categorical: a net gain from -20 to 99 yards, or a turnover.
One joint distribution means an incompletion is just a gain of zero, so it can never be
counted twice. A touchdown only shows that the gain was *at least* the distance to the
goal line, so it enters the loss as that tail probability.
"""
import numpy as np
import pandas as pd
import torch
from torch import nn

from .data import DEEP, NO_THROW, RUN, SHORT

LOW, HIGH = -20, 99
GAINS = np.arange(LOW, HIGH + 1)
TURNOVER = len(GAINS)
MAX_TO_GO = 30


def features(down, to_go, to_goal):
    down, to_go, to_goal = (torch.tensor(np.asarray(v), dtype=torch.float32) for v in (down, to_go, to_goal))
    to_go = to_go.clamp(max=MAX_TO_GO)
    return torch.stack([down == 1, down == 2, down == 3, down == 4, to_go / 10, torch.log1p(to_go) / 3,
                        to_go <= 2, to_goal / 100, torch.log1p(to_goal) / 4.6, to_go >= to_goal,
                        (20 - to_goal).clamp(min=0) / 20], 1).float()


class OutcomeModel(nn.Module):
    def __init__(self, hidden=64):
        super().__init__()
        self.trunk = nn.Sequential(nn.Linear(11, hidden), nn.SiLU(), nn.Linear(hidden, hidden), nn.SiLU())
        self.heads = nn.Linear(hidden, 3 * (TURNOVER + 1))

    def forward(self, x):
        return self.heads(self.trunk(x)).view(-1, 3, TURNOVER + 1).log_softmax(-1)


def scrimmage_rows(d):
    """Rows of (features, call, result, touchdown distance, weight).

    Sacks and scrambles have no recorded depth. They are shared between short and deep in
    proportion to how often each is thrown in that situation, so both calls carry the same
    pressure risk. Deep calls probably carry more, which the public data cannot show.
    """
    thrown = d[d.call.isin([SHORT, DEEP])]
    bucket = lambda t: (t.down.clip(upper=3) * 100 + np.digitize(t.ydstogo, [3, 7, 11]) * 10 + np.digitize(t.yardline_100, [11, 21, 51]))
    deep_share = (thrown.call == DEEP).groupby(bucket(thrown)).mean()
    parts = [d[d.call.isin([RUN, SHORT, DEEP])].assign(weight=1.0)]
    lost = d[d.call == NO_THROW]
    share = bucket(lost).map(deep_share).fillna((thrown.call == DEEP).mean())
    parts += [lost.assign(call=SHORT, weight=1 - share), lost.assign(call=DEEP, weight=share)]
    rows = pd.concat(parts, ignore_index=True)
    result = np.where(rows.turnover, TURNOVER, rows.yards_gained.clip(LOW, HIGH) - LOW).astype(int)
    at_least = np.where(rows.offense_td, rows.yardline_100 - LOW, -1).astype(int)
    return (features(rows.down, rows.ydstogo, rows.yardline_100), torch.tensor(rows.call.to_numpy(), dtype=torch.long),
            torch.tensor(result), torch.tensor(at_least), torch.tensor(rows.weight.to_numpy(), dtype=torch.float32))


def log_likelihood(log_p, call, result, at_least):
    log_p = log_p[torch.arange(len(call)), call]
    exact = log_p.gather(1, result[:, None])[:, 0]
    scored = at_least >= 0
    if scored.any():
        tail = torch.arange(TURNOVER + 1)[None] >= at_least[scored][:, None]
        tail[:, TURNOVER] = False
        exact = exact.clone()
        exact[scored] = log_p[scored].masked_fill(~tail, -torch.inf).logsumexp(1)
    return exact


def fit(d, epochs=30, seed=0, batch=1024, check=None):
    torch.manual_seed(seed)
    x, call, result, at_least, weight = scrimmage_rows(d)
    model = OutcomeModel()
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-3)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs * (len(x) // batch + 1))
    for epoch in range(epochs):
        for i in torch.randperm(len(x)).split(batch):
            log_p = model(x[i])
            # Penalize jagged neighbouring gains a little: 120 bins are sparse in the tail.
            smooth = (log_p[..., :TURNOVER].diff(n=2, dim=-1)[..., 30:] ** 2).mean()
            loss = -(log_likelihood(log_p, call[i], result[i], at_least[i]) * weight[i]).sum() / weight[i].sum() + .02 * smooth
            optimizer.zero_grad(); loss.backward(); optimizer.step(); schedule.step()
        if check is not None and epoch % 5 == 4:
            print(f"epoch {epoch + 1}: held-out loss {score(model, check):.4f}", flush=True)
    return model.eval()


@torch.inference_mode()
def score(model, d):
    x, call, result, at_least, weight = scrimmage_rows(d)
    return float(-(log_likelihood(model(x), call, result, at_least) * weight).sum() / weight.sum())


def coach_network():
    return nn.Sequential(nn.Linear(11, 64), nn.SiLU(), nn.Linear(64, 64), nn.SiLU(), nn.Linear(64, 5))


def fit_coaches(d, epochs=20, seed=0, batch=1024):
    """What real coaches call: P(call | situation) over the five calls."""
    torch.manual_seed(seed)
    thrown = d[d.call.isin([SHORT, DEEP])]
    deep_share = float((thrown.call == DEEP).mean())
    x = features(d.down, d.ydstogo, d.yardline_100)
    target = np.zeros((len(d), 5), np.float32)
    call = d.call.to_numpy()
    known = call != NO_THROW
    target[np.flatnonzero(known), call[known]] = 1
    target[~known, SHORT], target[~known, DEEP] = 1 - deep_share, deep_share
    target = torch.tensor(target)
    net = coach_network()
    optimizer = torch.optim.AdamW(net.parameters(), lr=3e-3, weight_decay=1e-3)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs * (len(x) // batch + 1))
    for _ in range(epochs):
        for i in torch.randperm(len(x)).split(batch):
            loss = -(net(x[i]).log_softmax(-1) * target[i]).sum(1).mean()
            optimizer.zero_grad(); loss.backward(); optimizer.step(); schedule.step()
    return net.eval()
