"""A model of how 13 players move together on a pass play.

Each tenth of a second every player looks at every other player, updates a memory, and
chooses an acceleration. Positions follow from that, so motion is smooth by design and
players react to each other. The same network does two jobs:

* finish a real play from the moment of the throw (how it is graded), and
* play out a whole down from a formation, a set of routes and a pass (how the replay uses it).

Defenders are not told where the ball is going until it is thrown.
"""
import torch
from torch import nn

from .data import ROUTES, SECONDS

WIDTH, HEADS = 80, 4
TOP_SPEED = 10.5  # yards per second


class MovementModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.role, self.group, self.route = nn.Embedding(4, 16), nn.Embedding(7, 16), nn.Embedding(ROUTES + 1, 24)
        self.enter = nn.Sequential(nn.Linear(18 + 56, WIDTH), nn.SiLU(), nn.Linear(WIDTH, WIDTH))
        self.pair = nn.Sequential(nn.Linear(7, 24), nn.SiLU())
        self.lean, self.near = nn.Linear(24, HEADS), nn.Linear(24, WIDTH)
        self.query, self.key, self.value = nn.Linear(WIDTH, WIDTH), nn.Linear(WIDTH, WIDTH), nn.Linear(WIDTH, WIDTH)
        self.mix = nn.Sequential(nn.LayerNorm(WIDTH), nn.Linear(WIDTH, WIDTH), nn.SiLU())
        self.memory = nn.GRUCell(WIDTH, WIDTH)
        self.leave = nn.Sequential(nn.Linear(2 * WIDTH, WIDTH), nn.SiLU(), nn.Linear(WIDTH, 2))
        nn.init.zeros_(self.leave[-1].weight); nn.init.zeros_(self.leave[-1].bias)

    def who(self, play):
        return torch.cat([self.role(play["role"].clamp(min=0)), self.group(play["group"]), self.route(play["route"])], -1)

    def step(self, place, pace, memory, who, play, to_throw, to_land):
        """Accelerations for one frame. `to_throw` and `to_land` are seconds, per play."""
        b, a, _ = place.shape
        thrown = (to_throw <= 0).float()[:, None]
        offense = (play["role"] < 3).float()
        knows = torch.maximum(thrown, (play["role"] <= 1).float())  # passer and target know the plan
        ball = play["land"][:, None] - place
        clock = to_land.clamp(min=.1)[:, None]
        need = ball / clock[..., None]
        own = torch.cat([
            place / 20, pace / 8, (place - play["start"]) / 15, (ball / 20) * knows[..., None], (need / 10).clamp(-2, 2) * knows[..., None],
            (ball.norm(dim=-1, keepdim=True) / 20) * knows[..., None], thrown.expand(b, a)[..., None],
            (to_throw[:, None] * offense)[..., None] / 3, (to_land[:, None] * knows)[..., None] / 3,
            (play["edge"][:, None] - place[..., 1:]) / 25, ((play["back"][:, None] - place[..., 0]) / 25).clamp(max=1)[..., None], ((play["age"])[:, None].expand(b, a) / 3)[..., None]], -1)
        x = self.enter(torch.cat([own, who], -1)) + memory

        gap = place[:, None] - place[:, :, None]
        drift = pace[:, None] - pace[:, :, None]
        far = gap.norm(dim=-1, keepdim=True)
        same = (offense[:, None] == offense[:, :, None]).float()[..., None]
        pair = self.pair(torch.cat([gap / 15, drift / 8, far / 15, torch.exp(-far / 3), same], -1))
        q = self.query(x).view(b, a, HEADS, -1).transpose(1, 2)
        k = self.key(x).view(b, a, HEADS, -1).transpose(1, 2)
        weight = q @ k.transpose(-1, -2) / q.shape[-1] ** .5 + self.lean(pair).permute(0, 3, 1, 2)
        weight = weight.masked_fill(~play["present"][:, None, None], -1e9).softmax(-1)
        v = self.value(x).view(b, a, HEADS, -1).transpose(1, 2)
        seen = (weight @ v).transpose(1, 2).reshape(b, a, -1) + self.near((weight.mean(1)[..., None] * pair).sum(2))
        memory = self.memory(self.mix(x + seen).reshape(b * a, -1), memory.reshape(b * a, -1)).view(b, a, -1)
        return self.leave(torch.cat([memory, x], -1)) * 6, memory

    def start(self, play):
        b, a = play["role"].shape
        return torch.zeros(b, a, WIDTH)

    @staticmethod
    def move(place, pace, push):
        fresh = pace + push * SECONDS
        speed = fresh.norm(dim=-1, keepdim=True)
        fresh = fresh * (TOP_SPEED / speed.clamp(min=TOP_SPEED))
        return place + (pace + fresh) / 2 * SECONDS, fresh
