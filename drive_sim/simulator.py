"""A drive simulator with an exact solution.

Reward is net expected points: what the drive scores, minus what the field position it
hands over is worth to the other team. The state is (down, yards to go, yards to goal),
so there are few enough states to solve the game exactly and grade any policy against it.

Not modelled: clock, score, penalties, opponent strength and play-by-play tendencies.
"""
import numpy as np
import torch

from .data import (DEEP, FIELD_GOAL, KICKOFF_START, NO_THROW, PUNT, RUN, SHORT, TD_POINTS, first_down_value)
from .outcomes import GAINS, LOW, MAX_TO_GO, TURNOVER, features

DOWNS, TO_GO, TO_GOAL = 4, MAX_TO_GO + 1, 100
START = (1, 10, 75)
SHAPE = (DOWNS, TO_GO, TO_GOAL)


def _kick_curve(d):
    """Chance of a made kick by distance, from a logistic fit to attempts."""
    kicks = d[(d.call == FIELD_GOAL) & d.kick_distance.notna()]
    x = torch.tensor((kicks.kick_distance.to_numpy() - 40) / 10, dtype=torch.float64)
    y = torch.tensor((kicks.field_goal_result == "made").to_numpy(), dtype=torch.float64)
    far = lambda v: np.maximum(v - 1.6, 0) if isinstance(v, np.ndarray) else (v - 1.6).clamp(min=0)
    X = torch.stack([torch.ones_like(x), x, far(x)], 1)  # accuracy falls faster past 56 yards
    w = torch.zeros(3, dtype=torch.float64)
    for _ in range(25):  # Newton steps
        p = torch.sigmoid(X @ w)
        w = w + torch.linalg.solve(X.T @ (X * (p * (1 - p))[:, None]) + 1e-6 * torch.eye(3), X.T @ (y - p))
    distance = np.arange(TO_GOAL) + 18.0
    z = (np.clip(distance, 18, 66) - 40) / 10
    p = 1 / (1 + np.exp(-(w[0].item() + w[1].item() * z + w[2].item() * far(z))))
    # Teams only try very long kicks when they trust the kicker, so do not extrapolate past 66.
    return np.where(distance > 66, 0.0, p)


def _punt_sample(punts, y):
    """Where the opponent starts after punts from about here, and whether they scored."""
    near = punts[(punts.yardline_100 - y).abs() <= 3]
    if y < 33 or len(near) < 60:  # nobody punts here: call it a touchback
        return np.array([[80.0, 0.0]])
    return np.stack([near.next_start.fillna(0), near.defense_td.astype(float)], 1)


def soft_value(q, log_prior, penalty):
    z = log_prior + q / penalty
    top = z.max(1, keepdims=True)
    return penalty * (top[:, 0] + np.log(np.exp(z - top).sum(1)))


def near_policy(q, log_prior, penalty):
    z = log_prior + q / penalty
    p = np.exp(z - z.max(1, keepdims=True))
    return p / p.sum(1, keepdims=True)


def every_state():
    """Down, yards to go and yards to goal for the whole table, in index order."""
    return tuple(g.ravel() for g in np.meshgrid(np.arange(1, 5), np.arange(TO_GO), np.arange(TO_GOAL), indexing="ij"))


def table(net):
    """Run a network that takes `features` over every state."""
    down, to_go, to_goal = every_state()
    with torch.inference_mode():
        return net(features(down, np.maximum(to_go, 1), np.maximum(to_goal, 1))).double().numpy().reshape(*SHAPE, -1)


class DriveSimulator:
    """`parts` holds everything measured from data except the outcome model itself."""

    def __init__(self, model, parts):
        self.value_for_opponent, self.make_kick = parts["value"], parts["kick"]
        self._changes = {c: parts[f"change{c}"] for c in (RUN, SHORT, DEEP)}
        edges = parts["punt_edges"]
        self._punts = [parts["punts"][a:b] for a, b in zip(edges[:-1], edges[1:])]
        self.parts = parts
        self._tables(model)

    @classmethod
    def from_plays(cls, model, plays):
        parts = {"value": first_down_value(plays), "kick": _kick_curve(plays)}
        for call in (RUN, SHORT, DEEP):
            # Fumbles on sacks and scrambles belong to either kind of pass.
            kinds = [call] if call == RUN else [call, NO_THROW]
            lost = plays[plays.turnover & plays.call.isin(kinds)]
            lost = lost[lost.defense_td | (lost.next_start.notna() & (lost.next_team != lost.posteam))]
            shift = np.where(lost.defense_td, 0, lost.next_start.fillna(0) - (100 - lost.yardline_100))
            parts[f"change{call}"] = np.stack([shift, lost.defense_td.to_numpy(float), (lost.interception != 1).to_numpy(float)], 1)
        punts = plays[(plays.call == PUNT) & (plays.defense_td | (plays.next_start.notna() & (plays.next_team != plays.posteam)))]
        samples = [_punt_sample(punts, y) for y in range(TO_GOAL)]
        parts["punts"] = np.concatenate(samples)
        parts["punt_edges"] = np.cumsum([0] + [len(x) for x in samples])
        return cls(model, parts)

    # -- what the opponent gets ------------------------------------------------
    def handover(self, start):
        return -self.value_for_opponent[np.clip(np.rint(start).astype(int), 1, 99)]

    @property
    def after_score(self):
        return float(self.handover(np.array(KICKOFF_START)))

    def turnover_starts(self, call, to_goal):
        """Opponent yards to goal after a turnover, and whether it was returned for a score."""
        shift, scored = self._changes[call][:, :2].T
        return np.clip(shift + 100 - to_goal, 1, 99), scored

    def _change_value(self, starts, scored):
        return np.where(scored > 0, -TD_POINTS - self.after_score, self.handover(starts))

    # -- exact tables ----------------------------------------------------------
    def _tables(self, model):
        down, to_go, to_goal = every_state()
        with torch.inference_mode():
            p = model(features(down, np.maximum(to_go, 1), np.maximum(to_goal, 1))).exp().double().numpy()
        self.valid = ((to_go >= 1) & (to_goal >= 1) & (to_go <= to_goal)).reshape(SHAPE)
        n = len(down)
        gain = np.broadcast_to(GAINS, (n, len(GAINS)))
        after = to_goal[:, None] - gain
        first = (gain >= to_go[:, None])
        next_down = np.where(first, 1, down[:, None] + 1)
        next_goal = np.clip(after, 1, 99)
        next_go = np.where(first, np.minimum(10, next_goal), np.clip(to_go[:, None] - gain, 1, MAX_TO_GO))
        next_go = np.minimum(next_go, next_goal)
        self.touchdown, self.safety = after <= 0, after >= 100
        self.on_downs = ~self.touchdown & ~self.safety & (next_down > 4)
        self.ends = self.touchdown | self.safety | self.on_downs
        self.next = np.where(self.ends, 0, (np.minimum(next_down, 4) - 1) * TO_GO * TO_GOAL + next_go * TO_GOAL + next_goal)
        self.reward = np.select([self.touchdown, self.safety, self.on_downs],
                                [TD_POINTS + self.after_score, -2 + self.handover(np.array(65)), self.handover(100 - next_goal)], 0.0)
        self.p = p
        change = np.stack([[self._change_value(*self.turnover_starts(c, y)).mean() for c in (RUN, SHORT, DEEP)] for y in range(TO_GOAL)])
        self.turnover_value = change[to_goal]
        miss = self.handover(np.minimum(100 - (np.arange(TO_GOAL) + 7), 80))
        kick = self.make_kick * (3 + self.after_score) + (1 - self.make_kick) * miss
        punt = np.array([self._change_value(*s.T).mean() for s in self._punts])
        self.kick_value = np.stack([kick, punt], 1)[to_goal]

    def backup(self, v):
        """Q for every state and call, given the value of every state."""
        future = np.where(self.ends, self.reward, v.ravel()[self.next])
        play = np.einsum("sag,sg->sa", self.p[..., :TURNOVER], future) + self.p[..., TURNOVER] * self.turnover_value
        return np.concatenate([play, self.kick_value], 1)

    def solve(self, tolerance=1e-7):
        """Q for the best unrestricted policy."""
        return self._iterate(lambda q: q.max(1), tolerance)

    def solve_near(self, coaches, penalty, tolerance=1e-7):
        """Q and call probabilities for the best policy that pays to differ from `coaches`.

        The cost is penalty * KL(policy || coaches), in points. The optimum has a closed form:
        coaches' probabilities reweighted by exp(Q / penalty).
        """
        prior = np.log(np.asarray(coaches).reshape(-1, 5) + 1e-9)
        q = self._iterate(lambda q: soft_value(q, prior, penalty), tolerance)
        return q, near_policy(q.reshape(-1, 5), prior, penalty).reshape(*SHAPE, 5)

    def _iterate(self, value, tolerance):
        v = np.zeros(self.next.shape[0])
        while True:
            q = self.backup(v)
            new = value(q)
            if np.abs(new - v).max() < tolerance:
                return q.reshape(*SHAPE, 5)
            v = new

    def evaluate(self, policy, tolerance=1e-7):
        """Exact value of a policy given as call indices, or as call probabilities."""
        policy = np.asarray(policy)
        weights = np.eye(5)[policy.ravel()] if policy.shape == SHAPE else policy.reshape(-1, 5)
        v = np.zeros(self.next.shape[0])
        while True:
            new = (self.backup(v) * weights).sum(1)
            if np.abs(new - v).max() < tolerance:
                return new.reshape(SHAPE)
            v = new

    # -- sampling --------------------------------------------------------------
    def index(self, down, to_go, to_goal):
        return (down - 1) * TO_GO * TO_GOAL + np.minimum(to_go, MAX_TO_GO) * TO_GOAL + to_goal

    def sample(self, state, call, rng):
        """Play many states at once. Returns next state index, reward and done."""
        reward, done, following = np.zeros(len(state)), np.ones(len(state), bool), np.zeros(len(state), int)
        to_goal = state % TO_GOAL
        play = call < 3
        if play.any():
            s, c = state[play], call[play]
            if not hasattr(self, "cdf"):
                self.cdf = np.cumsum(self.p, -1, dtype=np.float64).astype(np.float32)
            g = np.minimum((self.cdf[s, c] < rng.random(len(s), dtype=np.float32)[:, None]).sum(1), TURNOVER)
            lost, k = g == TURNOVER, np.minimum(g, TURNOVER - 1)
            r, e, f = self.reward[s, k].copy(), self.ends[s, k] | lost, self.next[s, k]
            for i in np.flatnonzero(lost):
                starts, scored = self.turnover_starts(c[i], s[i] % TO_GOAL)
                j = rng.integers(len(starts))
                r[i] = self._change_value(starts[j:j + 1], scored[j:j + 1])[0]
            reward[play], done[play], following[play] = r, e, f
        kick = np.flatnonzero(call == FIELD_GOAL)
        if len(kick):
            good = rng.random(len(kick)) < self.make_kick[to_goal[kick]]
            reward[kick] = np.where(good, 3 + self.after_score, self.handover(np.minimum(100 - (to_goal[kick] + 7), 80)))
        for i in np.flatnonzero(call == PUNT):
            s = self._punts[to_goal[i]]
            reward[i] = self._change_value(*s[rng.integers(len(s))][None].T)[0]
        return following, reward, done

    def step(self, spot, call, rng):
        """Play one down. `result` is how it ended the drive, or None with the `next` spot."""
        down, to_go, to_goal = spot
        play = {"yards": 0, "points": 0, "result": None}
        if call == FIELD_GOAL:
            good = play["good"] = bool(rng.random() < self.make_kick[to_goal])
            play["points"], play["result"] = (3, "field goal") if good else (0, "missed field goal")
            return play
        if call == PUNT:
            start_at, scored = self._punts[to_goal][rng.integers(len(self._punts[to_goal]))]
            play["opponentStart"], play["result"] = int(start_at), "punt returned for a touchdown" if scored else "punt"
            return play
        s = self.index(down, to_go, to_goal)
        g = min(int((np.cumsum(self.p[s, call]) < rng.random()).sum()), TURNOVER)
        if g == TURNOVER:
            starts, scored = self.turnover_starts(call, to_goal)
            j = rng.integers(len(starts))
            play["opponentStart"] = int(starts[j])
            play["turnover"] = "fumble" if self._changes[call][j, 2] else "interception"
            play["result"] = "returned for a touchdown" if scored[j] else play["turnover"]
            return play
        play["yards"] = int(min(GAINS[g], to_goal))
        if self.touchdown[s, g]:
            play["points"], play["result"] = 7, "touchdown"
        elif self.safety[s, g]:
            play["result"] = "safety"
        elif self.on_downs[s, g]:
            play["result"] = "turnover on downs"
        else:
            following = int(self.next[s, g])
            play["next"] = following // (TO_GO * TO_GOAL) + 1, following // TO_GOAL % TO_GO, following % TO_GOAL
        return play

    def drive(self, choose, rng, start=START, limit=40):
        """Play one drive and describe every play. `choose` maps (down, to_go, to_goal) to a call."""
        spot, plays = start, []
        for _ in range(limit):
            call = int(choose(*spot))
            play = self.step(spot, call, rng)
            points, result = play.pop("points"), play.pop("result")
            following = play.pop("next", None)
            plays.append({"down": spot[0], "toGo": spot[1], "yardsToGoal": spot[2], "action": call, **play})
            if result:
                return {"result": result, "points": points, "plays": plays}
            spot = following
        return {"result": "play limit", "points": 0, "plays": plays}
