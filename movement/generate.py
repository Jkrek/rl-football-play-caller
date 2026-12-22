"""Let the movement model act out the pass plays in docs/drives.json.

    python -m movement.generate

The recorded result fixes the call, the gain and whether the pass was caught. For each
play this draws many plausible versions (who is targeted, where the ball goes, which
routes the others run), plays each one out with the model, and keeps the version whose
separation at the catch best fits the result. The players' paths are the model's own.
"""
import json
from pathlib import Path

import numpy as np
import torch

from .data import AFTER, BEFORE, PLAYERS, ROUTES, SECONDS
from .model import MovementModel
from .train import SAVED, run

DEEP = 2
# The page's player numbers, in the order the model sees them, with where they line up.
INDEX = [5, 6, 7, 8, 9, 10, 15, 16, 17, 18, 19, 20, 21]
LINE_UP = np.array([[-5, 0], [-5.2, 1.9], [-.8, 4.9], [-.6, -19], [-1.2, 18], [-1.2, -9.5],
                    [4.6, -5], [4.8, .4], [4.6, 5.2], [6, -18.4], [6, 17.4], [12, -8], [12.5, 7]], np.float32)
GROUP = torch.tensor([0, 1, 2, 3, 3, 3, 6, 6, 6, 4, 4, 5, 5])
QB, RB, TE, LEFT, RIGHT, SLOT = range(6)
VERSIONS = 96


def load_model():
    saved = torch.load(SAVED, weights_only=True)
    model = MovementModel()
    model.load_state_dict(saved["model"])
    return model.eval(), saved["centres"].view(ROUTES, 5, 2), saved["share"]


def plan(play, rng):
    """One plausible throw for this result: target, landing spot, and frames to throw and to land."""
    to_goal, gain = play["yardsToGoal"], min(play["yards"], play["yardsToGoal"])
    deep, scored = play["action"] == DEEP, play["yards"] >= play["yardsToGoal"]
    if "turnover" in play or gain <= 0:
        air = rng.uniform(17, 30) if deep else rng.uniform(4, 13)
    elif scored:
        air = to_goal + rng.uniform(1.5, 6) if to_goal <= 25 or rng.random() < .3 else to_goal * rng.uniform(.35, .85)
    elif deep:
        air = gain - rng.uniform(0, min(8, gain * .3)) if gain >= 14 else gain - rng.uniform(0, 2)
    else:
        air = gain - rng.uniform(0, max(3, gain * .7))
    air = float(np.clip(air, -4, to_goal + 7))
    air = min(air, 42.0)
    choices, weight = ([LEFT, RIGHT, SLOT], [.4, .4, .2]) if air > 20 else ([LEFT, RIGHT, SLOT, TE], [.3, .3, .25, .15]) if air > 12 else ([LEFT, RIGHT, SLOT, TE, RB], [.2, .2, .25, .2, .15]) if air > 3 else ([RB, SLOT, TE, LEFT, RIGHT], [.5, .15, .15, .1, .1])
    target = int(rng.choice(choices, p=weight))
    throw = float(np.clip(rng.normal(2.1 + .035 * max(air, 0), .3), 1.3, 3.9))
    side = float(np.clip(LINE_UP[target, 1] - np.sign(LINE_UP[target, 1]) * rng.normal(2, 4), -23, 23))
    flight = .45 + np.hypot(air + 7, side) / 24
    # Leave the target enough time to get there.
    need = np.hypot(air - LINE_UP[target, 0], side - LINE_UP[target, 1]) / 7.4 + .5
    throw = max(throw, need - flight)
    return target, air, side, int(np.clip(round(throw / SECONDS), 13, BEFORE - 2)) + 1, int(np.clip(round(flight / SECONDS), 5, AFTER))


@torch.no_grad()
def act_out(play, model, centres, share, seed):
    rng = np.random.default_rng([seed, 7])
    plans = [plan(play, rng) for _ in range(VERSIONS)]
    target = torch.tensor([p[0] for p in plans])
    land = torch.tensor([[p[1], p[2]] for p in plans], dtype=torch.float32)
    frames = torch.tensor([[p[3], p[4]] for p in plans])
    role = torch.full((VERSIONS, PLAYERS), 3); role[:, 0], role[:, 1:6] = 0, 2
    role[torch.arange(VERSIONS), target] = 1
    route = torch.full((VERSIONS, PLAYERS), ROUTES)
    generator = torch.Generator().manual_seed(seed)
    for i in range(1, 6):
        route[:, i] = torch.multinomial(share[GROUP[i] - 1], VERSIONS, True, generator=generator)
    # The target runs the route shape that heads for the ball.
    start = torch.tensor(LINE_UP).expand(VERSIONS, -1, -1).clone()
    start[..., 0] = start[..., 0].clamp(max=108.5 - (100 - play["yardsToGoal"]))
    start += .25 * torch.randn(start.shape, generator=generator) * torch.tensor([.4, 1.0]) * (GROUP > 0)[:, None]
    want = land - start[torch.arange(VERSIONS), target]
    want = want * torch.stack([torch.ones(VERSIONS), -torch.sign(start[torch.arange(VERSIONS), target, 1])], 1)
    seconds = (frames.sum(1) * SECONDS)[:, None]
    route[torch.arange(VERSIONS), target] = torch.cdist(want / seconds * 2.5, centres[:, 4]).argmin(1)

    batch = {"track": torch.zeros(VERSIONS, BEFORE + AFTER, PLAYERS, 2), "seen": torch.ones(VERSIONS, BEFORE + AFTER, PLAYERS, dtype=torch.bool),
             "frames": frames, "role": role, "group": GROUP.expand(VERSIONS, -1), "route": route, "land": land, "start": start,
             "edge": torch.tensor([[-26.67, 26.67]]).expand(VERSIONS, -1), "back": torch.full((VERSIONS,), 110.0 - (100 - play["yardsToGoal"])),
             "present": torch.ones(VERSIONS, PLAYERS, dtype=torch.bool)}
    places, _ = run(model, batch, follow=False)

    best, chosen = np.inf, None
    for v in range(VERSIONS):
        n, m = frames[v].tolist()
        first = BEFORE - n
        path = torch.stack([start[v]] + [places[f][v] for f in range(first + 1, BEFORE + m)])
        end = path[-1]
        miss = float((end[target[v]] - land[v]).norm())
        defenders = (end[6:] - land[v]).norm(dim=-1)
        room = float(defenders.min())
        caught = play["yards"] > 0 and "turnover" not in play
        fit = abs(room - 2.5) * .3 if caught else abs(room - .6) if play.get("turnover") == "interception" else abs(room - 1.2) * .5
        if caught and play["yards"] >= play["yardsToGoal"] and land[v, 0] < play["yardsToGoal"]:
            fit = max(0, 5 - room) * .4  # running it in from here takes space
        gap = torch.cdist(path, path) + 9 * torch.eye(PLAYERS)
        cost = miss + fit + 3 * float((.6 - gap.amin()).clamp(min=0)) + float((path[..., 1].abs() - 26).clamp(min=0).max()) * 2
        cost += float((path[..., 0] - batch["back"][v] + .5).clamp(min=0).max()) * 2
        if cost < best:
            best, chosen = cost, (v, path, miss, room, int(defenders.argmin()))
    v, path, miss, room, near = chosen
    n, m = frames[v].tolist()
    return {"target": INDEX[target[v]], "nearest": INDEX[6 + near], "spot": [round(x, 2) for x in land[v].tolist()],
            "thrown": round((n - 1) * SECONDS, 1), "caught": round((n - 1 + m) * SECONDS, 1),
            "room": round(room, 1), "miss": round(miss, 2),
            "tracks": {str(INDEX[i]): [round(x, 2) for x in path[:, i].flatten().tolist()] for i in range(PLAYERS)}}


def main():
    model, centres, share = load_model()
    replay = json.loads(Path("docs/drives.json").read_text())
    out, done = {}, {}
    for row, group in enumerate(replay["drives"]):
        for name, drive in group.items():
            for i, play in enumerate(drive["plays"]):
                if play["action"] not in (1, 2):
                    continue
                key = json.dumps([row, i] + [play.get(k) for k in ("down", "toGo", "yardsToGoal", "action", "yards", "turnover")])
                if key not in done:  # policies that make the same call share the same play
                    done[key] = act_out(play, model, centres, share, drive["seed"] * 100 + i)
                out[f"{row}.{name}.{i}"] = done[key]
                print(row, name, i, play["yards"], play.get("turnover", ""), {k: done[key][k] for k in ("target", "spot", "thrown", "caught", "room", "miss")})
    Path("docs/motion.json").write_text(json.dumps(out, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main()
