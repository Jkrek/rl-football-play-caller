"""Turn Big Data Bowl 2026 tracking files into tensors for the movement model.

The files come from kaggle.com/competitions/nfl-big-data-bowl-2026-prediction. You must
accept the NFL's rules to download them, and they may not be redistributed, so put your
own copy in data/tracking/train. Nothing from them is stored in this repository.

Every play is turned so the offense moves toward +x. x is measured from the line of
scrimmage and y from where the quarterback lined up, positive to the offense's right.
"""
from pathlib import Path

import numpy as np
import pandas as pd
import torch

FOLDER = Path("data/tracking/train")
TRAIN_WEEKS, TEST_WEEKS = range(1, 15), range(15, 19)
PLAYERS, BEFORE, AFTER = 13, 45, 30  # players, and the most frames kept before and after the throw
SECONDS = .1
ROLES = ["Passer", "Targeted Receiver", "Other Route Runner", "Defensive Coverage"]
GROUPS = {"QB": 0, "RB": 1, "FB": 1, "TE": 2, "WR": 3, "CB": 4, "FS": 5, "SS": 5, "S": 5}  # everyone else is a linebacker
LINEBACKER = 6
ROUTES = 16
ROUTE_TIMES = [4, 9, 14, 19, 24]


def load(weeks):
    keys = ["game_id", "play_id"]
    before = pd.concat([pd.read_csv(FOLDER / f"input_2023_w{w:02d}.csv") for w in weeks], ignore_index=True)
    after = pd.concat([pd.read_csv(FOLDER / f"output_2023_w{w:02d}.csv") for w in weeks], ignore_index=True)
    sign = np.where(before.play_direction == "right", 1.0, -1.0)
    before["X"], before["Y"] = sign * (before.x - before.absolute_yardline_number), -sign * before.y
    before["LX"], before["LY"] = sign * (before.ball_land_x - before.absolute_yardline_number), -sign * before.ball_land_y
    first = before.drop_duplicates(keys)[keys + ["play_direction", "absolute_yardline_number"]]
    after = after.merge(first, on=keys)
    sign = np.where(after.play_direction == "right", 1.0, -1.0)
    after["X"], after["Y"] = sign * (after.x - after.absolute_yardline_number), -sign * after.y
    later = dict(tuple(after.groupby(keys)))

    plays = {k: [] for k in ("track", "seen", "frames", "role", "group", "land", "edge", "back")}
    for key, rows in before.groupby(keys):
        n, m = rows.frame_id.max(), int(rows.num_frames_output.max())
        people = rows[rows.frame_id == n]
        if n > BEFORE or m > AFTER or (people.player_role == "Passer").sum() != 1 or (people.player_role == "Targeted Receiver").sum() != 1:
            continue
        # Passer, target, other receivers, then the defenders closest to where the ball lands.
        rank = people.player_role.map(ROLES.index) * 1000 + np.hypot(people.X - people.LX, people.Y - people.LY).clip(upper=900)
        order = people.assign(rank=rank).sort_values("rank")
        offense, defense = order[order.player_role != "Defensive Coverage"][:6], order[order.player_role == "Defensive Coverage"]
        chosen = pd.concat([offense, defense[:PLAYERS - len(offense)]])
        slot = {p: i for i, p in enumerate(chosen.nfl_id)}
        track, seen = np.zeros((BEFORE + AFTER, PLAYERS, 2), np.float32), np.zeros((BEFORE + AFTER, PLAYERS), bool)
        rows = rows[rows.nfl_id.isin(slot)]
        # Frames are aligned on the throw, which is always at index BEFORE - 1.
        f, i = rows.frame_id.to_numpy() - 1 + BEFORE - n, rows.nfl_id.map(slot).to_numpy()
        track[f, i], seen[f, i] = rows[["X", "Y"]].to_numpy(), True
        if key in later:
            rest = later[key][later[key].nfl_id.isin(slot)]
            f, i = rest.frame_id.to_numpy() - 1 + BEFORE, rest.nfl_id.map(slot).to_numpy()
            track[f, i], seen[f, i] = rest[["X", "Y"]].to_numpy(), True
        middle = track[BEFORE - n, 0, 1]
        track[..., 1] -= middle
        if not seen[BEFORE - n:BEFORE].any(1).all() or not seen[BEFORE - n, :len(chosen)].all():
            continue
        plays["track"].append(np.where(seen[..., None], track, 0)); plays["seen"].append(seen); plays["frames"].append((n, m))
        role = np.full(PLAYERS, -1); role[:len(chosen)] = chosen.player_role.map(ROLES.index)
        group = np.full(PLAYERS, 0); group[:len(chosen)] = chosen.player_position.map(GROUPS).fillna(LINEBACKER)
        plays["role"].append(role); plays["group"].append(group)
        plays["land"].append((chosen.LX.iloc[0], chosen.LY.iloc[0] - middle))
        right = chosen.play_direction.iloc[0] == "right"
        low, high = (-53.3, 0) if right else (0, 53.3)
        plays["edge"].append((low - middle, high - middle))
        line = chosen.absolute_yardline_number.iloc[0]
        plays["back"].append(120 - line if right else line)  # to the back of the end zone
    out = {k: torch.tensor(np.stack(v)) for k, v in plays.items()}
    return {k: v.float() if v.is_floating_point() else v for k, v in out.items()}


def route_shapes(plays):
    """Each receiver's displacement at five moments after the snap, positive y toward the middle."""
    track, frames, role = plays["track"], plays["frames"], plays["role"]
    n = frames[:, 0]
    who = (role == 1) | (role == 2)
    play, player = who.nonzero(as_tuple=True)
    start = BEFORE - n[play]
    origin = track[play, start, player]
    inside = -torch.sign(origin[:, 1]).where(origin[:, 1].abs() > .5, torch.ones(()))
    shape = []
    for t in ROUTE_TIMES:
        reach = torch.minimum(torch.full_like(n[play], t), n[play] - 1)
        here = track[play, start + reach, player]
        previous = track[play, start + (reach - 3).clamp(min=0), player]
        pace = (here - previous) / torch.minimum(reach, torch.tensor(3)).clamp(min=1)[:, None]
        shape.append(here + pace * (t - reach)[:, None] - origin)  # carry on if the ball is already gone
    shape = torch.stack(shape, 1)
    shape[..., 1] *= inside[:, None]
    return play, player, shape.flatten(1)


def fit_routes(plays, seed=0):
    """Group real routes into 16 shapes with k-means. Returns the centres."""
    _, _, x = route_shapes(plays)
    g = torch.Generator().manual_seed(seed)
    centre = x[torch.randperm(len(x), generator=g)[:1]]
    while len(centre) < ROUTES:  # k-means++ start
        d = torch.cdist(x, centre).min(1).values ** 2
        centre = torch.cat([centre, x[torch.multinomial(d, 1, generator=g)]])
    for _ in range(60):
        label = torch.cdist(x, centre).argmin(1)
        centre = torch.stack([x[label == k].mean(0) for k in range(ROUTES)])
    return centre


def route_share(plays, route):
    """How often running backs, tight ends and receivers run each route shape."""
    out = torch.stack([torch.bincount(route[(plays["group"] == g) & (route < ROUTES)], minlength=ROUTES) for g in (1, 2, 3)]).float()
    return out / out.sum(1, keepdim=True)


def label_routes(plays, centre):
    play, player, x = route_shapes(plays)
    route = torch.full(plays["role"].shape, ROUTES)
    route[play, player] = torch.cdist(x, centre).argmin(1)
    return route


def mirror(plays):
    """Swap left and right in a batch."""
    flip = torch.tensor([1.0, -1.0])
    return {**plays, "track": plays["track"] * flip, "start": plays["start"] * flip, "land": plays["land"] * flip, "edge": -plays["edge"].flip(1)}
