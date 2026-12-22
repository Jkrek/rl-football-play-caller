"""Load nflverse play-by-play and label each play with the five calls.

Training uses 2020-2023. The 2024 season is held out for evaluation.
"""
from pathlib import Path
from urllib.request import urlretrieve

import numpy as np
import pandas as pd

URL = "https://github.com/nflverse/nflverse-data/releases/download/pbp/play_by_play_{}.csv.gz"
TRAIN, TEST = (2020, 2021, 2022, 2023), (2024,)
CALLS = ["Run", "Short pass", "Deep pass", "Field goal", "Punt"]
RUN, SHORT, DEEP, FIELD_GOAL, PUNT = range(5)
NO_THROW = 5  # sack or scramble: the intended depth is not recorded
KICKOFF_START = 75  # typical opponent yards to goal after a kickoff
TD_POINTS = 6.95  # touchdown plus an average conversion

COLUMNS = ["game_id", "play_id", "posteam", "yardline_100", "down", "ydstogo", "play_type", "yards_gained",
           "pass_length", "sack", "qb_scramble", "interception", "fumble_lost", "touchdown", "td_team",
           "field_goal_result", "kick_distance", "ep", "two_point_attempt", "half_seconds_remaining", "game_half"]


def load(seasons, folder="data/nflverse"):
    """Return scrimmage, field goal and punt plays outside the last two minutes of a half."""
    Path(folder).mkdir(parents=True, exist_ok=True)
    frames = []
    for season in seasons:
        path = Path(folder) / f"play_by_play_{season}.csv.gz"
        if not path.exists():
            urlretrieve(URL.format(season), path)
        frames.append(pd.read_csv(path, usecols=COLUMNS, low_memory=False).assign(season=season))
    d = pd.concat(frames, ignore_index=True)
    d = d[d.posteam.notna()]

    # Where the other team takes over, from the next snap of the same half.
    group = d.groupby(["game_id", "game_half"], sort=False)
    d["next_team"], d["next_start"] = group.posteam.shift(-1), group.yardline_100.shift(-1)

    d = d[d.play_type.isin(["run", "pass", "field_goal", "punt"]) & d.down.between(1, 4)
          & d.yardline_100.between(1, 99) & (d.ydstogo > 0) & (d.two_point_attempt != 1)
          & (d.half_seconds_remaining > 120)].copy()
    kind = d.play_type
    d["call"] = np.select(
        [kind == "field_goal", kind == "punt", (d.sack == 1) | (d.qb_scramble == 1), kind == "run",
         d.pass_length == "deep", d.pass_length == "short"],
        [FIELD_GOAL, PUNT, NO_THROW, RUN, DEEP, SHORT], default=-1)
    d = d[(d.call >= 0) & (d.yards_gained.notna() | d.call.isin([FIELD_GOAL, PUNT]))]
    d["offense_td"] = (d.touchdown == 1) & (d.td_team == d.posteam)
    d["defense_td"] = (d.touchdown == 1) & (d.td_team != d.posteam)
    d["turnover"] = ((d.interception == 1) | (d.fumble_lost == 1)) & ~d.offense_td
    return d.reset_index(drop=True)


def first_down_value(d):
    """Expected points for a team starting 1st and 10, by yards to goal (nflverse `ep`)."""
    first = d[(d.down == 1) & (d.ydstogo == 10) & d.ep.notna()]
    fit = np.poly1d(np.polyfit(first.yardline_100, first.ep, 3))
    # Inside the 10 a team cannot have 1st and 10, so use 1st and goal there.
    goal = d[(d.down == 1) & (d.yardline_100 <= 10) & (d.ydstogo == d.yardline_100) & d.ep.notna()]
    near = goal.groupby("yardline_100").ep.mean()
    value = fit(np.arange(101))
    value[1:11] = [near.get(y, value[y]) for y in range(1, 11)]
    value[0] = value[1]
    return value
