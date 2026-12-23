"""How fast a call wears out when an offense leans on it.

For each team's game, compare how often it made a call over its last four games with what
coaches normally call in those situations. Then see whether that call did worse than usual
in this game. Every comparison is within one team's season, so good teams are not compared
with bad ones.

Teams go back to what just worked, which makes a hot streak look like wear. That biases the
slope toward faster wear, so this is a hard test for an offense, not a neutral estimate.
"""
import numpy as np

from .data import CALLS, DEEP, FIELD_GOAL, PUNT, RUN, SHORT

WINDOW = 4


def wear(d, coaches):
    """Points a call loses per unit of extra share, with its standard error, for each call."""
    d = d[~d.call.isin([FIELD_GOAL, PUNT]) & d.epa.notna()].copy()
    at = (d.down.astype(int) - 1, d.ydstogo.clip(1, 30).astype(int), d.yardline_100.astype(int))
    usual = coaches[at][:, :3]
    usual = usual / usual.sum(1, keepdims=True)
    spot = d.down.astype(int) * 100 + np.digitize(d.ydstogo, [3, 7, 10, 11]) * 10 + np.digitize(d.yardline_100, [21, 41, 61, 81])
    d["better"] = d.epa - d.groupby([spot, "call", "season"]).epa.transform("mean")
    d["team"] = d.posteam + d.season.astype(str)
    out = {}
    for call in (RUN, SHORT, DEEP):
        games = d.assign(extra=(d.call == call) - usual[:, call]).groupby(["team", "game_id"]).extra.agg(["sum", "size"]).reset_index().sort_values("game_id")
        recent = lambda v: v.shift().rolling(WINDOW, min_periods=2).sum()
        games["extra"] = games.groupby("team")["sum"].transform(recent) / games.groupby("team")["size"].transform(recent)
        t = d[d.call == call].merge(games[["team", "game_id", "extra"]], on=["team", "game_id"]).dropna(subset=["extra"])
        x = t.extra - t.groupby("team").extra.transform("mean")
        y = t.better - t.groupby("team").better.transform("mean")
        slope = (x * y).sum() / (x * x).sum()
        spread = np.sqrt(((x * (y - slope * x)).groupby(t.team).sum() ** 2).sum()) / (x * x).sum()  # clustered by team season
        out[CALLS[call]] = {"rate": float(-slope), "error": float(spread), "plays": len(t)}
    return out
