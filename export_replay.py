"""Record real drives for the 3D replay in docs/.

Every play call, Q-value, gain and reward comes from the environment and the
frozen checkpoint. Player movement is added later by docs/plays.js.
"""
import argparse
from collections import Counter
import hashlib
from io import BytesIO
import json
from pathlib import Path
import random
from unittest.mock import patch
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np
import pandas as pd
import torch

from env.football_env import FootballPlayCallerEnv
from historical import URL
from Play_Outcome_model import PlayOutcomeModel

# Hand-picked seeds: a long touchdown, a failed fourth down and a converted one.
SEEDS = [912, 755, 881]
FIELD_GOAL, PUNT = 3, 4


def q_network(path):
    """Read only the Q-network tensors, as historical.py does."""
    with ZipFile(path) as archive:
        weights = torch.load(BytesIO(archive.read("policy.pth")), map_location="cpu", weights_only=True)
    net = torch.nn.Sequential(torch.nn.Linear(5, 64), torch.nn.ReLU(),
                              torch.nn.Linear(64, 64), torch.nn.ReLU(), torch.nn.Linear(64, 5))
    prefix = "q_net.q_net."
    net.load_state_dict({k[len(prefix):]: v for k, v in weights.items() if k.startswith(prefix)})
    return net.eval()


def nfl_env(raw):
    """Build the environment on the same plays that historical.py scores."""
    cols = ["down", "ydstogo", "yardline_100", "play_type", "yards_gained"]
    data = pd.read_csv(BytesIO(raw), compression="gzip", usecols=cols).dropna()
    data = data[data.play_type.isin(["run", "pass"]) & data.down.between(1, 4)
                & data.yardline_100.between(1, 99) & (data.ydstogo > 0)]
    buf = BytesIO()
    data.to_csv(buf, index=False)
    buf.seek(0)
    with patch("env.football_env.PlayOutcomeModel", return_value=PlayOutcomeModel(buf)):
        return FootballPlayCallerEnv(), len(data)


def situational(state):
    return 3 if state[0] == 4 and state[2] <= 40 else int(state[1] > 3)


def outcome(env, action):
    if action == FIELD_GOAL:
        return "field goal" if env.team_score else "missed field goal"
    if action == PUNT:
        return "punt"
    if env.team_score:
        return "touchdown"
    return "turnover on downs" if env.opponent_score else "play limit"


def record(env, choose, seed):
    """Play one drive with the same seeding as benchmark.measure."""
    np.random.seed(seed)
    random.seed(seed)
    state, _ = env.reset(seed=seed)
    plays, done = [], False
    while not done:
        action, q = choose(state)
        play = {"down": env.down, "toGo": int(env.distance_to_first),
                "yardsToGoal": int(env.yards_to_goal), "action": action}
        if q is not None:
            play["q"] = [round(v, 3) for v in q]
        state, reward, done, _, _ = env.step(action)
        play["yards"] = 0 if action in (FIELD_GOAL, PUNT) else play["yardsToGoal"] - int(env.yards_to_goal)
        play["reward"] = reward
        plays.append(play)
    return {"seed": seed, "result": outcome(env, action), "points": env.team_score, "plays": plays}


def summarize(env, choose, drives):
    results, calls, rewards, points = Counter(), Counter(), 0, 0
    for seed in range(drives):
        drive = record(env, choose, seed)
        results[drive["result"]] += 1
        calls.update(p["action"] for p in drive["plays"])
        rewards += sum(p["reward"] for p in drive["plays"])
        points += drive["points"]
    return {"drives": drives, "results": dict(results), "calls": [calls[a] for a in range(5)],
            "meanReward": round(rewards / drives, 3), "meanPoints": round(points / drives, 3)}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--plays", help="Local copy of the nflverse play_by_play_2024.csv.gz")
    cli.add_argument("--drives", type=int, default=1000, help="Drives behind the summary numbers")
    cli.add_argument("--out", default="docs/drives.json")
    args = cli.parse_args()

    torch.set_num_threads(1)
    raw = Path(args.plays).read_bytes() if args.plays else urlopen(URL, timeout=90).read()
    env, count = nfl_env(raw)
    checkpoint = Path("dqn_football_playcaller.zip")
    net = q_network(checkpoint)

    @torch.inference_mode()
    def agent(state):
        q = net(torch.as_tensor(state, dtype=torch.float32)).tolist()
        return int(np.argmax(q)), q

    policies = {"agent": agent, "rule": lambda state: (situational(state), None)}
    replay = {
        "source": URL, "plays": count, "dataSha256": hashlib.sha256(raw).hexdigest(),
        "checkpointSha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        "summary": {name: summarize(env, choose, args.drives) for name, choose in policies.items()},
        "drives": [{name: record(env, choose, seed) for name, choose in policies.items()} for seed in SEEDS],
    }
    Path(args.out).write_text(json.dumps(replay, indent=1) + "\n")
    print(json.dumps(replay["summary"], indent=1))
