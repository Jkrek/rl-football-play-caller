"""Score the frozen checkpoint on 2024 nflverse empirical yardage."""
import hashlib
from io import BytesIO
import json
from pathlib import Path
from unittest.mock import patch
from urllib.request import urlopen
from zipfile import ZipFile

import pandas as pd
import torch

from benchmark import FootballPlayCallerEnv, measure
from Play_Outcome_model import PlayOutcomeModel

URL = "https://github.com/nflverse/nflverse-data/releases/download/pbp/play_by_play_2024.csv.gz"


def policy(path):
    # Only load tensor weights. Avoid deserializing the saved environment and callbacks.
    with ZipFile(path) as archive:
        weights = torch.load(BytesIO(archive.read("policy.pth")), map_location="cpu", weights_only=True)
    net = torch.nn.Sequential(torch.nn.Linear(5, 64), torch.nn.ReLU(),
                              torch.nn.Linear(64, 64), torch.nn.ReLU(), torch.nn.Linear(64, 5))
    prefix = "q_net.q_net."
    net.load_state_dict({k[len(prefix):]: v for k, v in weights.items() if k.startswith(prefix)})
    net.eval()

    @torch.inference_mode()
    def predict(state, rng):
        return net(torch.as_tensor(state, dtype=torch.float32)).argmax().item()
    return predict


if __name__ == "__main__":
    torch.set_num_threads(1)
    checkpoint = Path("dqn_football_playcaller.zip")
    dqn = policy(checkpoint)
    with urlopen(URL, timeout=90) as response:
        raw = response.read()
    cols = ["down", "ydstogo", "yardline_100", "play_type", "yards_gained"]
    data = pd.read_csv(BytesIO(raw), compression="gzip", usecols=cols).dropna()
    data = data[data.play_type.isin(["run", "pass"]) & data.down.between(1, 4)
                & data.yardline_100.between(1, 99) & (data.ydstogo > 0)]
    buf = BytesIO()
    data.to_csv(buf, index=False)
    buf.seek(0)
    with patch("env.football_env.PlayOutcomeModel", return_value=PlayOutcomeModel(buf)):
        env = FootballPlayCallerEnv()
    policies = {
        "random": lambda s, rng: rng.randrange(5),
        "run": lambda s, rng: 0,
        "pass": lambda s, rng: 1,
        "situational": lambda s, rng: 3 if s[0] == 4 and s[2] <= 40 else int(s[1] > 3),
        "dqn": dqn,
    }
    results = {"plays": len(data), "drives_per_policy": 1000, "source": URL,
               "data_sha256": hashlib.sha256(raw).hexdigest(),
               "checkpoint_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest()}
    for name, choose in policies.items():
        reward, scored = measure(env, choose, 1000)
        results[name] = {"mean_reward": reward, "scoring_pct": scored}
    print(json.dumps(results))
    Path("results.json").write_text(json.dumps(results, indent=2))
