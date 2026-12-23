"""Pack the trained networks into docs/network.json so the page can run them itself.

    python export_network.py

It holds the agent, the model of what coaches call, a small network for the chance of winning
while the other side has the ball, and the outcome model with the measured clock, kicks, punts
and turnovers. That is everything needed to call and play a down.
"""
import base64
import json
from pathlib import Path

import numpy as np
import torch

from drive_sim import saved
from drive_sim.outcomes import LOW
from drive_sim.simulator import TO_GOAL
from drive_sim.win import PENALTY, POINT


def pack(name):
    """A network as base64 float32 weights and biases, layer by layer."""
    state = torch.load(saved.MODELS / name, map_location="cpu", weights_only=True)
    layers = [k[:-len(".weight")] for k in state if k.endswith(".weight")]
    encode = lambda t: base64.b64encode(t.numpy().astype("<f4").tobytes()).decode()
    return [{"shape": list(state[f"{k}.weight"].shape), "weight": encode(state[f"{k}.weight"]), "bias": encode(state[f"{k}.bias"])} for k in layers]


def main():
    parts = saved.simulator().parts
    edges = parts["punt_edges"]
    punts = [parts["punts"][a:b] for a, b in zip(edges[:-1], edges[1:])]
    out = {
        "penalty": PENALTY, "point": POINT, "wear": np.load(saved.MODELS / "film.npz")["rate"].round(4).tolist(), "lowestGain": LOW,
        "agent": pack("game-agent.pt"), "coaches": pack("game-coaches.pt"), "chance": pack("game-chance.pt"), "outcomes": pack("outcomes.pt"),
        # How long plays take, in 5-second steps: [half][pace][trailing, tied, leading][kind of result].
        "clock": np.load(saved.MODELS / "clock.npz")["clock"].round(3).tolist(),
        "kick": parts["kick"].round(4).tolist(),
        # Per call: how far the ball moved, whether it was returned for a score, whether it was a fumble.
        "turnovers": [parts[f"change{c}"].astype(int).tolist() for c in range(3)],
        # Where the opponent starts after a punt from each yard line, as 21 evenly spaced quantiles.
        "punts": [np.quantile(punts[y][punts[y][:, 1] == 0][:, 0], np.linspace(0, 1, 21)).round().astype(int).tolist() for y in range(TO_GOAL)],
        "puntReturned": [round(float(p[:, 1].mean()), 4) for p in punts],
    }
    path = Path("docs/network.json")
    path.write_text(json.dumps(out, separators=(",", ":")) + "\n")
    print(f"{path}: {path.stat().st_size / 1e3:.0f} KB")


if __name__ == "__main__":
    main()
