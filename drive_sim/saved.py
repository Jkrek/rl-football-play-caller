"""Load the trained pieces in models/ without downloading any play-by-play."""
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .agent import PENALTY, q_network
from .defense import Contest, look_network
from .game import network
from .looks import LookModel
from .outcomes import OutcomeModel, coach_network
from .simulator import SHAPE, DriveSimulator, near_policy, table

MODELS = Path(__file__).resolve().parents[1] / "models"


def _load(net: nn.Module, name):
    net.load_state_dict(torch.load(MODELS / name, map_location="cpu", weights_only=True))
    return net.eval()


def simulator():
    with np.load(MODELS / "simulator.npz") as parts:
        return DriveSimulator(_load(OutcomeModel(), "outcomes.pt"), dict(parts))


def coaches():
    return torch.tensor(table(_load(coach_network(), "coaches.pt"))).softmax(-1).numpy()


def agent(name="agent-adjusted.pt"):
    """Q table and call probabilities of the shipped agent, or of `agent.pt`, which learned
    against defenses that never adjust."""
    q = table(_load(q_network(), name))
    return q, near_policy(q.reshape(-1, 5), np.log(coaches().reshape(-1, 5) + 1e-9), PENALTY).reshape(*SHAPE, 5)


def contest():
    """The simulator with the adjusting defense."""
    with np.load(MODELS / "film.npz") as parts:
        return Contest(simulator(), _load(LookModel(), "looks.pt"), _load(look_network(), "real-looks.pt"), coaches(), parts["rate"])


def game_networks():
    """The agent that knows the score and the clock, and the coaches it is compared with."""
    return _load(network(128), "game-agent.pt"), _load(network(64), "game-coaches.pt")
