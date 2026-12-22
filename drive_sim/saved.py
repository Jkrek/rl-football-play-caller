"""Load the trained pieces in models/ without downloading any play-by-play."""
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .agent import PENALTY, q_network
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


def agent():
    """Q table and call probabilities of the shipped agent."""
    q = table(_load(q_network(), "agent.pt"))
    return q, near_policy(q.reshape(-1, 5), np.log(coaches().reshape(-1, 5) + 1e-9), PENALTY).reshape(*SHAPE, 5)
