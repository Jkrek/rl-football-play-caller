"""Policies to compare against, each as a table of calls over every state."""
from io import BytesIO
from zipfile import ZipFile

import numpy as np
import torch

from .data import FIELD_GOAL, RUN, SHORT
from .simulator import SHAPE, every_state


def always_run():
    return np.full(SHAPE, RUN)


def situational():
    """The rule from the first benchmark: kick on 4th inside the 40, pass with more than 3 to go."""
    down, to_go, to_goal = every_state()
    return np.where((down == 4) & (to_goal <= 40), FIELD_GOAL, np.where(to_go > 3, SHORT, RUN)).reshape(SHAPE)


def original_q(checkpoint="dqn_football_playcaller.zip"):
    """The first DQN's Q table. It sees the same five numbers it was trained on."""
    with ZipFile(checkpoint) as archive:
        saved = torch.load(BytesIO(archive.read("policy.pth")), map_location="cpu", weights_only=True)
    net = torch.nn.Sequential(torch.nn.Linear(5, 64), torch.nn.ReLU(), torch.nn.Linear(64, 64), torch.nn.ReLU(), torch.nn.Linear(64, 5))
    prefix = "q_net.q_net."
    net.load_state_dict({k[len(prefix):]: v for k, v in saved.items() if k.startswith(prefix)})
    down, to_go, to_goal = every_state()
    x = np.stack([down, np.minimum(to_go, 10), to_goal, 100 - to_goal, np.zeros_like(down)], 1)
    with torch.inference_mode():
        return net(torch.tensor(x, dtype=torch.float32)).double().numpy().reshape(*SHAPE, 5)


def original_agent():
    return original_q().argmax(-1)
