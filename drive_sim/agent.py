"""A Q-network trained by soft Q-learning, with real coaches' calls as the prior.

Two changes from the original DQN. The network learns from the realistic simulator, and
its policy pays a penalty for drifting from what coaches call. Without that penalty the
best policy throws deep on most early downs, because historical data cannot show how
defenses would respond.
"""
import numpy as np
import torch
from torch import nn

from .outcomes import features
from .simulator import START, every_state

PENALTY = 0.3  # points per nat of difference from the coaches' mix
CAUTION = 0.03  # points per nat a defense gives up to stray from real defenses' mix of looks


def q_network(hidden=128):
    return nn.Sequential(nn.Linear(11, hidden), nn.SiLU(), nn.Linear(hidden, hidden), nn.SiLU(), nn.Linear(hidden, 5))


def train(simulator, log_coaches, seed=0, steps=24_000, games=512, batch=1024, memory=600_000, log=None, rival=None, refresh=1000):
    """`log_coaches` is the coaches' log probability table, flattened to (state, call).

    With a `rival` (defense.Contest), the defense studies the network every `refresh` steps
    and answers it, so the two learn against each other.
    """
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    all_features = features(*(np.maximum(v, 1) for v in every_state()))
    prior = torch.tensor(log_coaches, dtype=torch.float32)
    valid = np.flatnonzero(simulator.valid.ravel())
    online, target = q_network(), q_network()
    target.load_state_dict(online.state_dict())
    optimizer = torch.optim.Adam(online.parameters(), lr=1e-3)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, steps, eta_min=1e-5)

    s_mem, n_mem = np.zeros(memory, np.int64), np.zeros(memory, np.int64)
    a_mem, r_mem, d_mem = np.zeros(memory, np.int64), np.zeros(memory, np.float32), np.zeros(memory, np.float32)
    size = head = 0
    kickoff = simulator.index(*START)
    # Half the drives start in a random situation so rare ones are seen often enough.
    fresh = lambda n: np.where(rng.random(n) < .5, rng.choice(valid, n), kickoff)
    state = fresh(games)
    cost = seen = None

    for step in range(steps):
        if rival is not None and step % refresh == 0:
            with torch.no_grad():
                now = (prior + online(all_features) / PENALTY).softmax(-1).double().numpy() if step else np.exp(log_coaches)
            # Film covers recent weeks, not just today, which also keeps the two from chasing each other.
            seen = now if seen is None else seen + .25 * (now - seen)
            simulator, cost = rival.against(seen, rival.counter(seen, CAUTION))
        with torch.no_grad():
            p = (prior[state] + online(all_features[state]) / PENALTY).softmax(-1).numpy()
        p = .6 * p + .4 / 5  # keep trying every call
        action = np.minimum((np.cumsum(p, 1) < rng.random(games)[:, None]).sum(1), 4)
        following, reward, done = simulator.sample(state, action, rng)
        if cost is not None:
            reward = reward - cost[state, action]
        at = (head + np.arange(games)) % memory
        s_mem[at], a_mem[at], r_mem[at], n_mem[at], d_mem[at] = state, action, reward, following, done
        head, size = (head + games) % memory, min(size + games, memory)
        state = np.where(done, fresh(games), following)

        i = rng.integers(size, size=batch)
        with torch.no_grad():
            ahead = PENALTY * (prior[n_mem[i]] + target(all_features[n_mem[i]]) / PENALTY).logsumexp(-1)
            goal = torch.tensor(r_mem[i]) + (1 - torch.tensor(d_mem[i])) * ahead
        q = online(all_features[s_mem[i]]).gather(1, torch.tensor(a_mem[i])[:, None])[:, 0]
        loss = nn.functional.mse_loss(q, goal)
        optimizer.zero_grad(); loss.backward(); optimizer.step(); schedule.step()
        with torch.no_grad():
            for a, b in zip(target.parameters(), online.parameters()):
                a.lerp_(b, .005)
        if log and step % 4000 == 3999:
            log(step + 1, online)
    return online.eval()
