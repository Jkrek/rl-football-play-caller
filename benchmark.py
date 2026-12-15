"""Compare drive policies on a fixed sequence of seeds."""
import argparse
import random
import statistics
from unittest.mock import patch

import numpy as np

from env.football_env import FootballPlayCallerEnv


class Fixture:
    """Toy distributions for exercising the simulator without NFL downloads."""

    def sample_yards(self, *, play_type, **state):
        gains = [-2, 1, 2, 3, 4, 5, 7, 9] if play_type == "run" else [-5, 0, 0, 0, 5, 9, 13, 20]
        return int(np.random.choice(gains))


def fixture_env():
    with patch("env.football_env.PlayOutcomeModel", return_value=Fixture()):
        return FootballPlayCallerEnv()


def measure(env, policy, drives):
    returns, scores = [], []
    for seed in range(drives):
        np.random.seed(seed)
        rng = random.Random(seed)
        obs, _ = env.reset(seed=seed)
        reward = 0
        for _ in range(env.max_plays):
            obs, gained, done, truncated, _ = env.step(policy(obs, rng))
            reward += gained
            if done or truncated:
                break
        returns.append(reward)
        scores.append(env.team_score > 0)
    return round(statistics.mean(returns), 3), round(statistics.mean(scores) * 100, 1)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--nfl", action="store_true", help="Use the local processed CSV")
    cli.add_argument("--model", help="Path to a trusted local DQN checkpoint")
    cli.add_argument("--drives", type=int, default=500)
    args = cli.parse_args()
    env = FootballPlayCallerEnv() if args.nfl else fixture_env()
    policies = {
        "random": lambda state, rng: rng.randrange(5),
        "run": lambda state, rng: 0,
        "pass": lambda state, rng: 1,
        "situational": lambda s, rng: 3 if s[0] == 4 and s[2] <= 40 else int(s[1] > 3),
    }
    if args.model:
        from stable_baselines3 import DQN
        model = DQN.load(args.model, device="cpu")
        policies["DQN"] = lambda state, rng: int(model.predict(state, deterministic=True)[0].item())
    print("NFL CSV" if args.nfl else "Synthetic fixture", "| mean reward | scoring %")
    for name, policy in policies.items():
        print(name, *measure(env, policy, args.drives))
