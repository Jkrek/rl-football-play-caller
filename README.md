# NFL play calling with reinforcement learning

When is a field goal worth more than another attempt at a first down? This project trains a Deep Q-Network (DQN) to choose a play on each down and compares policies over repeated drives.

![A simulated drive from the training run](episode_1_play.gif)

## Try the simulator

Use Python 3.11 in a fresh environment. The default benchmark uses synthetic yardage so you can test the scoring rules without downloading game data.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m unittest test_drives
python benchmark.py --drives 500
```

| Policy | Mean reward | Drives with points |
|---|---:|---:|
| Uniform random over five actions | 0.018 | 0.8% |
| Always run | 2.190 | 22.6% |
| Always pass | 2.116 | 28.6% |
| Kick on fourth down in range, otherwise pass beyond three yards and run short | 3.668 | 53.4% |

These are **simulator checks** on seeds 0–499 with [toy yardage distributions](benchmark.py). The random policy can punt on first down. The situational policy benefits from automatic field goals. Neither result estimates NFL win probability or trained DQN performance.

## Train and evaluate on historical play distributions

```bash
pip install -r requirements-training.txt
python RecentSzns.py
python train.py
python benchmark.py --nfl --model dqn_football_playcaller.zip --drives 500
```

The download step uses nfl_data_py for 2020–2023. Run training in a fresh clone because it writes the checkpoint and GIF. Only load trusted checkpoints. The historical sampler can be slow when a bucket has few examples.

```mermaid
flowchart TD
  A[NFL play by play] --> B[Run and pass samples by situation]
  B --> C[Gymnasium drive]
  C --> D[Down, distance, field position and score]
  D --> E[DQN or baseline policy]
  E --> F[Play action]
  F --> C
  C --> G[Drive reward and points scored]
```

## Design choices and limitations

- Each drive starts at the offense’s 20. A first down earns one reward unit, a touchdown adds six and a turnover on downs costs three. A punt ends the drive for −0.5. Drives stop after 30 plays.
- Both pass actions currently use the same empirical pass distribution. Sparse buckets drop the field-position constraint, then fall back to a small random gain or loss.
- There is no clock, opposing possession or defensive response. A field goal always succeeds within 40 yards of the goal line. Reward and scoreboard points measure different things.
- A stronger evaluation would reserve a season for simulation, split short and deep pass samples, estimate kick probability and compare several training seeds against the situational policy.

## Frozen policy evaluation

With the base requirements and PyTorch 2.7 installed, run `python historical.py`. It reads only the Q-network weights from the original checkpoint, downloads [nflverse 2024 play-by-play](https://github.com/nflverse/nflverse-data/releases/tag/pbp) and compares five policies on 1,000 simulated drives each. This evaluates decisions against a later season’s conditional yardage distributions. Actual coaches and opponents would react to the policy. The simulator cannot capture those reactions. The JSON report records both input hashes.
