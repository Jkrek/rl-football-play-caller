# NFL play calling with reinforcement learning

Down 4 with two minutes left, do you kick, punt or go for it? This project trains a Deep Q-Network (DQN) to win football games. It sees the down, distance, field position, score and clock, and estimates the chance of winning with each call.

[![The trained agent calling a touchdown drive while down 10 in the 3D replay](docs/replay.gif)](https://jkrek.github.io/rl-football-play-caller/)

**[Open the interactive 3D replay](https://jkrek.github.io/rl-football-play-caller/)**. The real network runs in your browser, so you can:

- **See inside it.** All 256 hidden units light up on each down, above the chance of winning it gives every call and beside how often NFL coaches make each choice.
- **Test it.** Set the score, clock, down, distance and field position, then snap the ball or make the call yourself and watch the win chance move.
- **See every fourth down at once.** The map redraws as the score and clock change. Tied early, the network punts from deep in its own half. Down 4 with two minutes left, it doesn't.
- **Compare drives** called by this network, one that can't see the score or clock, and coaches with the same luck.

Calls, numbers and results come from the simulator. It has no players of its own, so passes are acted out by a [movement model](#a-model-of-how-players-move) trained on NFL tracking data, and blocking, runs and tackles are animated to match the result.

## Results

The score is how often a play caller **beats real coaches' calls** when the teams are equal. Both sides get the same outcomes for the same call, so 50% is even. The defense studies film, so calls used more than coaches use them lose value.

| Play caller | 2020–2023 | 2024, never trained on |
|---|---:|---:|
| Exact best | 55.3% | |
| **Network** | **54.8%** | **55.6%** |
| Real coaches, with its fourth-down calls | 52.6% | 53.3% |
| Real coaches, with its calls on downs 1–3 | 52.2% | |
| Earlier network, which can't see the score or clock | 47.8% | |

- **It gets about 90% of the edge there is to get.** The best possible policy under the same rules can be worked out exactly, by going back from the final whistle through 1.2 billion situations. It wins 55.3%. The network never sees that answer and learns only from 82 million simulated downs.
- **Winning drives is not winning games.** The [earlier network](#one-drive-at-a-time) beats coaches on points per drive but loses to them over a full game. It can't tell when it is losing, so it keeps running late: down 7 with three minutes left it runs 44% of the time, against 7% for the new one.
- **The win chances pass an outside check.** On 38,432 plays from 2024, the solved game predicts the winner as well as nflverse's own win probability model (Brier score 0.157 for both, and 0.074 against 0.072 in the last five minutes). It was never shown who won a game.
- **The edge depends on how fast calls wear out.** That rate is measured from real games but uncertain. The network wins 56.0% if calls never wear out and 52.4% if they wear out three times as fast as measured.
- **2024 is one season.** Redrawing its games five times gave 54.8% to 55.7%. That covers which games were played, not whether the simulator is right.

An edge of 4.8 points is worth about 0.8 wins over 17 games, if real games behaved like this one. [Full report](benchmarks/whole-game.json)

### How it learns to win

1. **The game** ([drive_sim/game.py](drive_sim/game.py), [game.c](drive_sim/game.c)) adds a score, a clock and an opponent to the drive simulator below. How long each play takes comes from real games and depends on the result, the score and the time left. Coaches' calls come from a model of what they do at each score and time, and it includes their late-game habits.
2. **The network** ([drive_sim/win.py](drive_sim/win.py)) plays 1,024 games at once for 80,000 steps. Its only reward is winning, so it has to work out for itself what a field goal is worth when down 2 or down 4.
3. **The solver** plays no part in training. It grades the result.

As before, the network pays a small penalty for straying from what coaches call, because the data runs thin far from real play calling.

## One drive at a time

The first realistic version maximized **net expected points per drive** from the 25-yard line: points scored, minus what the other team can expect from where it takes over. It learned in a drive simulator fit to 135,271 plays from 2020 to 2023 and was graded on a second one fit only to 2024. The whole game above is built on the same simulator and defense.

| Policy | 2020–2023, usual defense | 2020–2023, defense adjusts | 2024, defense adjusts | 2024 gap to coaches (90% range) |
|---|---:|---:|---:|---:|
| **Agent** | 1.02 | **0.95** | **1.03** | **+0.09 to +0.13** |
| Same agent, trained without an adjusting defense | **1.18** | 0.88 | 0.93 | −0.23 to +0.16 |
| Real coaches, with that agent's fourth-down calls | 0.96 | 0.93 | 1.02 | +0.08 to +0.11 |
| Real coaches' calls | 0.86 | 0.83 | 0.92 | |

- **Most of the first result did not survive.** Trained against defenses that never react, the network beat coaches by 0.33, mostly by throwing deep twice as often. Once the defense adjusts, that lead is 0.05, and on downs 1–3 it does worse than coaches.
- **Fourth down did survive.** Going for it more is worth about 0.10 however the defense reacts, and it accounts for most of the new agent's lead.
- **It is close to the best possible answer.** The game is small enough to solve exactly. The best policy under the same constraint scores 0.956 against this defense. The agent scores 0.951, and all three training seeds landed within 0.001 of each other.
- **The simulator passes an outside check.** Coaches' calls score 0.86 in it. nflverse's own expected points model gives 0.92 for the same spot.

[Full report](benchmarks/adjusting-defense.json) · [Report without the adjusting defense](benchmarks/drive-sim.json), with the simpler rules and the first DQN

### How the defense adjusts

It knows how often the offense makes each call in each situation, but not which call is coming. It has two responses, both measured from real games:

1. **It picks a look:** fewer, as many or more defenders in the box than usual, with one or two deep safeties. The effect of each look comes from how 124,000 plays turned out, controlling for situation, formation, personnel and season. Two deep safeties do not make deep passes worse so much as rarer, by about a fifth. Looks cost every offense about the same, so they barely change the gap.
2. **It studies film.** When a real team has made a call more than usual over its last four games, that call does worse. Each extra 10 points of deep share costs 0.15 points per deep pass (standard error 0.07), against 0.02 for runs and short passes.

The second number decides most of this, and it is uncertain. The 2024 ranges above draw it anew each time. The agent stays ahead of coaches even if calls wear out three times as fast as measured. The version trained without this defense falls behind at about 1.2 times.

It is also a hard test on purpose. Teams go back to what just worked, which makes calls look like they wear out faster than they do, and three other ways of measuring it found no wear. In the other direction, the network throws deep more than any real team has, so its cost is an extrapolation.

### What changed from the first DQN

The first agent never kicked or punted. Its simulator gave short and deep passes the same results, made every field goal inside the 40 automatic and had no turnovers.

| | First version | Now |
|---|---|---|
| Passes | One shared distribution | Separate short and deep outcomes |
| Turnovers | None | Interceptions, fumbles and returns |
| Field goals | Always good inside the 40 | Make rate by distance, 96% from 30 and 47% from 60 |
| Punts | Fixed −0.5 | Real landing spots, valued by field position |
| Reward | First downs and touchdowns | Net expected points |
| Defense | Never reacts | Picks its look and studies film |
| Evaluation | Same data, one seed | Held-out season, several seeds, exact values |

The agent also pays a small penalty for drifting from what coaches call. Without it, the best policy throws deep on most early downs, because the data runs thin that far from real play calling. That unrestricted policy scores 1.96 against defenses that never react, and the number should not be believed.

### Reproduce it

```bash
pip install -r requirements.txt
pip install torch==2.7.0 --index-url https://download.pytorch.org/whl/cpu
python -m unittest test_replay test_game  # checks the saved models, no download, needs a C compiler
python -m drive_sim.train             # refits everything, about 30 minutes on two CPU cores
python -m drive_sim.adjust            # fits the defense and trains against it, about 40 more
python -m drive_sim.win               # learns to win whole games, about two hours
python export_replay.py               # records the drives in docs/drives.json
python export_network.py              # packs the networks for the browser in docs/network.json
```

```mermaid
flowchart TD
  A[nflverse plays, 2020 to 2023] --> B[Outcome model for each call]
  A --> C[Kicks, punts and turnovers]
  A --> D[Model of what coaches call]
  B --> E[Drive simulator]
  C --> E
  A --> H[How real defenses line up]
  A --> W[How fast a call wears out]
  H --> I[Defense that adjusts]
  W --> I
  E --> F[Q-network, three seeds]
  D --> F
  I <--> F
  E --> G[Exact best policy]
  E --> K[Whole game with score and clock]
  I --> K
  K --> L[Q-network that plays to win]
  K --> M[Exact win chances]
  L --> J
  M --> J
  I --> G
  F --> J[Graded on a 2024 simulator]
  G --> J
```

### Limits

- No timeouts, onside kicks, penalties, weather or difference in team strength. Overtime counts as half a win.
- Play results come from the first 28 minutes of each half, so late plays are assumed to gain what the same call gains earlier.
- With a lead of 1 or 2 in the last two minutes, the coaches' model passes more than real coaches do. Correcting that lowers the network's 54.8% by 0.05 points.
- Sacks and scrambles have no recorded depth, so short and deep passes share the same pressure risk. Deep passes probably carry more.
- A deep pass is only recorded when it is thrown. In 2023 tracking data, plays where receivers ran deep gained about 0.11 points more than others whoever got the ball, which fits what the simulator assumes, but that data leaves out sacks.
- Coaches choose when to call each play. The model adjusts for down, distance and field position, but not for matchups.

## A model of how players move

On passes, the quarterback, five receivers and seven defenders in the replay follow a small neural network, not a script. Every tenth of a second each player looks at every other player, updates a memory and chooses an acceleration. Defenders are not told where the ball is going until it is thrown.

It is trained on 10,305 plays from weeks 1–14 of the 2023 season and graded on 3,067 plays from weeks 15–18. The error covers the time the ball is in the air, using the [Big Data Bowl 2026](https://www.kaggle.com/competitions/nfl-big-data-bowl-2026-prediction) metric (RMSE per axis, in yards).

| Prediction | Held-out error |
|---|---:|
| **Movement model** | **0.66** |
| Keep the same velocity, target runs to the ball | 1.58 |
| Keep the same velocity | 1.63 |

The targeted receiver is off by 0.43 and defenders by 0.73. For scale, the competition was won at 0.463 on different games. This model has 93,000 parameters, trains in about 50 minutes on two CPU cores and also plays whole downs from the snap, which that contest did not ask for. Over a whole down it is much less certain: after three to five seconds, held-out defenders end up 3.9 yards off per axis, because many coverages fit the same formation.

For the replay, the recorded result fixes the call and the gain. The model acts out 96 versions of each pass, and the one whose separation best fits the result is kept. [Report](benchmarks/movement.json)

```bash
python -m movement.train      # needs your own copy of the tracking data
python -m movement.generate   # writes docs/motion.json
```

The tracking data is not in this repository. The NFL's rules allow non-commercial use and forbid passing the data on, so download it from Kaggle into `data/tracking/`. The code in `movement/` and the trained weights in `models/movement.pt` are released under the [Apache 2.0 license](movement/LICENSE). That license does not cover the tracking data, which stays under the competition's rules.

## The first version

On [34,902 plays from the 2024 season](https://github.com/Jkrek/rl-football-play-caller/actions/runs/49469124797), each policy faced the same 1,000 random seeds. The simulator sampled gains from historical situations. These percentages describe simulated drives.

| Policy | Mean reward | Drives with points |
|---|---:|---:|
| Always run | 5.660 | 51.6% |
| Trained DQN | 5.498 | 51.5% |
| Situational | 4.640 | 64.1% |
| Always pass | 3.297 | 38.3% |
| Uniform random | 0.250 | 3.1% |

The DQN trailed the situational rule by **12.6 percentage points** in scoring frequency. The environment rewards first downs and touchdowns, while the situational rule takes automatic field goals in range on fourth down. The two metrics favor different behavior. [Inputs and results](benchmarks/nfl-2024.json)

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

## Run the 3D replay locally

```bash
python -m http.server --directory docs
```

Open http://localhost:8000. To record different drives, change `CONTEXTS` in [export_replay.py](export_replay.py). [tools/record_gif.py](tools/record_gif.py) makes the GIF above. [docs/network.test.mjs](docs/network.test.mjs) checks that the browser's network gives the same answers as the Python one.

The player is modeled, rigged and animated in Blender by [tools/player/build.py](tools/player/build.py), which exports [docs/player.glb](docs/player.glb). In the browser, arms are then bent to meet the ball on catches and handoffs, and the carrier on tackles. [tools/stadium/build.py](tools/stadium/build.py) does the same for the stadium. The motion data was obtained from [mocap.cs.cmu.edu](http://mocap.cs.cmu.edu). The database was created with funding from NSF EIA-0196217.

## Train and evaluate the first version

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

## Design choices in the first version

- Each drive starts at the offense’s 20. A first down earns one reward unit, a touchdown adds six and a turnover on downs costs three. A punt ends the drive for −0.5. Drives stop after 30 plays.
- Both pass actions currently use the same empirical pass distribution. Sparse buckets drop the field-position constraint, then fall back to a small random gain or loss.
- There is no clock, opposing possession or defensive response. A field goal always succeeds within 40 yards of the goal line. Reward and scoreboard points measure different things.

## Frozen policy evaluation

With the base requirements and PyTorch 2.7 installed, run `python historical.py`. It reads only the Q-network weights from the original checkpoint, downloads [nflverse 2024 play-by-play](https://github.com/nflverse/nflverse-data/releases/tag/pbp) and compares five policies on 1,000 simulated drives each. This evaluates decisions against a later season’s conditional yardage distributions. Actual coaches and opponents would react to the policy. The simulator cannot capture those reactions. The JSON report records both input hashes.
