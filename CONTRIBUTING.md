# Contributing

Use seeded drives to compare policies. Keep downloaded play data out of Git and distinguish simulator reward from points.

## Before opening a pull request

Follow the setup in the [README](README.md), then run the offline checks from the repository root.

```bash
python -m unittest test_drives test_replay test_movement
node --test docs/plays.test.mjs
python benchmark.py
```

Describe the behavior before and after the change, the command you ran and any remaining limitations. For benchmark changes include the input version, sample count and baseline. Explain any change in a reported metric.
