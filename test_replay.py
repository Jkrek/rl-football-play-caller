import json
from pathlib import Path
import unittest

from benchmark import fixture_env

REPLAY = json.loads(Path("docs/drives.json").read_text())


class ReplayTests(unittest.TestCase):
    """Feed the recorded gains back through the environment and expect the same drive."""

    def test_recorded_drives_match_environment(self):
        for pair in REPLAY["drives"]:
            for policy, drive in pair.items():
                with self.subTest(seed=drive["seed"], policy=policy):
                    env = fixture_env()
                    env.reset()
                    for i, play in enumerate(drive["plays"]):
                        self.assertEqual((env.down, env.distance_to_first, env.yards_to_goal),
                                         (play["down"], play["toGo"], play["yardsToGoal"]))
                        env.outcome_model.sample_yards = lambda **kw: play["yards"]
                        _, reward, done, _, _ = env.step(play["action"])
                        self.assertEqual(reward, play["reward"])
                        self.assertEqual(done, i == len(drive["plays"]) - 1)
                    self.assertEqual(env.team_score, drive["points"])

    def test_agent_takes_highest_q_value(self):
        for pair in REPLAY["drives"]:
            for play in pair["agent"]["plays"]:
                self.assertEqual(play["action"], play["q"].index(max(play["q"])))

    def test_summary_matches_published_benchmark(self):
        published = json.loads(Path("benchmarks/nfl-2024.json").read_text())
        for name, key in [("agent", "dqn"), ("rule", "situational")]:
            self.assertEqual(REPLAY["summary"][name]["meanReward"], published[key]["mean_reward"])


if __name__ == "__main__":
    unittest.main()
