from collections import defaultdict
import importlib.util
import random
import unittest

from rl_lab.env import FrozenLake, MAPS
from rl_lab.dp import value_iteration, policy_iteration
from rl_lab.evaluation import finite_horizon_metrics


class FrozenLakeTests(unittest.TestCase):
    def test_standard_maps_rewards_and_action_ids(self):
        env = FrozenLake(slip=0)
        self.assertEqual(env.rows, ("SFFF", "FHFH", "FFFH", "HFFG"))
        self.assertEqual(env.action_names, ("left", "down", "right", "up"))
        self.assertEqual(env.step(0, 0, random.Random(0)), (0, 0, False))
        self.assertEqual(env.step(0, 1, random.Random(0)), (4, 0, False))
        self.assertEqual(env.step(4, 2, random.Random(0)), (5, 0, True))
        self.assertEqual(env.step(14, 2, random.Random(0)), (15, 1, True))
        self.assertEqual(env.max_steps, 100)
        self.assertEqual(FrozenLake(MAPS["large"]).max_steps, 200)

    def test_standard_slipping_probabilities(self):
        env = FrozenLake()
        # At the start, LEFT slips UP (boundary), LEFT (boundary), DOWN.
        outcomes = {t.next_state: t.probability for t in env.P[0][0]}
        self.assertAlmostEqual(outcomes[0], 2/3)
        self.assertAlmostEqual(outcomes[4], 1/3)
        for row in env.P:
            for transitions in row:
                self.assertAlmostEqual(sum(t.probability for t in transitions), 1)

    def test_standard_chain_and_time_limit_values(self):
        env = FrozenLake(("SFFG",), slip=0)
        for solver in (value_iteration, policy_iteration):
            result = solver(env, gamma=0.9)
            self.assertAlmostEqual(result.values[0], 0.9**2)
            self.assertEqual(result.policy[:3], [2, 2, 2])
            short = finite_horizon_metrics(env, result.policy, gamma=0.9, max_steps=2)
            enough = finite_horizon_metrics(env, result.policy, gamma=0.9, max_steps=3)
            self.assertEqual(short["success_probability"], 0)
            self.assertEqual(enough["success_probability"], 1)
            self.assertAlmostEqual(enough["expected_discounted_return"], 0.81)

    @unittest.skipUnless(importlib.util.find_spec("gymnasium"), "Install .[reference] for official-kernel checks")
    def test_every_transition_against_gymnasium(self):
        import gymnasium as gym
        for name, map_name in (("small", "4x4"), ("large", "8x8")):
            for slippery in (False, True):
                env = FrozenLake(MAPS[name], slip=2/3 if slippery else 0)
                reference = gym.make("FrozenLake-v1", map_name=map_name, is_slippery=slippery,
                                     max_episode_steps=env.max_steps)
                try:
                    self.assertEqual(reference.unwrapped.desc.tolist(),
                                     [[cell.encode() for cell in row] for row in env.rows])
                    for s in range(env.n_states):
                        for a in range(env.n_actions):
                            expected = defaultdict(float)
                            for probability, nxt, reward, done in reference.unwrapped.P[s][a]:
                                expected[(int(nxt), float(reward), bool(done))] += probability
                            actual = {(t.next_state, t.reward, t.terminated): t.probability
                                      for t in env.P[s][a]}
                            self.assertEqual(set(actual), set(expected))
                            for outcome in actual:
                                self.assertAlmostEqual(actual[outcome], expected[outcome], places=14)
                finally:
                    reference.close()


if __name__ == "__main__":
    unittest.main()
