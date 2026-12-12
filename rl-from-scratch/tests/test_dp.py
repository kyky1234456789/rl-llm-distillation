import math
import random
from types import SimpleNamespace
import unittest

from rl_lab.dp import (action_value, evaluate_policy, optimality_residual,
                       value_iteration, policy_iteration)
from rl_lab.env import GridWorld, MAPS, Transition
from rl_lab.evaluation import rollout, evaluate


class EnvironmentTests(unittest.TestCase):
    def test_normalized_kernel_and_absorbing_terminals(self):
        for slip in (0, 0.2, 1):
            env = GridWorld(slip=slip)
            for s in range(env.n_states):
                for a in range(env.n_actions):
                    self.assertAlmostEqual(sum(t.probability for t in env.P[s][a]), 1)
                    for t in env.P[s][a]:
                        self.assertGreater(t.probability, 0)
                        self.assertEqual(t.terminated, t.next_state in env.terminals)
                    if s in env.terminals:
                        self.assertEqual(env.P[s][a], (Transition(1, s, 0, True),))

    def test_boundary_and_terminal_rewards(self):
        env = GridWorld(("SHG",), slip=0)
        self.assertEqual(env.step(0, 0, random.Random(0)), (0, -0.01, False))
        self.assertEqual(env.step(0, 1, random.Random(0)), (1, -1.0, True))
        goal_env = GridWorld(("SG",), slip=0)
        self.assertEqual(goal_env.step(0, 1, random.Random(0)), (1, 1.0, True))

    def test_sampling_agrees_with_model(self):
        env = GridWorld(slip=0.4)
        rng, counts, n = random.Random(42), {}, 20000
        for _ in range(n):
            state, _, _ = env.step(0, 1, rng)
            counts[state] = counts.get(state, 0) + 1
        for t in env.P[0][1]:
            self.assertLess(abs(counts.get(t.next_state, 0) / n - t.probability), 0.015)

    def test_invalid_maps(self):
        for rows in ((), ("SG", "..G"), ("..",), ("SXG",)):
            with self.assertRaises(ValueError):
                GridWorld(rows)
        for slip in (-0.1, 1.1, math.nan):
            with self.assertRaises(ValueError):
                GridWorld(slip=slip)


class AlgorithmTests(unittest.TestCase):
    def test_chain_against_closed_form(self):
        env = GridWorld(("S..G",), slip=0)
        for solver in (value_iteration, policy_iteration):
            result = solver(env, gamma=0.9)
            self.assertAlmostEqual(result.values[2], 1.0, places=8)
            self.assertAlmostEqual(result.values[1], 0.89, places=8)
            self.assertAlmostEqual(result.values[0], 0.791, places=8)
            self.assertEqual(result.values[3], 0)
            self.assertEqual(result.policy[:3], [1, 1, 1])

    def test_policy_evaluation_self_loop_closed_form(self):
        env = GridWorld(("SG",), slip=0)
        values, _ = evaluate_policy(env, [0, 0], gamma=0.9, tolerance=1e-12)
        self.assertAlmostEqual(values[0], -0.01 / (1 - 0.9), places=10)

    def test_terminal_transition_never_bootstraps(self):
        env = GridWorld(("SG",), slip=0)
        self.assertEqual(action_value(env, 0, 1, [0, 9999], 0.95), 1)

    def test_random_mdps_against_exact_policy_enumeration(self):
        # Independent oracle: enumerate four policies in a two-state continuing
        # MDP and solve each 2x2 Bellman linear system analytically.
        rng, gamma = random.Random(19), 0.87
        for _ in range(20):
            P = []
            for s in range(2):
                actions = []
                for a in range(2):
                    p, reward = rng.random(), rng.uniform(-1, 1)
                    actions.append((Transition(p, 0, reward, False),
                                    Transition(1 - p, 1, reward, False)))
                P.append(tuple(actions))
            env = SimpleNamespace(n_states=2, n_actions=2, active_states=(0, 1),
                                  terminals=frozenset(), P=P)
            exact = []
            for a in range(2):
                for b in range(2):
                    p, q = P[0][a][0].probability, P[1][b][0].probability
                    r, t = P[0][a][0].reward, P[1][b][0].reward
                    aa, bb, cc, dd = 1-gamma*p, -gamma*(1-p), -gamma*q, 1-gamma*(1-q)
                    det = aa*dd-bb*cc
                    exact.append(((r*dd-bb*t)/det, (aa*t-r*cc)/det))
            optimal = [max(v[s] for v in exact) for s in range(2)]
            for solver in (value_iteration, policy_iteration):
                result = solver(env, gamma, 1e-11)
                for actual, expected in zip(result.values, optimal):
                    self.assertAlmostEqual(actual, expected, places=8)

    def test_both_solvers_agree_in_game(self):
        for name in MAPS:
            for slip in (0, 0.2, 1):
                env = GridWorld(MAPS[name], slip=slip)
                vi, pi = value_iteration(env), policy_iteration(env)
                self.assertLess(max(abs(a-b) for a,b in zip(vi.values, pi.values)), 1e-8)
                for result in (vi, pi):
                    self.assertLessEqual(optimality_residual(env, result.values, 0.95), 1e-10)

    def test_zero_discount_and_failure_limits(self):
        env = GridWorld(("S.G",), slip=0)
        for solver in (value_iteration, policy_iteration):
            result = solver(env, gamma=0)
            self.assertEqual(result.values, [-0.01, 1, 0])
            with self.assertRaises(RuntimeError):
                solver(GridWorld(), max_iterations=1)
            for gamma in (-0.1, 1, math.nan):
                with self.assertRaises(ValueError):
                    solver(env, gamma=gamma)
        with self.assertRaises(RuntimeError):
            evaluate_policy(env, [0, 0, 0], max_sweeps=1)

    def test_rollout_reproducibility_and_truncation(self):
        env = GridWorld(("S.G",), slip=0)
        policy = value_iteration(env).policy
        a = rollout(env, policy, seed=13)
        self.assertEqual(a, rollout(env, policy, seed=13))
        self.assertTrue(a["success"])
        self.assertEqual(a["steps"], 2)
        stuck = rollout(env, [0, 0, 0], max_steps=3)
        self.assertTrue(stuck["truncated"])
        self.assertFalse(stuck["success"])
        scores = evaluate(env, policy, seeds=(1, 2), episodes_per_seed=10)
        self.assertEqual(scores["success_rate"], 1)
        self.assertEqual(scores["truncations"], 0)


if __name__ == "__main__":
    unittest.main()
