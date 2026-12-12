"""Seeded rollouts and transparent, bounded-episode evaluation."""

import math
import random
import statistics


def finite_horizon_metrics(mdp, policy, gamma=0.95, max_steps=100):
    """Exact model return/success for the same capped horizon as rollouts.

    This backward recursion is an evaluation diagnostic, not a trained policy.
    A None policy means the uniform-random baseline.
    """
    if max_steps < 1 or not 0 <= gamma <= 1:
        raise ValueError("Invalid horizon or gamma")
    values, successes = [0.0] * mdp.n_states, [0.0] * mdp.n_states
    for _ in range(max_steps):
        next_values, next_successes = [0.0] * mdp.n_states, [0.0] * mdp.n_states
        for s in mdp.active_states:
            actions = range(mdp.n_actions) if policy is None else (policy[s],)
            for a in actions:
                for t in mdp.P[s][a]:
                    weight = t.probability / len(actions)
                    next_values[s] += weight * (t.reward + gamma * (not t.terminated) * values[t.next_state])
                    next_successes[s] += weight * (
                        (t.terminated and t.next_state == mdp.goal)
                        + (not t.terminated) * successes[t.next_state])
        values, successes = next_values, next_successes
    return {"expected_discounted_return": values[mdp.start],
            "success_probability": successes[mdp.start]}


def rollout(mdp, policy, gamma=0.95, seed=0, max_steps=200):
    if max_steps < 1:
        raise ValueError("max_steps must be positive")
    # Separate action and transition RNGs: transition draws stay paired across
    # policies for an episode until one policy terminates.
    dynamics_rng = random.Random(seed)
    action_rng = random.Random(seed + 1000000007)
    state, total, discounted, discount = mdp.start, 0.0, 0.0, 1.0
    trajectory = [state]
    for step in range(1, max_steps + 1):
        action = action_rng.randrange(mdp.n_actions) if policy is None else policy[state]
        state, reward, terminated = mdp.step(state, action, dynamics_rng)
        trajectory.append(state)
        total += reward
        discounted += discount * reward
        discount *= gamma
        if terminated:
            return {"success": state == mdp.goal, "truncated": False,
                    "steps": step, "return": total, "discounted_return": discounted,
                    "trajectory": trajectory}
    return {"success": False, "truncated": True, "steps": max_steps,
            "return": total, "discounted_return": discounted, "trajectory": trajectory}


def wilson_interval(successes, n, z=1.959963984540054):
    p = successes / n
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    radius = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return [max(0.0, center - radius), min(1.0, center + radius)]


def evaluate(mdp, policy, gamma=0.95, seeds=(11, 22, 33, 44, 55),
             episodes_per_seed=1000, max_steps=200):
    if not seeds or episodes_per_seed < 1 or episodes_per_seed >= 1000000:
        raise ValueError("Need seeds and 1..999999 episodes per seed")
    all_episodes, by_seed = [], []
    for seed in seeds:
        episodes = [rollout(mdp, policy, gamma, seed * 1000000 + i, max_steps)
                    for i in range(episodes_per_seed)]
        by_seed.append({"seed": seed,
                        "success_rate": statistics.mean(e["success"] for e in episodes),
                        "mean_discounted_return": statistics.mean(
                            e["discounted_return"] for e in episodes)})
        all_episodes.extend(episodes)
    n = len(all_episodes)
    successes = sum(e["success"] for e in all_episodes)
    discounted = [e["discounted_return"] for e in all_episodes]
    return {"episodes": n, "successes": successes,
            "success_rate": successes / n,
            "success_ci95": wilson_interval(successes, n),
            "truncations": sum(e["truncated"] for e in all_episodes),
            "mean_steps": statistics.mean(e["steps"] for e in all_episodes),
            "mean_return": statistics.mean(e["return"] for e in all_episodes),
            "mean_discounted_return": statistics.mean(discounted),
            "discounted_return_se": statistics.stdev(discounted) / math.sqrt(n) if n > 1 else 0.0,
            "by_seed": by_seed}
