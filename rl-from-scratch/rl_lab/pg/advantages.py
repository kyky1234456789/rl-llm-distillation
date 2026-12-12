"""Return estimators with explicit termination and truncation semantics."""
import numpy as np


def gae(rewards, values, next_values, terminated, truncated, gamma=0.99, lam=0.95):
    """Arrays are [time, environment]; no trace crosses any episode boundary.

    next_values must refer to the actual step observation, BEFORE reset.
    A time limit bootstraps the critic, but cuts the trace. At the rollout
    boundary the recursion ends while the final transition still bootstraps.
    All targets are numerical arrays, hence detached from the actor gradient.
    """
    if not 0 <= gamma <= 1 or not 0 <= lam <= 1:
        raise ValueError("gamma and lambda must be in [0, 1]")
    arrays = [np.asarray(x) for x in (rewards, values, next_values, terminated, truncated)]
    if len({x.shape for x in arrays}) != 1 or arrays[0].ndim != 2:
        raise ValueError("All inputs must have the same [time, environment] shape")
    rewards, values, next_values, terminated, truncated = arrays
    deltas = rewards + gamma * (~terminated.astype(bool)) * next_values - values
    advantages = np.zeros_like(deltas, dtype=np.float32)
    carry = np.zeros(deltas.shape[1], dtype=np.float32)
    for t in range(len(deltas) - 1, -1, -1):
        mask = ~(terminated[t].astype(bool) | truncated[t].astype(bool))
        carry = deltas[t] + gamma * lam * mask * carry
        advantages[t] = carry
    return advantages, (advantages + values).astype(np.float32)


def reward_to_go(rewards, gamma=0.99):
    """Monte Carlo return for a completed (possibly time-limited) episode."""
    returns = np.zeros(len(rewards), dtype=np.float32)
    carry = 0.0
    for t in range(len(rewards) - 1, -1, -1):
        carry = float(rewards[t]) + gamma * carry
        returns[t] = carry
    return returns
