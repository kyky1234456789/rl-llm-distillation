"""Synchronous Bellman updates; no numerical libraries or hidden solvers."""

from dataclasses import dataclass, asdict
import math
from time import perf_counter


@dataclass
class DPResult:
    algorithm: str
    values: list[float]
    policy: list[int]
    outer_iterations: int
    evaluation_sweeps: int
    action_backups: int
    optimality_residual: float
    elapsed_seconds: float
    history: list[dict]

    def to_dict(self):
        return asdict(self)


def _validate(gamma, tolerance, limit):
    if not math.isfinite(gamma) or not 0 <= gamma < 1:
        raise ValueError("gamma must be finite and in [0, 1)")
    if not math.isfinite(tolerance) or tolerance <= 0:
        raise ValueError("tolerance must be finite and positive")
    if not isinstance(limit, int) or limit < 1:
        raise ValueError("iteration limit must be a positive integer")


def action_value(mdp, state, action, values, gamma):
    # A terminal transition must never bootstrap, even if values[next] != 0.
    return sum(t.probability * (t.reward + gamma * values[t.next_state]
                               * (not t.terminated))
               for t in mdp.P[state][action])


def _greedy(mdp, values, gamma, old_policy=None):
    policy = [0] * mdp.n_states
    targets = [0.0] * mdp.n_states
    for state in mdp.active_states:
        qs = [action_value(mdp, state, a, values, gamma) for a in range(mdp.n_actions)]
        best = max(range(mdp.n_actions), key=qs.__getitem__)
        # Retain the old action on EXACT ties. Otherwise choose the lowest index.
        # No tolerance here: near-ties should not hide a real improvement.
        if old_policy is not None and qs[old_policy[state]] == qs[best]:
            best = old_policy[state]
        policy[state], targets[state] = best, max(qs)
    return policy, targets


def optimality_residual(mdp, values, gamma):
    _, targets = _greedy(mdp, values, gamma)
    return max(abs(targets[s] - values[s]) for s in range(mdp.n_states))


def evaluate_policy(mdp, policy, gamma=0.95, tolerance=1e-10,
                    max_sweeps=100000, initial_values=None):
    """Return (V, sweeps) when ||T_pi V_old - V_old||_infinity <= tolerance.

    The returned, updated V also has policy residual <= gamma*tolerance.
    For a discounted MDP, ||V - V_pi|| <= gamma*tolerance/(1-gamma).
    """
    _validate(gamma, tolerance, max_sweeps)
    if len(policy) != mdp.n_states or any(
            not isinstance(a, int) or not 0 <= a < mdp.n_actions for a in policy):
        raise ValueError("policy must contain one valid integer action per state")
    values = [0.0] * mdp.n_states if initial_values is None else list(initial_values)
    if len(values) != mdp.n_states or not all(math.isfinite(v) for v in values):
        raise ValueError("initial_values must have one finite value per state")
    for s in mdp.terminals:
        values[s] = 0.0
    for sweep in range(1, max_sweeps + 1):
        updated = [0.0] * mdp.n_states
        for s in mdp.active_states:
            updated[s] = action_value(mdp, s, policy[s], values, gamma)
        delta = max(abs(a - b) for a, b in zip(updated, values))
        values = updated
        if delta <= tolerance:
            return values, sweep
    raise RuntimeError("Policy evaluation did not converge within max_sweeps")


def value_iteration(mdp, gamma=0.95, tolerance=1e-10, max_iterations=100000):
    """Repeatedly apply T_*; stop only after a checked optimality residual."""
    _validate(gamma, tolerance, max_iterations)
    started = perf_counter()
    values = [0.0] * mdp.n_states
    history = []
    backups = 0
    for iteration in range(max_iterations + 1):
        policy, updated = _greedy(mdp, values, gamma)
        backups += len(mdp.active_states) * mdp.n_actions
        residual = max(abs(a - b) for a, b in zip(updated, values))
        history.append({"action_backups": backups, "residual": residual})
        if residual <= tolerance:
            return DPResult("value_iteration", values, policy, iteration, 0,
                            backups, residual, perf_counter() - started, history)
        if iteration < max_iterations:
            values = updated
    raise RuntimeError("Value iteration did not converge within max_iterations")


def policy_iteration(mdp, gamma=0.95, tolerance=1e-10,
                     max_iterations=1000, max_eval_sweeps=100000):
    """Evaluate then improve; finite-tolerance approximation of textbook PI.

    Initialize every action to index zero. Warm-start with the previous V.
    Require BOTH policy stability and a small optimality residual before return.
    """
    _validate(gamma, tolerance, max_iterations)
    _validate(gamma, tolerance, max_eval_sweeps)
    started = perf_counter()
    policy, values = [0] * mdp.n_states, [0.0] * mdp.n_states
    history, total_sweeps, backups = [], 0, 0
    for iteration in range(1, max_iterations + 1):
        values, sweeps = evaluate_policy(mdp, policy, gamma, tolerance,
                                         max_eval_sweeps, values)
        total_sweeps += sweeps
        backups += sweeps * len(mdp.active_states)
        improved, targets = _greedy(mdp, values, gamma, policy)
        backups += len(mdp.active_states) * mdp.n_actions
        residual = max(abs(a - b) for a, b in zip(targets, values))
        history.append({"action_backups": backups, "residual": residual})
        stable = improved == policy
        policy = improved
        if stable and residual <= tolerance:
            return DPResult("policy_iteration", values, policy, iteration,
                            total_sweeps, backups, residual,
                            perf_counter() - started, history)
    raise RuntimeError("Policy iteration did not converge within max_iterations")
