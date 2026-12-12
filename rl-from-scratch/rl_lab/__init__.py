"""A dependency-free, progressively structured reinforcement learning lab."""

from .dp import evaluate_policy, policy_iteration, value_iteration
from .env import FrozenLake, GridWorld

__all__ = ["FrozenLake", "GridWorld", "evaluate_policy", "policy_iteration", "value_iteration"]
__version__ = "0.3.0"
