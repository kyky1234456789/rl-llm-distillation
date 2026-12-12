"""An explicit grid MDP and the standard FrozenLake benchmark.

Actions: 0=up, 1=right, 2=down, 3=left. The intended direction has
probability 1-slip; each perpendicular direction has probability slip/2.
Hitting a boundary leaves the agent in place and incurs the step reward.
"""

from dataclasses import dataclass
import math
import random


MAPS = {
    "small": ("SFFF", "FHFH", "FFFH", "HFFG"),
    "large": ("SFFFFFFF", "FFFFFFFF", "FFFHFFFF", "FFFFFHFF",
              "FFFHFFFF", "FHHFFFHF", "FHFFHFHF", "FFFHFFFG"),
}
ACTION_NAMES = ("up", "right", "down", "left")
ARROWS = ("↑", "→", "↓", "←")
DELTAS = ((-1, 0), (0, 1), (1, 0), (0, -1))


@dataclass(frozen=True)
class Transition:
    probability: float
    next_state: int
    reward: float
    terminated: bool


class GridWorld:
    """Finite discounted MDP; simulation and planning use the same kernel."""

    n_actions = 4
    deltas = DELTAS
    action_names = ACTION_NAMES
    arrows = ARROWS

    def __init__(self, rows=MAPS["small"], slip=0.2, step_reward=-0.01,
                 goal_reward=1.0, hole_reward=-1.0):
        self.rows = tuple(rows)
        if (not self.rows or not self.rows[0]
                or any(len(row) != len(self.rows[0]) for row in self.rows)):
            raise ValueError("Map must be a nonempty rectangle")
        cells = "".join(self.rows)
        if set(cells) - set("S.FHG") or cells.count("S") != 1 or cells.count("G") != 1:
            raise ValueError("Map needs one S, one G, and only S F . H G cells")
        if not math.isfinite(slip) or not 0 <= slip <= 1:
            raise ValueError("slip must be finite and in [0, 1]")
        if not all(math.isfinite(x) for x in (step_reward, goal_reward, hole_reward)):
            raise ValueError("Rewards must be finite")
        self.height, self.width = len(self.rows), len(self.rows[0])
        self.n_states = len(cells)
        self.start = cells.index("S")
        self.goal = cells.index("G")
        self.terminals = frozenset(i for i, cell in enumerate(cells) if cell in "HG")
        self.active_states = tuple(s for s in range(self.n_states) if s not in self.terminals)
        self.slip = slip
        self.step_reward, self.goal_reward, self.hole_reward = (
            step_reward, goal_reward, hole_reward)
        self.P = tuple(tuple(self._transitions(s, a) for a in range(4))
                       for s in range(self.n_states))

    def _transitions(self, state, action):
        if state in self.terminals:
            return (Transition(1.0, state, 0.0, True),)
        r, c = divmod(state, self.width)
        outcomes = {}
        for direction, prob in ((action, 1 - self.slip),
                                ((action - 1) % 4, self.slip / 2),
                                ((action + 1) % 4, self.slip / 2)):
            if prob == 0:
                continue
            dr, dc = self.deltas[direction]
            nr, nc = r + dr, c + dc
            if not (0 <= nr < self.height and 0 <= nc < self.width):
                nr, nc = r, c
            nxt = nr * self.width + nc
            reward = (self.goal_reward if nxt == self.goal else
                      self.hole_reward if nxt in self.terminals else self.step_reward)
            key = (nxt, reward, nxt in self.terminals)
            outcomes[key] = outcomes.get(key, 0.0) + prob
        return tuple(Transition(prob, nxt, reward, done)
                     for (nxt, reward, done), prob in outcomes.items())

    def step(self, state, action, rng: random.Random):
        """Sample one transition. Time limits belong to the rollout caller."""
        if not 0 <= state < self.n_states or not 0 <= action < self.n_actions:
            raise ValueError("Invalid state or action")
        draw, total = rng.random(), 0.0
        outcomes = self.P[state][action]
        for transition in outcomes:
            total += transition.probability
            if draw < total:
                return transition.next_state, transition.reward, transition.terminated
        t = outcomes[-1]  # floating-point roundoff at a probability boundary
        return t.next_state, t.reward, t.terminated

    def render(self, state=None, policy=None):
        lines = []
        for r in range(self.height):
            row = []
            for c in range(self.width):
                s = r * self.width + c
                cell = self.rows[r][c]
                if s == state:
                    cell = "@"
                elif policy is not None and s not in self.terminals:
                    cell = self.arrows[policy[s]]
                row.append(cell)
            lines.append(" ".join(row))
        return "\n".join(lines)

    def config(self):
        return {"rows": list(self.rows), "slip": self.slip,
                "step_reward": self.step_reward, "goal_reward": self.goal_reward,
                "hole_reward": self.hole_reward}


class FrozenLake(GridWorld):
    """Standard FrozenLake dynamics, matching Gymnasium's default benchmark.

    0=left, 1=down, 2=right, 3=up. Reward is one on reaching G and
    zero otherwise. slip=2/3 gives three equiprobable directions;
    slip=0 gives the standard non-slippery variant. The rollout caller
    enforces the 100-step (4x4) or 200-step (8x8) time limit.
    The kernel matches Gymnasium, but the simulator uses Python's RNG.
    """

    deltas = ((0, -1), (1, 0), (0, 1), (-1, 0))
    action_names = ("left", "down", "right", "up")
    arrows = ("←", "↓", "→", "↑")

    def __init__(self, rows=MAPS["small"], slip=2/3, step_reward=0.0,
                 goal_reward=1.0, hole_reward=0.0):
        super().__init__(rows, slip, step_reward, goal_reward, hole_reward)

    @property
    def max_steps(self):
        return 100 if self.n_states <= 16 else 200
