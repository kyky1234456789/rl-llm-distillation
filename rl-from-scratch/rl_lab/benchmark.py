"""A reproducible comparison of planning cost and simulated performance."""

from datetime import datetime, timezone
import json
from pathlib import Path
import platform
import statistics
import sys

from .dp import value_iteration, policy_iteration, evaluate_policy
from .env import FrozenLake, MAPS
from .evaluation import evaluate, finite_horizon_metrics


SCENARIOS = (
    ("small_deterministic", "small", 0.0, 0.95),
    ("small_slippery", "small", 2/3, 0.95),
    ("large_slippery", "large", 2/3, 0.95),
    ("large_high_gamma", "large", 2/3, 0.99),
)


def run_benchmark(output="results", episodes_per_seed=1000, repeats=7):
    if repeats < 1:
        raise ValueError("repeats must be positive")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    seeds, tolerance = (11, 22, 33, 44, 55), 1e-10
    data = {
        "metadata": {
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "python": sys.version.split()[0], "platform": platform.platform(),
            "processor": platform.machine(), "tolerance": tolerance,
            "seeds": list(seeds), "episodes_per_seed": episodes_per_seed,
            "environment": "FrozenLake-v1; standard maps and rewards",
            "max_steps_by_map": {"small": 100, "large": 200}, "timing_repeats": repeats,
            "timing_protocol": "one warm-up per solver; alternating solver order per repeat; no rollout time",
            "backup_unit": "one state-action expectation, including greedy policy extraction",
        },
        "scenarios": [],
    }
    solvers = (("value_iteration", value_iteration), ("policy_iteration", policy_iteration))
    for name, map_name, slip, gamma in SCENARIOS:
        mdp = FrozenLake(MAPS[map_name], slip=slip)
        cap = mdp.max_steps
        for _, solver in solvers:
            solver(mdp, gamma, tolerance)  # unrecorded warm-up
        runs = {key: [] for key, _ in solvers}
        for repeat in range(repeats):
            order = solvers if repeat % 2 == 0 else tuple(reversed(solvers))
            for key, solver in order:
                runs[key].append(solver(mdp, gamma, tolerance))
        record = {"name": name, "map_name": map_name, "environment": mdp.config(),
                  "gamma": gamma, "states": mdp.n_states, "max_steps": cap,
                  "nonterminal_states": len(mdp.active_states), "algorithms": {}}
        for key, _ in solvers:
            result = runs[key][0]
            measured = evaluate(mdp, result.policy, gamma, seeds, episodes_per_seed, cap)
            policy_values, _ = evaluate_policy(mdp, result.policy, gamma, 1e-12)
            timings = [r.elapsed_seconds * 1000 for r in runs[key]]
            record["algorithms"][key] = {
                "planning": result.to_dict(), "evaluation": measured,
                "policy_start_value": policy_values[mdp.start],
                "finite_horizon": finite_horizon_metrics(mdp, result.policy, gamma, cap),
                "timing_ms": timings,
                "median_ms": statistics.median(timings),
                "timing_stdev_ms": statistics.stdev(timings) if repeats > 1 else 0.0,
            }
            model = {"schema_version": 2, "environment_name": "FrozenLake-v1",
                     "environment": mdp.config(), "gamma": gamma,
                     "result": result.to_dict()}
            (output / f"{name}_{key}.json").write_text(json.dumps(model, indent=2) + "\n")
        record["random_baseline"] = evaluate(mdp, None, gamma, seeds, episodes_per_seed, cap)
        vi, pi = (record["algorithms"][key]["planning"] for key, _ in solvers)
        record["max_value_difference"] = max(abs(a - b) for a, b in zip(vi["values"], pi["values"]))
        record["policy_disagreements"] = sum(vi["policy"][s] != pi["policy"][s]
                                             for s in mdp.active_states)
        data["scenarios"].append(record)
        print(f"{name}: VI={vi['outer_iterations']} sweeps, "
              f"PI={pi['outer_iterations']} rounds/{pi['evaluation_sweeps']} evaluation sweeps, "
              f"max value gap={record['max_value_difference']:.2e}", flush=True)
    (output / "benchmark.json").write_text(json.dumps(data, indent=2) + "\n")
    return data
