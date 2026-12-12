"""Run from the repository root: python3 -m rl_lab --help."""

import argparse
import json
from pathlib import Path
import random
import time

from .benchmark import run_benchmark
from .dp import value_iteration, policy_iteration
from .env import FrozenLake, MAPS


def main():
    parser = argparse.ArgumentParser(description="Dynamic programming on FrozenLake-v1")
    commands = parser.add_subparsers(dest="command", required=True)
    train = commands.add_parser("train", help="Plan and save a policy/value table")
    train.add_argument("--algorithm", choices=("vi", "pi"), default="vi")
    train.add_argument("--map", choices=MAPS, default="small")
    train.add_argument("--slip", type=float, default=2/3)
    train.add_argument("--gamma", type=float, default=0.95)
    train.add_argument("--tolerance", type=float, default=1e-10)
    train.add_argument("--output", type=Path, default=Path("results/policy.json"))
    play = commands.add_parser("play", help="Watch an agent or play with W/A/S/D")
    play.add_argument("--model", type=Path, default=Path("results/policy.json"))
    play.add_argument("--human", action="store_true")
    play.add_argument("--seed", type=int, default=7)
    play.add_argument("--delay", type=float, default=0.15)
    play.add_argument("--max-steps", type=int, default=None)
    bench = commands.add_parser("benchmark", help="Reproduce all four experiments")
    bench.add_argument("--output", default="results")
    bench.add_argument("--episodes-per-seed", type=int, default=1000)
    bench.add_argument("--repeats", type=int, default=7)
    args = parser.parse_args()
    if args.command == "benchmark":
        run_benchmark(args.output, args.episodes_per_seed, args.repeats)
    elif args.command == "train":
        mdp = FrozenLake(MAPS[args.map], slip=args.slip)
        solver = value_iteration if args.algorithm == "vi" else policy_iteration
        result = solver(mdp, args.gamma, args.tolerance)
        model = {"schema_version": 2, "environment_name": "FrozenLake-v1",
                 "environment": mdp.config(), "gamma": args.gamma,
                 "result": result.to_dict()}
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(model, indent=2) + "\n")
        print(mdp.render(policy=result.policy))
        print(f"Saved {args.output}; residual={result.optimality_residual:.3e}, "
              f"action backups={result.action_backups}")
    else:
        if args.delay < 0 or (args.max_steps is not None and args.max_steps < 1):
            parser.error("delay must be nonnegative; max-steps must be positive")
        model = json.loads(args.model.read_text())
        if model.get("schema_version") != 2 or model.get("environment_name") != "FrozenLake-v1":
            parser.error("Expected a FrozenLake schema-v2 model; rerun train")
        mdp = FrozenLake(**model["environment"])
        max_steps = args.max_steps if args.max_steps is not None else mdp.max_steps
        policy = model["result"]["policy"]
        rng, state, total = random.Random(args.seed), mdp.start, 0.0
        print("FrozenLake-v1 | @ agent | G goal | H hole | F frozen | W/A/S/D + Enter")
        print(mdp.render(state=state))
        for step in range(1, max_steps + 1):
            if args.human:
                command = input("Move (w/a/s/d, q to quit): ").strip().lower()
                while command not in ("w", "a", "s", "d", "q"):
                    command = input("Use w/a/s/d or q: ").strip().lower()
                if command == "q":
                    return
                action = {"a": 0, "s": 1, "d": 2, "w": 3}[command]
            else:
                action = policy[state]
                time.sleep(args.delay)
            state, reward, terminated = mdp.step(state, action, rng)
            total += reward
            print(f"\nStep {step}: intended {mdp.action_names[action]}, reward {reward:+.2f}")
            print(mdp.render(state=state))
            if terminated:
                print(f"{'GOAL REACHED!' if state == mdp.goal else 'FELL INTO A HOLE.'} Return={total:.2f}")
                break
        else:
            print(f"Time limit reached (truncated, not terminal). Return={total:.2f}")


if __name__ == "__main__":
    main()
