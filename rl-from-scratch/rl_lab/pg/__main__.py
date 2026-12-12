import argparse
import json
from pathlib import Path

from .training import TrainConfig, train, load_checkpoint, evaluate_policy, seed_everything


def main():
    parser = argparse.ArgumentParser(description="From-scratch REINFORCE, AC, A2C and PPO")
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("train")
    run.add_argument("--algorithm", choices=("reinforce", "ac", "a2c", "ppo"), default="ppo")
    run.add_argument("--env", default="Acrobot-v1")
    run.add_argument("--seed", type=int, default=1)
    run.add_argument("--steps", type=int, default=100000)
    run.add_argument("--eval-interval", type=int, default=25000)
    run.add_argument("--eval-episodes", type=int, default=10)
    run.add_argument("--test-episodes", type=int, default=50)
    run.add_argument("--stochastic-test-episodes", type=int, default=20)
    run.add_argument("--gae-lambda", type=float, default=0.95)
    run.add_argument("--output", type=Path, default=Path("results/policy_gradient/manual"))
    evaluate = commands.add_parser("evaluate")
    evaluate.add_argument("checkpoint", type=Path)
    evaluate.add_argument("--episodes", type=int, default=50)
    evaluate.add_argument("--seed-base", type=int, default=20000)
    evaluate.add_argument("--stochastic", action="store_true")
    args = parser.parse_args()
    if args.command == "train":
        config = TrainConfig(algorithm=args.algorithm, env_id=args.env, seed=args.seed,
                             total_steps=args.steps, eval_interval=args.eval_interval,
                             eval_episodes=args.eval_episodes, test_episodes=args.test_episodes,
                             stochastic_test_episodes=args.stochastic_test_episodes,
                             gae_lambda=args.gae_lambda)
        train(config, args.output)
    else:
        seed_everything(0)
        model, saved = load_checkpoint(args.checkpoint)
        print(json.dumps(evaluate_policy(model, saved["config"]["env_id"], args.episodes,
                                         args.seed_base, not args.stochastic), indent=2))


if __name__ == "__main__":
    main()
