"""Actual on-policy training loops; no third-party RL implementation."""
from dataclasses import asdict, dataclass
import json
import math
import platform
from pathlib import Path
import random
import time

import gymnasium as gym
import numpy as np
import torch

from .advantages import gae, reward_to_go
from .losses import clipped_policy_loss, clipped_value_loss
from .networks import ActorCritic


@dataclass
class TrainConfig:
    algorithm: str = "ppo"
    env_id: str = "Acrobot-v1"
    seed: int = 1
    total_steps: int = 100000
    eval_interval: int = 25000
    eval_episodes: int = 10
    test_episodes: int = 50
    stochastic_test_episodes: int = 20
    gamma: float = 0.99
    gae_lambda: float = 0.95
    ppo_epochs: int = 4
    minibatch_size: int = 64
    clip_coef: float = 0.2
    value_clip: float = 0.2
    value_coef: float = 0.5
    target_kl: float = 0.03
    max_grad_norm: float = 0.5
    reinforce_episodes: int = 8

    def resolved(self):
        if self.algorithm not in ("reinforce", "ac", "a2c", "ppo"):
            raise ValueError("Unknown algorithm")
        if self.total_steps <= 0 or self.eval_interval <= 0 or self.test_episodes <= 0:
            raise ValueError("Budgets must be positive")
        if not 0 <= self.gamma < 1 or not 0 <= self.gae_lambda <= 1:
            raise ValueError("Invalid discount or lambda")
        n_envs = 8 if self.algorithm in ("a2c", "ppo") else 1
        if self.total_steps % n_envs or self.eval_interval % n_envs:
            raise ValueError("Step budget and evaluation interval must be divisible by n_envs")
        return {
            "n_envs": n_envs,
            "rollout_steps": {"ac": 1, "a2c": 5, "ppo": 128, "reinforce": None}[self.algorithm],
            "learning_rate": {"ac": 3e-4, "a2c": 7e-4, "ppo": 3e-4, "reinforce": 1e-3}[self.algorithm],
            "reward_scale": {"Acrobot-v1": 1.0, "Pendulum-v1": 0.1,
                             "LunarLander-v3": 0.01}.get(self.env_id, 1.0),
        }


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)


def atomic_json(path, data):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def evaluate_policy(model, env_id, episodes=10, seed_base=10000, deterministic=True):
    """Evaluation owns its environment and RNG context; it cannot change training."""
    env = gym.make(env_id)
    returns, lengths, terminations, truncations = [], [], 0, 0
    try:
        with torch.random.fork_rng(), torch.no_grad():
            torch.manual_seed(seed_base)
            for i in range(episodes):
                obs, _ = env.reset(seed=seed_base+i)
                total, length = 0.0, 0
                while True:
                    action, _, _, _ = model.sample(torch.as_tensor(obs[None], dtype=torch.float32), deterministic)
                    actual = int(action.item()) if model.discrete else action[0].numpy()
                    obs, reward, terminated, truncated, _ = env.step(actual)
                    total += float(reward)
                    length += 1
                    if terminated or truncated:
                        terminations += int(terminated)
                        truncations += int(truncated)
                        break
                returns.append(total)
                lengths.append(length)
    finally:
        env.close()
    return {"returns": returns, "mean_return": float(np.mean(returns)),
            "std_return": float(np.std(returns, ddof=1)) if len(returns) > 1 else 0.0,
            "mean_length": float(np.mean(lengths)), "seed_base": seed_base,
            "episodes": episodes, "deterministic": deterministic,
            "terminations": terminations, "truncations": truncations}


class EnvironmentBatch:
    """Synchronous environments with explicit reset and final observations."""
    def __init__(self, env_id, n_envs, seed):
        self.envs = [gym.make(env_id) for _ in range(n_envs)]
        self.obs = np.stack([env.reset(seed=seed*1000+i)[0] for i, env in enumerate(self.envs)])
        self.returns = np.zeros(n_envs)
        self.lengths = np.zeros(n_envs, dtype=int)
        self.completed = []

    def step(self, actions, step_count):
        actual_next, rewards, terms, truncs = [], [], [], []
        reset_next = []
        for i, (env, action) in enumerate(zip(self.envs, actions)):
            obs, reward, term, trunc, _ = env.step(action)
            actual_next.append(obs.copy())
            rewards.append(reward)
            terms.append(term)
            truncs.append(trunc)
            self.returns[i] += reward
            self.lengths[i] += 1
            if term or trunc:
                self.completed.append({"step": step_count+i+1, "return": float(self.returns[i]),
                                       "length": int(self.lengths[i]), "terminated": bool(term),
                                       "truncated": bool(trunc)})
                obs, _ = env.reset()
                self.returns[i], self.lengths[i] = 0, 0
            reset_next.append(obs)
        self.obs = np.stack(reset_next)
        return (np.stack(actual_next), np.asarray(rewards, dtype=np.float32),
                np.asarray(terms, dtype=bool), np.asarray(truncs, dtype=bool))

    def close(self):
        for env in self.envs:
            env.close()


def collect_rollout(model, batch, length, config, resolved, steps):
    records = {k: [] for k in ("observations", "actions", "old_logp", "values", "next_values", "rewards", "terminated", "truncated")}
    with torch.no_grad():
        for t in range(length):
            obs = torch.as_tensor(batch.obs, dtype=torch.float32)
            actions, stored, logp, values = model.sample(obs)
            next_obs, reward, terminated, truncated = batch.step(actions.numpy(), steps+t*resolved["n_envs"])
            next_values = model.value(torch.as_tensor(next_obs, dtype=torch.float32))
            for key, value in (("observations", obs.numpy()), ("actions", stored.numpy()),
                               ("old_logp", logp.numpy()), ("values", values.numpy()),
                               ("next_values", next_values.numpy()), ("rewards", reward*resolved["reward_scale"]),
                               ("terminated", terminated), ("truncated", truncated)):
                records[key].append(value.copy())
    records = {k: np.stack(v) for k, v in records.items()}
    lam = 0.0 if config.algorithm == "ac" else 1.0 if config.algorithm == "a2c" else config.gae_lambda
    adv, targets = gae(records["rewards"], records["values"], records["next_values"],
                       records["terminated"], records["truncated"], config.gamma, lam)
    records["advantages"], records["targets"] = adv, targets
    flat = {}
    for k, array in records.items():
        flat[k] = torch.from_numpy(array.reshape((-1,) + array.shape[2:]))
    return flat


def update_actor_critic(model, optimizer, data, config):
    n = len(data["advantages"])
    advantages = data["advantages"].detach()
    # Never normalize a size-one online TD update: it would become zero.
    if config.algorithm != "ac" and n > 1:
        advantages = (advantages-advantages.mean()) / (advantages.std(unbiased=False)+1e-8)
    epochs = config.ppo_epochs if config.algorithm == "ppo" else 1
    minibatch = min(config.minibatch_size, n) if config.algorithm == "ppo" else n
    metrics = []
    stopped = False
    for _ in range(epochs):
        order = torch.randperm(n) if config.algorithm == "ppo" else torch.arange(n)
        for start in range(0, n, minibatch):
            ids = order[start:start+minibatch]
            logp, entropy, values = model.evaluate_actions(data["observations"][ids], data["actions"][ids])
            if config.algorithm == "ppo":
                actor_loss, kl, clip_fraction = clipped_policy_loss(logp, data["old_logp"][ids], advantages[ids], config.clip_coef)
                if kl.item() > config.target_kl:
                    stopped = True
                    break
                value_loss = clipped_value_loss(values, data["values"][ids], data["targets"][ids], config.value_clip)
            else:
                actor_loss = -(logp*advantages[ids]).mean()
                value_loss = 0.5*((values-data["targets"][ids].detach())**2).mean()
                kl = torch.zeros(())
                clip_fraction = torch.zeros(())
            entropy_coef = 0.01 if model.discrete else 0.0
            loss = actor_loss + config.value_coef*value_loss - entropy_coef*entropy.mean()
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite loss")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), config.max_grad_norm, error_if_nonfinite=True)
            optimizer.step()
            metrics.append({"actor_loss": actor_loss.item(), "value_loss": value_loss.item(),
                            "entropy": entropy.mean().item(), "approx_kl": kl.item(),
                            "clip_fraction": clip_fraction.item(), "gradient_norm_before_clip": grad_norm.item()})
        if stopped:
            break
    variance = data["targets"].var(unbiased=False).item()
    explained = (1-(data["targets"]-data["values"]).var(unbiased=False).item()/variance) if variance > 1e-12 else None
    summary = {k: float(np.mean([m[k] for m in metrics])) for k in metrics[0]} if metrics else {}
    summary.update({"optimizer_steps": len(metrics), "kl_early_stop": stopped, "explained_variance": explained,
                    "advantage_mean": data["advantages"].mean().item(),
                    "advantage_std": data["advantages"].std(unbiased=False).item()})
    return summary


def load_checkpoint(path):
    saved = torch.load(path, map_location="cpu", weights_only=True)
    env = gym.make(saved["config"]["env_id"])
    try:
        model = ActorCritic(env.observation_space, env.action_space, saved["config"]["env_id"])
    finally:
        env.close()
    model.load_state_dict(saved["model"])
    return model, saved


def train(config: TrainConfig, output):
    resolved = config.resolved()
    seed_everything(config.seed)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    batch = EnvironmentBatch(config.env_id, resolved["n_envs"], config.seed)
    env = batch.envs[0]
    model = ActorCritic(env.observation_space, env.action_space, config.env_id)
    optimizer = torch.optim.Adam(model.parameters(), lr=resolved["learning_rate"], eps=1e-5)
    result = {"status": "running", "config": asdict(config), "resolved": resolved,
              "software": {"python": platform.python_version(), "torch": torch.__version__,
                           "gymnasium": gym.__version__, "numpy": np.__version__, "platform": platform.platform()},
              "parameter_count": sum(p.numel() for p in model.parameters()), "curves": [],
              "diagnostics": [], "optimizer_steps": 0, "training_seconds": 0.0,
              "training_cpu_seconds": 0.0}
    begin = time.perf_counter()
    steps, next_eval = 0, config.eval_interval

    def record_evaluation():
        score = evaluate_policy(model, config.env_id, config.eval_episodes, 10000, True)
        result["curves"].append({"step": steps, "training_seconds": result["training_seconds"], **score})
        result["environment_steps"] = steps
        atomic_json(output/"metrics.json", result)
        print(f"{config.env_id} {config.algorithm} seed={config.seed} steps={steps}: "
              f"validation={score['mean_return']:.1f}, train_s={result['training_seconds']:.1f}", flush=True)

    try:
        record_evaluation()
        if config.algorithm == "reinforce":
            steps = _train_reinforce(model, optimizer, batch, config, resolved, result, output)
            # The specialized loop records its own step-aware evaluations.
        else:
            while steps < config.total_steps:
                tick = time.perf_counter()
                cpu_tick = time.process_time()
                length = min(resolved["rollout_steps"],
                             (config.total_steps-steps)//resolved["n_envs"],
                             (next_eval-steps)//resolved["n_envs"])
                data = collect_rollout(model, batch, length, config, resolved, steps)
                diagnostic = update_actor_critic(model, optimizer, data, config)
                steps += length*resolved["n_envs"]
                result["optimizer_steps"] += diagnostic["optimizer_steps"]
                result["training_seconds"] += time.perf_counter()-tick
                result["training_cpu_seconds"] += time.process_time()-cpu_tick
                # Retain bounded diagnostics: one entry each ~1,000 environment steps.
                if not result["diagnostics"] or steps-result["diagnostics"][-1]["step"] >= 1000 or steps == config.total_steps:
                    result["diagnostics"].append({"step": steps, **diagnostic})
                if steps >= next_eval or steps == config.total_steps:
                    record_evaluation()
                    next_eval += config.eval_interval
        result["environment_steps"] = steps
        result["training_episodes"] = batch.completed
        torch.save({"config": asdict(config), "resolved": resolved, "steps": steps,
                    "model": model.state_dict()}, output/"model.pt")
        result["final_test"] = evaluate_policy(model, config.env_id, config.test_episodes, 20000, True)
        result["stochastic_test"] = evaluate_policy(model, config.env_id, config.stochastic_test_episodes, 30000, False)
        with torch.random.fork_rng():
            restored, _ = load_checkpoint(output/"model.pt")
            replay = evaluate_policy(restored, config.env_id, min(5, config.test_episodes), 20000, True)
        result["checkpoint_reload_verified"] = replay["returns"] == result["final_test"]["returns"][:len(replay["returns"])]
        if not result["checkpoint_reload_verified"]:
            raise AssertionError("Reloaded checkpoint failed evaluation equivalence")
        result["status"] = "complete"
        result["wall_seconds"] = time.perf_counter()-begin
        atomic_json(output/"metrics.json", result)
        print(f"DONE {config.env_id} {config.algorithm} seed={config.seed}: test={result['final_test']['mean_return']:.2f}", flush=True)
        return result
    except Exception as exc:
        result["status"], result["error"] = "failed", repr(exc)
        atomic_json(output/"metrics.json", result)
        raise
    finally:
        batch.close()


def _train_reinforce(model, optimizer, batch, config, resolved, result, output):
    """Full-episode reward-to-go with a scalar baseline from past batches.

    The baseline and scale are fixed BEFORE the new batch is observed. They
    are not learned critics and cannot depend on the current sampled action.
    An unfinished episode at the exact budget boundary is explicitly discarded.
    """
    episode, completed = [], []
    baseline, scale, next_eval = 0.0, 1.0, config.eval_interval

    def update_completed():
        nonlocal completed, baseline, scale
        if not completed:
            return
        observations, actions, targets = [], [], []
        for trajectory in completed:
            observations.extend(x[0] for x in trajectory)
            actions.extend(x[1] for x in trajectory)
            targets.extend(reward_to_go([x[2] for x in trajectory], config.gamma))
        obs = torch.as_tensor(np.asarray(observations), dtype=torch.float32)
        acts = torch.as_tensor(np.asarray(actions))
        returns = torch.as_tensor(np.asarray(targets), dtype=torch.float32)
        adv = (returns-baseline)/max(scale, 1e-3)
        logp, entropy, _ = model.evaluate_actions(obs, acts)
        actor_loss = -(logp*adv.detach()).mean()
        loss = actor_loss - (0.01 if model.discrete else 0)*entropy.mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), config.max_grad_norm, error_if_nonfinite=True)
        optimizer.step()
        result["optimizer_steps"] += 1
        result["diagnostics"].append({"step": result.get("environment_steps", 0),
            "actor_loss": actor_loss.item(), "entropy": entropy.mean().item(),
            "gradient_norm_before_clip": norm.item(), "episodes_in_batch": len(completed),
            "transitions_used": len(returns), "past_batch_baseline": baseline, "past_batch_scale": scale})
        baseline, scale = returns.mean().item(), max(returns.std(unbiased=False).item(), 1e-3)
        completed = []

    for step in range(1, config.total_steps+1):
        tick = time.perf_counter()
        cpu_tick = time.process_time()
        obs = batch.obs.copy()
        with torch.no_grad():
            actions, stored, _, _ = model.sample(torch.as_tensor(obs, dtype=torch.float32))
        _, reward, term, trunc = batch.step(actions.numpy(), step-1)
        episode.append((obs[0], stored[0].numpy().copy(), reward[0]*resolved["reward_scale"]))
        if term[0] or trunc[0]:
            completed.append(episode)
            episode = []
        result["environment_steps"] = step
        if len(completed) >= config.reinforce_episodes or step == config.total_steps:
            update_completed()
        result["training_seconds"] += time.perf_counter()-tick
        result["training_cpu_seconds"] += time.process_time()-cpu_tick
        if step >= next_eval or step == config.total_steps:
            score = evaluate_policy(model, config.env_id, config.eval_episodes, 10000, True)
            result["curves"].append({"step": step, "training_seconds": result["training_seconds"], **score})
            atomic_json(output/"metrics.json", result)
            print(f"{config.env_id} reinforce seed={config.seed} steps={step}: validation={score['mean_return']:.1f}", flush=True)
            next_eval += config.eval_interval
    result["discarded_incomplete_episode_steps"] = len(episode)
    return config.total_steps
