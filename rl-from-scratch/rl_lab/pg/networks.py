"""Separate actor/critic MLPs; categorical or bounded Gaussian policy."""
import math
import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical, Normal
from torch.nn import functional as F

"""
initialize the mlp network 

"""
def mlp(input_dim, output_dim, output_gain):
    layers = []
    for before, after in ((input_dim, 64), (64, 64), (64, output_dim)):
        layer = nn.Linear(before, after)
        nn.init.orthogonal_(layer.weight, gain=math.sqrt(2) if len(layers) < 4 else output_gain)
        nn.init.zeros_(layer.bias)
        layers.append(layer)
        if len(layers) < 5:
            layers.append(nn.Tanh())
    return nn.Sequential(*layers)


def observation_scale(env_id, obs_dim):
    # Fixed, shared transforms: no evaluation leakage or changing PPO statistics.
    known = {"Acrobot-v1": [1, 1, 1, 1, 4*math.pi, 9*math.pi],
             "Pendulum-v1": [1, 1, 8],
             "LunarLander-v3": [1, 1, 2, 2, math.pi, 3, 1, 1]}
    return known.get(env_id, [1] * obs_dim)


class ActorCritic(nn.Module):
    def __init__(self, observation_space, action_space, env_id):
        super().__init__()
        self.discrete = hasattr(action_space, "n")
        self.obs_dim = int(np.prod(observation_space.shape))
        self.action_dim = int(action_space.n) if self.discrete else int(np.prod(action_space.shape))
        # initialize the critic and actor network
        self.actor = mlp(self.obs_dim, self.action_dim, 0.01)
        # the output of critic is a scaler
        self.critic = mlp(self.obs_dim, 1, 1.0)
        self.register_buffer("obs_scale", torch.tensor(observation_scale(env_id, self.obs_dim), dtype=torch.float32))
        # if action is continuous, the output of actor network is a normal distribution
        if not self.discrete:
            self.log_std = nn.Parameter(torch.full((self.action_dim,), -0.5))
            self.register_buffer("action_scale", torch.tensor((action_space.high-action_space.low)/2, dtype=torch.float32))
            self.register_buffer("action_bias", torch.tensor((action_space.high+action_space.low)/2, dtype=torch.float32))

    def features(self, observations):
        return observations / self.obs_scale

    def distribution(self, observations):
        out = self.actor(self.features(observations))
        return Categorical(logits=out) if self.discrete else Normal(out, self.log_std.clamp(-5, 2).exp())

    def value(self, observations):
        return self.critic(self.features(observations)).squeeze(-1)

    def gaussian_log_prob(self, dist, latent):
        # Numerically stable log(1 - tanh(u)^2), with affine action scaling.
        log_jacobian = 2*(math.log(2) - latent - F.softplus(-2*latent))
        return (dist.log_prob(latent) - log_jacobian - self.action_scale.log()).sum(-1)

    def sample(self, observations, deterministic=False):
        dist = self.distribution(observations)
        if self.discrete:
            action = dist.logits.argmax(-1) if deterministic else dist.sample()
            return action, action, dist.log_prob(action), self.value(observations)
        latent = dist.loc if deterministic else dist.sample()
        action = self.action_bias + self.action_scale * torch.tanh(latent)
        return action, latent, self.gaussian_log_prob(dist, latent), self.value(observations)

    def evaluate_actions(self, observations, stored_actions, entropy=True):
        dist = self.distribution(observations)
        if self.discrete:
            log_prob = dist.log_prob(stored_actions.long())
            ent = dist.entropy()
        else:
            # Store the pre-tanh latent; avoid an unstable inverse near bounds.
            log_prob = self.gaussian_log_prob(dist, stored_actions)
            ent = -self.gaussian_log_prob(dist, dist.rsample()) if entropy else torch.zeros_like(log_prob)
        return log_prob, ent, self.value(observations)
