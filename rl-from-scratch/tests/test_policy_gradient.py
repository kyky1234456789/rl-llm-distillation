"""Algorithmic checks that catch target, gradient and probability mistakes."""
import importlib.util
import unittest

HAS_DEPS = all(importlib.util.find_spec(x) for x in ("torch", "gymnasium", "numpy"))
if HAS_DEPS:
    import numpy as np
    import torch
    import gymnasium as gym
    from rl_lab.pg.advantages import gae, reward_to_go
    from rl_lab.pg.losses import clipped_policy_loss, clipped_value_loss
    from rl_lab.pg.networks import ActorCritic
    from rl_lab.pg.training import evaluate_policy, seed_everything, EnvironmentBatch, TrainConfig


@unittest.skipUnless(HAS_DEPS, "Install .[pg] for neural policy-gradient tests")
class PolicyGradientTests(unittest.TestCase):
    def setUp(self):
        seed_everything(5)

    def test_gae_lambda_zero_and_one_hand_example(self):
        r = np.array([[1.0], [2.0], [3.0]])
        v = np.array([[0.5], [0.6], [0.7]])
        nv = np.array([[0.6], [0.7], [9.0]])
        term = np.array([[False], [False], [True]])
        trunc = np.zeros((3,1), dtype=bool)
        a0, _ = gae(r,v,nv,term,trunc,0.9,0)
        np.testing.assert_allclose(a0[:,0], [1.04,2.03,2.3], rtol=1e-6)
        a1, returns = gae(r,v,nv,term,trunc,0.9,1)
        np.testing.assert_allclose(returns[:,0], [5.23,4.7,3], rtol=1e-6)
        np.testing.assert_allclose(a1[:,0], [4.73,4.1,2.3], rtol=1e-6)

    def test_truncation_bootstraps_but_cuts_trace(self):
        r = np.array([[1.0],[100.0]])
        v = np.array([[2.0],[0.0]])
        nv = np.array([[4.0],[0.0]])
        term = np.array([[False],[True]])
        trunc = np.array([[True],[False]])
        a, targets = gae(r,v,nv,term,trunc,0.9,0.95)
        self.assertAlmostEqual(a[0,0], 2.6, places=5)
        self.assertAlmostEqual(targets[0,0], 4.6, places=5)
        term[0,0], trunc[0,0] = True, False
        a, _ = gae(r,v,nv,term,trunc,0.9,0.95)
        self.assertAlmostEqual(a[0,0], -1)

    def test_rollout_boundary_bootstrap_and_env_separation(self):
        a, ret = gae(np.array([[1.,2.]]), np.array([[0.,0.]]), np.array([[3.,4.]]),
                     np.array([[False,True]]), np.array([[False,False]]), 0.9,1)
        np.testing.assert_allclose(ret, [[3.7,2]], rtol=1e-6)

    def test_monte_carlo_reward_to_go(self):
        np.testing.assert_allclose(reward_to_go([1,2,3],0.9),[5.23,4.7,3],rtol=1e-6)

    def test_ppo_clipping_both_advantage_signs(self):
        old = torch.zeros(4,requires_grad=True)
        new = torch.log(torch.tensor([1.5,0.5,1.5,0.5])).requires_grad_()
        adv = torch.tensor([1.,1.,-1.,-1.],requires_grad=True)
        loss,_,_ = clipped_policy_loss(new,old,adv,0.2)
        self.assertAlmostEqual(loss.item(),0.15,places=6)
        loss.backward()
        self.assertIsNone(old.grad)
        self.assertIsNone(adv.grad)
        self.assertAlmostEqual(new.grad[0].item(),0)
        self.assertAlmostEqual(new.grad[3].item(),0)

    def test_value_clipping_preserves_old_targets(self):
        values=torch.tensor([2.],requires_grad=True)
        old=torch.tensor([0.],requires_grad=True)
        targets=torch.tensor([2.],requires_grad=True)
        loss=clipped_value_loss(values,old,targets,0.2)
        self.assertAlmostEqual(loss.item(),1.62,places=5)
        loss.backward()
        self.assertIsNone(old.grad)
        self.assertIsNone(targets.grad)

    def test_categorical_gradient_matches_bandit_exact_gradient(self):
        logits=torch.tensor([0.2,-0.3],requires_grad=True)
        rewards=torch.tensor([1.,-1.])
        probs=logits.softmax(-1)
        # Exact enumerated score-function expectation, no sampling noise.
        loss=-(probs.detach()*logits.log_softmax(-1)*rewards).sum()
        loss.backward()
        expected=-probs.detach()*(rewards-(probs.detach()*rewards).sum())
        torch.testing.assert_close(logits.grad,expected)

    def test_continuous_log_prob_jacobian_and_bounds(self):
        env=gym.make('Pendulum-v1')
        model=ActorCritic(env.observation_space,env.action_space,'Pendulum-v1')
        obs=torch.zeros((4,3))
        action,latent,logp,_=model.sample(obs)
        dist=model.distribution(obs)
        expected=(dist.log_prob(latent)-torch.log(1-torch.tanh(latent)**2)-model.action_scale.log()).sum(-1)
        torch.testing.assert_close(logp,expected)
        again,_,_=model.evaluate_actions(obs,latent)
        torch.testing.assert_close(logp,again)
        self.assertTrue((action.abs()<2).all())
        extreme=model.gaussian_log_prob(dist,torch.full((4,1),20.))
        self.assertTrue(torch.isfinite(extreme).all())
        env.close()

    def test_evaluation_does_not_mutate_weights_or_rng(self):
        env=gym.make('Pendulum-v1')
        model=ActorCritic(env.observation_space,env.action_space,'Pendulum-v1')
        env.close()
        weights={k:v.clone() for k,v in model.state_dict().items()}
        rng=torch.get_rng_state().clone()
        score=evaluate_policy(model,'Pendulum-v1',episodes=1,deterministic=False)
        torch.testing.assert_close(torch.get_rng_state(),rng)
        for k,v in model.state_dict().items(): torch.testing.assert_close(v,weights[k])
        self.assertEqual(score['episodes'],1)

    def test_exact_budget_validation(self):
        with self.assertRaises(ValueError): TrainConfig(total_steps=99).resolved()
        self.assertEqual(TrainConfig(algorithm='ac').resolved()['n_envs'],1)
        self.assertEqual(TrainConfig(algorithm='a2c').resolved()['rollout_steps'],5)


if __name__ == '__main__':
    unittest.main()
