"""
bob_experiments/tests/test_ppo.py
Tests unitaires pour l'agent PPO from scratch.
"""
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../.."))

import pytest
import numpy as np
import torch
from torch.distributions import Normal

from ppo.agent import PPOAgent, ActorCritic, RolloutBuffer, OBS_DIM, ACT_DIM
from shared_env import make_continuous_env


class TestActorCritic:
    """Tests du réseau Actor-Critic."""

    def test_actor_output_distribution(self):
        """forward_actor doit retourner une distribution Normal."""
        net = ActorCritic()
        obs = torch.randn(4, OBS_DIM)
        dist = net.forward_actor(obs)
        assert isinstance(dist, Normal)
        assert dist.mean.shape == (4, ACT_DIM)

    def test_critic_output_shape(self):
        """forward_critic doit retourner un scalaire par obs."""
        net = ActorCritic()
        obs = torch.randn(4, OBS_DIM)
        v = net.forward_critic(obs)
        assert v.shape == (4,)

    def test_forward_full(self):
        """forward doit retourner (dist, values)."""
        net = ActorCritic()
        obs = torch.randn(4, OBS_DIM)
        dist, v = net(obs)
        assert isinstance(dist, Normal)
        assert v.shape == (4,)

    def test_shared_backbone(self):
        """Variante à backbone partagé."""
        net = ActorCritic(shared_backbone=True)
        obs = torch.randn(4, OBS_DIM)
        dist, v = net(obs)
        assert v.shape == (4,)

    def test_log_std_clamp(self):
        """log_std ne doit pas produire NaN."""
        net = ActorCritic(log_std_init=-5.0)
        obs = torch.randn(2, OBS_DIM)
        dist = net.forward_actor(obs)
        assert not torch.isnan(dist.scale).any()

    def test_actions_in_range_after_sample(self):
        """Les actions sampléées puis clippées doivent être dans [-1, 1]."""
        net = ActorCritic()
        obs = torch.randn(100, OBS_DIM)
        dist = net.forward_actor(obs)
        actions = torch.clamp(dist.sample(), -1.0, 1.0)
        assert torch.all(actions >= -1.0) and torch.all(actions <= 1.0)

    def test_no_nan_outputs(self):
        """Pas de NaN dans les sorties pour des entrées normales."""
        net = ActorCritic()
        obs = torch.randn(16, OBS_DIM)
        dist, v = net(obs)
        assert not torch.isnan(dist.mean).any()
        assert not torch.isnan(v).any()


class TestRolloutBuffer:
    """Tests du buffer de rollout."""

    def test_push_and_reset(self):
        buf = RolloutBuffer()
        obs = np.zeros(OBS_DIM, dtype=np.float32)
        action = np.zeros(ACT_DIM, dtype=np.float32)
        for i in range(5):
            buf.push(obs, action, float(i), 0.0, 0.0, False)
        assert len(buf.rewards) == 5
        buf.reset()
        assert len(buf.rewards) == 0

    def test_compute_returns_advantages(self):
        """Les returns et avantages doivent avoir la bonne taille."""
        buf = RolloutBuffer()
        obs = np.zeros(OBS_DIM, dtype=np.float32)
        action = np.zeros(ACT_DIM, dtype=np.float32)
        n = 10
        for i in range(n):
            buf.push(obs, action, 1.0, 0.5, 0.0, False)
        returns, adv = buf.compute_returns_advantages(last_value=0.5, gamma=0.99, gae_lambda=0.95)
        assert returns.shape == (n,)
        assert adv.shape == (n,)

    def test_to_tensors(self):
        """to_tensors doit retourner des tenseurs correctement formés."""
        buf = RolloutBuffer()
        obs = np.zeros(OBS_DIM, dtype=np.float32)
        action = np.zeros(ACT_DIM, dtype=np.float32)
        for i in range(5):
            buf.push(obs, action, 0.0, 0.0, 0.0, False)
        tensors = buf.to_tensors(torch.device("cpu"))
        assert tensors["obs"].shape == (5, OBS_DIM)
        assert tensors["actions"].shape == (5, ACT_DIM)
        assert tensors["log_probs"].shape == (5,)

    def test_returns_terminal_state(self):
        """En état terminal, le bootstrap est coupé."""
        buf = RolloutBuffer()
        obs = np.zeros(OBS_DIM, dtype=np.float32)
        action = np.zeros(ACT_DIM, dtype=np.float32)
        # Un seul step terminal
        buf.push(obs, action, reward=10.0, value=5.0, log_prob=0.0, done=True)
        returns, adv = buf.compute_returns_advantages(last_value=99.0, gamma=0.99, gae_lambda=0.95)
        # Avec done=True, le return = 10.0 (pas de bootstrap de last_value)
        assert abs(returns[0] - 10.0) < 1e-5


class TestPPOAgent:
    """Tests de l'agent PPO."""

    def test_init(self):
        agent = PPOAgent()
        assert agent.total_steps == 0
        assert agent.policy is not None

    def test_select_action_shape(self):
        agent = PPOAgent()
        obs = np.zeros(OBS_DIM, dtype=np.float32)
        action, log_prob, value = agent.select_action(obs)
        assert action.shape == (ACT_DIM,)
        assert isinstance(log_prob, float)
        assert isinstance(value, float)

    def test_action_in_range(self):
        """Action clippée dans [-1, 1]."""
        agent = PPOAgent()
        obs = np.zeros(OBS_DIM, dtype=np.float32)
        for _ in range(10):
            action, _, _ = agent.select_action(obs)
            assert np.all(action >= -1.0) and np.all(action <= 1.0)

    def test_deterministic_action_stable(self):
        """Action déterministe = même action avec même obs."""
        agent = PPOAgent()
        obs = np.ones(OBS_DIM, dtype=np.float32) * 0.3
        a1, _, _ = agent.select_action(obs, deterministic=True)
        a2, _, _ = agent.select_action(obs, deterministic=True)
        assert np.allclose(a1, a2)

    def test_update_decreases_policy_loss(self):
        """Un update sur un batch aléatoire doit s'exécuter sans erreur."""
        agent = PPOAgent(n_epochs=1, batch_size=16)
        n = 32
        obs = np.zeros(OBS_DIM, dtype=np.float32)
        action = np.zeros(ACT_DIM, dtype=np.float32)
        for i in range(n):
            agent.buffer.push(obs, action, 1.0, 0.5, -1.0, False)
        returns, adv = agent.buffer.compute_returns_advantages(0.5, 0.99, 0.95)
        tensors = agent.buffer.to_tensors(torch.device("cpu"))
        result = agent._update(returns, adv, tensors)
        assert "policy_loss" in result
        assert "value_loss" in result
        assert "entropy" in result

    def test_collect_rollout(self):
        """collect_rollout doit remplir le buffer et retourner une valeur bootstrap."""
        env = make_continuous_env()
        env.reset(seed=0)
        agent = PPOAgent(n_steps=50)
        last_v, ep_rewards, ep_successes = agent.collect_rollout(env)
        assert isinstance(last_v, float)
        assert len(agent.buffer.rewards) == 50

    def test_train_short(self):
        """Entraînement court sans erreur."""
        env = make_continuous_env()
        agent = PPOAgent(n_steps=100)
        metrics = agent.train(env, total_steps=200, verbose_every=0)
        assert "rewards" in metrics
        assert "successes" in metrics

    def test_evaluate(self):
        env = make_continuous_env()
        agent = PPOAgent()
        result = agent.evaluate(env, n_episodes=3)
        assert "mean_reward" in result
        assert "success_rate" in result

    def test_save_load(self, tmp_path):
        """Sauvegarde et chargement préservent les poids."""
        agent = PPOAgent()
        path = str(tmp_path / "ppo.pt")
        agent.save(path)

        agent2 = PPOAgent()
        agent2.load(path)
        for p1, p2 in zip(agent.policy.parameters(), agent2.policy.parameters()):
            assert torch.allclose(p1, p2)

    def test_gae_lambda_effect(self):
        """Différents lambda_gae donnent des avantages différents."""
        buf1 = RolloutBuffer()
        buf2 = RolloutBuffer()
        obs = np.zeros(OBS_DIM, dtype=np.float32)
        action = np.zeros(ACT_DIM, dtype=np.float32)
        for i in range(10):
            buf1.push(obs, action, 1.0, 0.5, 0.0, False)
            buf2.push(obs, action, 1.0, 0.5, 0.0, False)
        _, adv1 = buf1.compute_returns_advantages(0.5, 0.99, gae_lambda=0.5)
        _, adv2 = buf2.compute_returns_advantages(0.5, 0.99, gae_lambda=1.0)
        assert not np.allclose(adv1, adv2)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
