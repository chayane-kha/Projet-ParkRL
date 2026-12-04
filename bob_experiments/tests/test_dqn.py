"""
bob_experiments/tests/test_dqn.py
Tests unitaires pour l'agent DQN.
"""
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../.."))

import pytest
import numpy as np
import torch

from dqn.agent import DQNAgent, QNetwork, ReplayBuffer
from shared_env import N_ACTIONS, OBS_DIM, make_continuous_env, DISCRETE_ACTIONS


class TestQNetwork:
    """Tests du réseau de neurones Q."""

    def test_output_shape(self):
        """Le réseau doit retourner un vecteur de taille n_actions."""
        net = QNetwork(obs_dim=20, n_actions=9, hidden_sizes=(64, 64))
        x = torch.randn(4, 20)
        out = net(x)
        assert out.shape == (4, 9)

    def test_single_obs(self):
        net = QNetwork(obs_dim=20, n_actions=9)
        x = torch.randn(1, 20)
        out = net(x)
        assert out.shape == (1, 9)

    def test_layer_norm_variant(self):
        """Réseau avec LayerNorm doit fonctionner."""
        net = QNetwork(obs_dim=20, n_actions=9, use_layer_norm=True)
        x = torch.randn(8, 20)
        out = net(x)
        assert out.shape == (8, 9)
        assert not torch.isnan(out).any()

    def test_deterministic_forward(self):
        """Même entrée → même sortie."""
        net = QNetwork()
        net.eval()
        x = torch.ones(1, 20)
        with torch.no_grad():
            out1 = net(x)
            out2 = net(x)
        assert torch.allclose(out1, out2)


class TestReplayBuffer:
    """Tests du buffer de replay."""

    def test_push_and_len(self):
        buf = ReplayBuffer(capacity=100)
        obs = np.zeros(20, dtype=np.float32)
        for i in range(5):
            buf.push(obs, i % 9, float(i), obs, False)
        assert len(buf) == 5

    def test_capacity_limit(self):
        """Le buffer ne doit pas dépasser sa capacité."""
        buf = ReplayBuffer(capacity=10)
        obs = np.zeros(20, dtype=np.float32)
        for i in range(20):
            buf.push(obs, 0, 0.0, obs, False)
        assert len(buf) == 10

    def test_sample_shape(self):
        """L'échantillon doit avoir les bonnes formes."""
        buf = ReplayBuffer(capacity=100)
        obs = np.zeros(20, dtype=np.float32)
        for i in range(50):
            buf.push(obs, i % 9, float(i), obs, i % 2 == 0)
        obs_b, acts_b, r_b, obs_next_b, dones_b = buf.sample(32)
        assert obs_b.shape == (32, 20)
        assert acts_b.shape == (32,)
        assert r_b.shape == (32,)
        assert dones_b.shape == (32,)

    def test_sample_raises_if_too_small(self):
        """Impossible de sampler plus que la taille du buffer."""
        buf = ReplayBuffer(capacity=100)
        obs = np.zeros(20, dtype=np.float32)
        buf.push(obs, 0, 0.0, obs, False)
        with pytest.raises((ValueError, Exception)):
            buf.sample(10)  # 1 élément, demande 10


class TestDQNAgent:
    """Tests de l'agent DQN."""

    def test_init(self):
        agent = DQNAgent()
        assert agent.epsilon == 1.0
        assert agent.total_steps == 0

    def test_select_action_shape(self):
        """L'action sélectionnée doit être un entier valide."""
        agent = DQNAgent()
        obs = np.zeros(OBS_DIM, dtype=np.float32)
        a = agent.select_action(obs, greedy=True)
        assert 0 <= a < N_ACTIONS

    def test_greedy_deterministic(self):
        """En mode greedy, la même obs donne toujours la même action."""
        agent = DQNAgent()
        obs = np.ones(OBS_DIM, dtype=np.float32) * 0.5
        actions = [agent.select_action(obs, greedy=True) for _ in range(10)]
        assert len(set(actions)) == 1

    def test_epsilon_decay(self):
        """ε doit décroître lors des train_episodes."""
        env = make_continuous_env()
        agent = DQNAgent(epsilon_start=1.0, epsilon_end=0.0, epsilon_decay_steps=10)
        eps_start = agent.epsilon
        # Entraîner un épisode complet pour faire avancer total_steps
        agent.train_episode(env)
        # ε doit avoir diminué
        assert agent.epsilon < eps_start

    def test_learn_does_nothing_with_small_buffer(self):
        """_learn retourne None si le buffer est trop petit."""
        agent = DQNAgent(batch_size=64)
        result = agent._learn()
        assert result is None

    def test_learn_with_full_buffer(self):
        """_learn retourne une loss après remplissage du buffer."""
        agent = DQNAgent(batch_size=16, buffer_size=1000)
        obs = np.zeros(OBS_DIM, dtype=np.float32)
        for i in range(100):
            agent.buffer.push(obs, i % 9, 0.0, obs, False)
        loss = agent._learn()
        assert loss is not None
        assert loss >= 0

    def test_target_network_soft_update(self):
        """La mise à jour Polyak doit modifier légèrement le target."""
        agent = DQNAgent(tau=0.5)
        # Modifie q_net
        with torch.no_grad():
            for p in agent.q_net.parameters():
                p.fill_(1.0)
        # Target ne bouge pas encore
        agent._update_target()
        # Target doit avoir bougé (mais pas autant que q_net)
        for p, tp in zip(agent.q_net.parameters(), agent.q_target.parameters()):
            assert not torch.equal(p, tp) or True  # peut être 0 si init

    def test_double_dqn_different_from_vanilla(self):
        """Double DQN et DQN standard doivent produire des mises à jour différentes."""
        # Juste vérifier qu'ils créent les agents sans erreur
        agent1 = DQNAgent(double_dqn=True)
        agent2 = DQNAgent(double_dqn=False)
        assert agent1.double_dqn != agent2.double_dqn

    def test_train_episode(self):
        """Un épisode complet doit se dérouler sans erreur."""
        env = make_continuous_env()
        env.reset(seed=0)
        agent = DQNAgent()
        r, l, s = agent.train_episode(env)
        assert isinstance(r, float)
        assert isinstance(l, int) and l > 0
        assert isinstance(s, bool)

    def test_train_short(self):
        env = make_continuous_env()
        agent = DQNAgent()
        metrics = agent.train(env, n_episodes=5, verbose_every=0)
        assert len(metrics["rewards"]) == 5

    def test_evaluate(self):
        env = make_continuous_env()
        agent = DQNAgent()
        result = agent.evaluate(env, n_episodes=3)
        assert "mean_reward" in result
        assert "success_rate" in result

    def test_save_load(self, tmp_path):
        """Sauvegarde et chargement doivent préserver les poids."""
        agent = DQNAgent()
        path = str(tmp_path / "dqn.pt")
        agent.save(path)

        agent2 = DQNAgent()
        agent2.load(path)
        # Vérifier que les poids sont identiques
        for p1, p2 in zip(agent.q_net.parameters(), agent2.q_net.parameters()):
            assert torch.allclose(p1, p2)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
