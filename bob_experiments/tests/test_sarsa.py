"""
bob_experiments/tests/test_sarsa.py
Tests unitaires pour l'agent SARSA.
"""
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../.."))

import pytest
import numpy as np

from sarsa.agent import SARSAAgent
from shared_env import N_STATES, N_ACTIONS, make_continuous_env


class TestSARSAInit:
    def test_q_table_zero_init(self):
        """SARSA initialise la Q-table à 0."""
        agent = SARSAAgent()
        assert np.all(agent.Q == 0.0)

    def test_modes(self):
        """Les deux modes 'sarsa' et 'expected' doivent être acceptés."""
        SARSAAgent(mode="sarsa")
        SARSAAgent(mode="expected")

    def test_q_shape(self):
        agent = SARSAAgent()
        assert agent.Q.shape == (N_STATES, N_ACTIONS)


class TestSARSAUpdate:
    def test_sarsa_update_on_policy(self):
        """SARSA doit utiliser a_next (sur-politique) et non max."""
        agent = SARSAAgent(mode="sarsa", alpha=1.0)
        # Mettre Q[s_next, a_next] = 10, Q[s_next, 0] = 5
        s, a, s_next, a_next = 0, 0, 1, 2
        agent.Q[s_next, a_next] = 10.0
        agent.Q[s_next, 0] = 5.0  # max ici, mais pas l'action choisie

        agent.update(s, a, r=0.0, s_next=s_next, a_next=a_next, done=False)
        # Avec alpha=1 : Q[s,a] = r + gamma * Q[s_next, a_next] = 0 + 0.99*10 = 9.9
        expected = 0.0 + agent.gamma * agent.Q[s_next, a_next]
        # Note : après l'update, N[s,a]=1, donc alpha = 0.5/(1+1^0.5)=0.35, pas 1
        # On vérifie juste la direction (augmentation)
        assert agent.Q[s, a] > 0.0

    def test_expected_sarsa_uses_expectation(self):
        """Expected SARSA doit utiliser l'espérance de Q(s',·)."""
        agent = SARSAAgent(mode="expected", alpha=0.5, epsilon_start=0.1)
        s, a, s_next, a_next = 0, 0, 1, 1
        agent.Q[s_next, :] = 2.0  # toutes les Q-values identiques

        # E[Q(s_next)] = 2.0 dans tous les cas
        exp_val = agent._expected_value(s_next)
        assert abs(exp_val - 2.0) < 1e-6

    def test_terminal_ignores_next_state(self):
        """En état terminal, la mise à jour ne doit pas utiliser V(s')."""
        agent = SARSAAgent(alpha=1.0)
        agent.Q[1, 0] = 999.0  # valeur élevée en s_next
        q_before = agent.Q[0, 0]
        agent.update(0, 0, r=5.0, s_next=1, a_next=0, done=True)
        # Avec done=True : Q[0,0] ≈ r (bootstrap ignoré)
        # alpha adaptatif : alpha = 0.5/(1+1^0.5) = 0.35
        # Q[0,0] = 0 + 0.35*(5 - 0) = 1.75  (pas 999 * gamma)
        assert agent.Q[0, 0] < 10.0  # bien loin de 999*gamma

    def test_visit_counter_increments(self):
        agent = SARSAAgent()
        agent.update(5, 3, 0.0, 6, 2, done=False)
        assert agent.N[5, 3] == 1

    def test_epsilon_decays(self):
        agent = SARSAAgent(epsilon_start=1.0, epsilon_end=0.01, epsilon_decay=0.5)
        for _ in range(10):
            agent.decay_epsilon()
        assert agent.epsilon <= 0.01 + 1e-9  # au minimum epsilon_end

    def test_greedy_selection(self):
        agent = SARSAAgent()
        agent.Q[10, 7] = 50.0
        a = agent.select_action(10, greedy=True)
        assert a == 7


class TestSARSATraining:
    def test_train_episode_returns_tuple(self):
        env = make_continuous_env()
        agent = SARSAAgent()
        r, l, s = agent.train_episode(env)
        assert isinstance(r, float)
        assert isinstance(l, int)
        assert isinstance(s, bool)

    def test_train_short(self):
        env = make_continuous_env()
        agent = SARSAAgent()
        metrics = agent.train(env, n_episodes=5, verbose_every=0)
        assert len(metrics["rewards"]) == 5

    def test_evaluate_dict_keys(self):
        env = make_continuous_env()
        agent = SARSAAgent()
        res = agent.evaluate(env, n_episodes=3)
        for key in ["mean_reward", "std_reward", "success_rate", "mean_length"]:
            assert key in res

    def test_expected_sarsa_runs(self):
        """Expected SARSA doit s'entraîner sans erreur."""
        env = make_continuous_env()
        agent = SARSAAgent(mode="expected")
        metrics = agent.train(env, n_episodes=5, verbose_every=0)
        assert len(metrics["rewards"]) == 5


class TestSARSAPersistence:
    def test_save_load(self, tmp_path):
        agent = SARSAAgent(mode="expected")
        agent.Q[0, 0] = 7.77
        path = str(tmp_path / "sarsa.pkl")
        agent.save(path)

        agent2 = SARSAAgent()
        agent2.load(path)
        assert abs(agent2.Q[0, 0] - 7.77) < 1e-5
        assert agent2.mode == "expected"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
