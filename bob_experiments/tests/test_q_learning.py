"""
bob_experiments/tests/test_q_learning.py
Tests unitaires pour l'agent Q-Learning.
"""
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../.."))

import pytest
import numpy as np
import tempfile

from q_learning.agent import QLearningAgent
from shared_env import N_STATES, N_ACTIONS, DISCRETE_ACTIONS, make_continuous_env, discretize_obs


class TestQLearningInit:
    """Tests d'initialisation de l'agent."""

    def test_q_table_shape(self):
        agent = QLearningAgent()
        assert agent.Q.shape == (N_STATES, N_ACTIONS)

    def test_q_table_optimistic(self):
        """La Q-table doit être initialisée à la valeur optimiste."""
        agent = QLearningAgent(optimistic_init=5.0)
        assert np.all(agent.Q == 5.0)

    def test_visit_counter_zero(self):
        agent = QLearningAgent()
        assert np.all(agent.N == 0)

    def test_epsilon_initial(self):
        agent = QLearningAgent(epsilon_start=1.0)
        assert agent.epsilon == 1.0

    def test_custom_params(self):
        agent = QLearningAgent(alpha=0.5, gamma=0.95)
        assert agent.alpha == 0.5
        assert agent.gamma == 0.95


class TestQLearningUpdate:
    """Tests de la mise à jour Q-Learning."""

    def test_update_increases_q_for_good_reward(self):
        """Un grand reward doit faire augmenter Q(s,a)."""
        agent = QLearningAgent(alpha=0.5, optimistic_init=0.0)
        s, a, r, s_next = 0, 0, 100.0, 1
        q_before = agent.Q[s, a]
        agent.update(s, a, r, s_next, done=True)
        assert agent.Q[s, a] > q_before

    def test_update_decreases_q_for_bad_reward(self):
        """Un mauvais reward doit faire baisser Q(s,a) si Q était élevé."""
        agent = QLearningAgent(alpha=0.5, optimistic_init=10.0)
        s, a, r, s_next = 0, 0, -100.0, 1
        q_before = agent.Q[s, a]
        agent.update(s, a, r, s_next, done=True)
        assert agent.Q[s, a] < q_before

    def test_visit_counter_increments(self):
        """Le compteur de visites doit s'incrémenter après chaque update."""
        agent = QLearningAgent()
        agent.update(0, 0, 0.0, 1, done=False)
        assert agent.N[0, 0] == 1
        agent.update(0, 0, 0.0, 1, done=False)
        assert agent.N[0, 0] == 2

    def test_td_error_terminal(self):
        """En état terminal, la cible est juste r (pas de bootstrap)."""
        # Note : dans update(), N[s,a] est incrémenté AVANT le calcul de _alpha.
        # Donc avec N initial=0 → N devient 1 → alpha_eff = alpha/(1+1^lr_decay) = alpha/2
        alpha = 0.5
        lr_decay_exp = 0.6
        agent = QLearningAgent(alpha=alpha, optimistic_init=0.0, gamma=0.99, lr_decay_exp=lr_decay_exp)
        s, a, r = 0, 0, 10.0
        # N=0 -> N=1 -> _alpha = alpha/(1 + 1^0.6) = 0.5/2 = 0.25
        alpha_eff = alpha / (1.0 + 1 ** lr_decay_exp)
        expected = alpha_eff * r  # = 0.25 * 10 = 2.5
        agent.update(s, a, r, s, done=True)
        assert abs(agent.Q[s, a] - expected) < 1e-6

    def test_reward_clipping(self):
        """Les rewards extrêmes doivent être clippés (sans planter)."""
        agent = QLearningAgent()
        agent.update(0, 0, 1e10, 1, done=False)   # très grand
        agent.update(0, 1, -1e10, 1, done=False)  # très petit

    def test_greedy_action_selection(self):
        """L'action greedy doit choisir argmax de Q."""
        agent = QLearningAgent(optimistic_init=0.0)
        agent.Q[5, 3] = 100.0
        a = agent.select_action(5, greedy=True)
        assert a == 3

    def test_epsilon_zero_always_greedy(self):
        """Avec ε=0, l'agent doit toujours choisir greedy."""
        agent = QLearningAgent(epsilon_start=0.0)
        agent.Q[0, 2] = 50.0
        for _ in range(20):
            a = agent.select_action(0, greedy=False)
            assert a == 2


class TestQLearningDecay:
    """Tests de la décroissance de ε."""

    def test_epsilon_decays(self):
        agent = QLearningAgent(epsilon_start=1.0, epsilon_end=0.01, epsilon_decay=0.9)
        agent.decay_epsilon()
        assert agent.epsilon < 1.0

    def test_epsilon_bounded_below(self):
        """ε ne doit jamais tomber sous epsilon_end."""
        agent = QLearningAgent(epsilon_start=1.0, epsilon_end=0.05, epsilon_decay=0.5)
        for _ in range(100):
            agent.decay_epsilon()
        assert agent.epsilon >= 0.05


class TestQLearningEpisode:
    """Tests d'entraînement sur épisodes réels."""

    def test_train_episode_returns_tuple(self):
        """train_episode doit retourner (reward, length, success)."""
        env = make_continuous_env()
        env.reset(seed=0)
        agent = QLearningAgent()
        result = agent.train_episode(env)
        assert len(result) == 3
        reward, length, success = result
        assert isinstance(reward, float)
        assert isinstance(length, int) and length > 0
        assert isinstance(success, bool)

    def test_train_short_run(self):
        """Un entraînement court doit compléter sans erreur."""
        env = make_continuous_env()
        agent = QLearningAgent()
        metrics = agent.train(env, n_episodes=10, verbose_every=0)
        assert len(metrics["rewards"]) == 10
        assert len(metrics["successes"]) == 10

    def test_evaluate_returns_metrics(self):
        """evaluate doit retourner les métriques attendues."""
        env = make_continuous_env()
        agent = QLearningAgent()
        result = agent.evaluate(env, n_episodes=5)
        assert "mean_reward" in result
        assert "success_rate" in result
        assert 0.0 <= result["success_rate"] <= 1.0

    def test_alpha_adaptive_decreases(self):
        """Le learning rate adaptatif doit décroître avec les visites."""
        agent = QLearningAgent(alpha=0.5)
        a0 = agent._alpha(0, 0)   # N=0, α = α₀
        agent.N[0, 0] = 100
        a1 = agent._alpha(0, 0)   # N=100, α < α₀
        assert a1 < a0


class TestQLearningPersistence:
    """Tests de sauvegarde et chargement."""

    def test_save_load_roundtrip(self, tmp_path):
        """Sauvegarder puis charger doit préserver la Q-table."""
        agent = QLearningAgent(optimistic_init=3.0)
        agent.Q[0, 0] = 42.0
        path = str(tmp_path / "test_q.pkl")
        agent.save(path)

        agent2 = QLearningAgent()
        agent2.load(path)
        assert abs(agent2.Q[0, 0] - 42.0) < 1e-6

    def test_save_creates_file(self, tmp_path):
        agent = QLearningAgent()
        path = str(tmp_path / "test.pkl")
        agent.save(path)
        assert os.path.exists(path)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
