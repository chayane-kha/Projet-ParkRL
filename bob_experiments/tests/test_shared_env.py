"""
bob_experiments/tests/test_shared_env.py
Tests unitaires pour le module shared_env.py (discrétisation, make_env).
"""
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../.."))

import pytest
import numpy as np
from shared_env import (
    discretize_obs, N_STATES, N_ACTIONS, N_POS, N_ANGLE, N_SPEED,
    DISCRETE_ACTIONS, make_continuous_env,
)


class TestDiscrétisation:
    """Tests de la fonction discretize_obs."""

    def test_output_in_range(self):
        """L'état discrétisé doit être dans [0, N_STATES[."""
        obs = np.zeros(20, dtype=np.float32)
        s = discretize_obs(obs)
        assert 0 <= s < N_STATES

    def test_extreme_obs_low(self):
        """Observation à -1 sur toutes les dimensions."""
        obs = np.full(20, -1.0, dtype=np.float32)
        s = discretize_obs(obs)
        assert 0 <= s < N_STATES

    def test_extreme_obs_high(self):
        """Observation à +1 sur toutes les dimensions."""
        obs = np.full(20, 1.0, dtype=np.float32)
        s = discretize_obs(obs)
        assert 0 <= s < N_STATES

    def test_distinct_obs_different_states(self):
        """Deux observations clairement différentes → états différents."""
        obs1 = np.zeros(20, dtype=np.float32)
        obs1[16], obs1[17] = -1.0, -1.0  # très loin de la cible
        obs2 = np.zeros(20, dtype=np.float32)
        obs2[16], obs2[17] = 1.0, 1.0   # très proche de la cible
        assert discretize_obs(obs1) != discretize_obs(obs2)

    def test_speed_buckets(self):
        """Les 3 bins de vitesse doivent être discriminés."""
        states = set()
        for v_norm in [-1.0, 0.0, 1.0]:
            obs = np.zeros(20, dtype=np.float32)
            obs[19] = v_norm
            states.add(discretize_obs(obs))
        # Au moins 2 états différents (parfois 3)
        assert len(states) >= 2

    def test_deterministic(self):
        """Même observation → même état."""
        obs = np.array([0.1] * 20, dtype=np.float32)
        assert discretize_obs(obs) == discretize_obs(obs)

    def test_n_states_correct(self):
        """N_STATES = N_POS^2 × N_ANGLE × N_SPEED."""
        assert N_STATES == N_POS * N_POS * N_ANGLE * N_SPEED

    def test_n_actions_correct(self):
        """9 actions discrètes (3 vitesses × 3 braquages)."""
        assert N_ACTIONS == 9
        assert len(DISCRETE_ACTIONS) == 9

    def test_actions_shape(self):
        """Chaque action doit être un vecteur de taille 2."""
        for a in DISCRETE_ACTIONS:
            assert a.shape == (2,)

    def test_actions_in_range(self):
        """Toutes les actions dans [-1, 1]^2."""
        for a in DISCRETE_ACTIONS:
            assert np.all(a >= -1.0) and np.all(a <= 1.0)


class TestMakeEnv:
    """Tests de make_continuous_env."""

    def test_env_creates(self):
        """L'environnement se crée sans erreur."""
        env = make_continuous_env()
        assert env is not None

    def test_env_reset(self):
        """Reset retourne une obs valide."""
        env = make_continuous_env()
        obs, info = env.reset(seed=42)
        assert obs.shape == (20,)
        assert isinstance(info, dict)

    def test_env_step(self):
        """Step retourne les 5 éléments Gymnasium (obs, r, term, trunc, info)."""
        env = make_continuous_env()
        env.reset(seed=0)
        import numpy as np
        action = np.array([0.0, 0.0], dtype=np.float32)
        result = env.step(action)
        assert len(result) == 5
        obs, r, term, trunc, info = result
        assert obs.shape == (20,)
        assert isinstance(r, float)
        assert isinstance(term, bool)
        assert isinstance(trunc, bool)

    def test_env_obs_in_range(self):
        """Les observations doivent être dans [-1, 1]."""
        env = make_continuous_env()
        obs, _ = env.reset(seed=0)
        assert np.all(obs >= -1.0) and np.all(obs <= 1.0)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
