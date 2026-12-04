"""
bob_experiments/sarsa/agent.py
SARSA (State-Action-Reward-State-Action) tabulaire avec :
- Mise à jour sur-politique (utilise l'action réellement choisie, contrairement à Q-Learning)
- Epsilon-greedy avec décroissance linéaire par paliers
- Expected SARSA optionnel (en mode 'expected') pour réduire la variance

Algorithme SARSA (Rummery & Niranjan, 1994) :
    Q(s,a) ← Q(s,a) + α·[r + γ·Q(s',a') - Q(s,a)]
où a' est l'action choisie par la politique ε-greedy en s'

Différence clé avec Q-Learning :
- Q-Learning utilise max_a' Q(s',a') (hors-politique, plus optimiste)
- SARSA utilise Q(s', a') avec a' choisi par ε-greedy (sur-politique, plus conservateur)
=> SARSA évite mieux les régions dangereuses (cliff walking, etc.)
"""
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../.."))

import numpy as np
import pickle
from typing import List, Tuple, Dict, Optional

from shared_env import (
    N_STATES, N_ACTIONS, DISCRETE_ACTIONS, discretize_obs, make_continuous_env
)
import config


class SARSAAgent:
    """
    Agent SARSA (ou Expected SARSA) tabulaire pour le stationnement.

    Paramètres
    ----------
    mode : 'sarsa' (standard) ou 'expected' (Expected SARSA, variance réduite)
    """

    def __init__(
        self,
        n_states: int = N_STATES,
        n_actions: int = N_ACTIONS,
        alpha: float = 0.15,
        gamma: float = config.GAMMA,
        epsilon_start: float = 1.0,
        epsilon_end: float = 0.05,
        epsilon_decay: float = 0.994,
        mode: str = "sarsa",          # 'sarsa' ou 'expected'
    ) -> None:
        self.n_states = n_states
        self.n_actions = n_actions
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon = epsilon_start
        self.epsilon_end = epsilon_end
        self.epsilon_decay = epsilon_decay
        self.mode = mode

        # Q-table initialisée à 0 (SARSA standard, pas d'optimisme excessif)
        self.Q = np.zeros((n_states, n_actions), dtype=np.float64)
        self.N = np.zeros((n_states, n_actions), dtype=np.int32)

        # Historiques
        self.episode_rewards: List[float] = []
        self.episode_lengths: List[int] = []
        self.episode_successes: List[bool] = []
        self.epsilons: List[float] = []

    def select_action(self, state: int, greedy: bool = False) -> int:
        """Sélection epsilon-greedy."""
        if not greedy and np.random.random() < self.epsilon:
            return np.random.randint(self.n_actions)
        return int(np.argmax(self.Q[state]))

    def _expected_value(self, state: int) -> float:
        """
        Calcule l'espérance de Q(state, ·) sous la politique ε-greedy :
        E[Q(s,·)] = ε/|A|·Σ Q(s,a) + (1-ε)·max_a Q(s,a)
        """
        q_vals = self.Q[state]
        greedy_val = np.max(q_vals)
        exp_val = (self.epsilon / self.n_actions) * np.sum(q_vals) + \
                  (1.0 - self.epsilon) * greedy_val
        return float(exp_val)

    def update(
        self,
        s: int, a: int, r: float,
        s_next: int, a_next: int,
        done: bool,
    ) -> float:
        """
        Mise à jour SARSA (sur-politique) ou Expected SARSA.
        Retourne le TD-error.
        """
        r = float(np.clip(r, -20.0, 20.0))
        self.N[s, a] += 1
        # Learning rate adaptatif (Robbins-Monro)
        alpha = self.alpha / (1.0 + self.N[s, a] ** 0.5)

        if done:
            td_target = r
        elif self.mode == "expected":
            td_target = r + self.gamma * self._expected_value(s_next)
        else:
            td_target = r + self.gamma * self.Q[s_next, a_next]

        td_error = td_target - self.Q[s, a]
        self.Q[s, a] += alpha * td_error
        return td_error

    def decay_epsilon(self) -> None:
        """Décroissance exponentielle de ε."""
        self.epsilon = max(self.epsilon_end, self.epsilon * self.epsilon_decay)

    def train_episode(self, env) -> Tuple[float, int, bool]:
        """
        Exécute un épisode complet avec mises à jour SARSA (sur-politique).
        a' est choisi avant le step suivant pour respecter la définition SARSA.
        """
        obs, _ = env.reset()
        s = discretize_obs(obs)
        a = self.select_action(s)

        total_reward = 0.0
        steps = 0

        while True:
            action = DISCRETE_ACTIONS[a]
            obs_next, r, terminated, truncated, info = env.step(action)
            s_next = discretize_obs(obs_next)
            done = terminated or truncated

            # Choisir a' AVANT la mise à jour (définition SARSA)
            a_next = self.select_action(s_next) if not done else 0

            self.update(s, a, r, s_next, a_next, done)
            s, a = s_next, a_next
            total_reward += r
            steps += 1

            if done:
                break

        success = bool(info.get("is_success", False))
        return total_reward, steps, success

    def train(self, env, n_episodes: int = 5000, verbose_every: int = 500) -> Dict:
        """Entraîne l'agent sur `n_episodes` épisodes."""
        self.episode_rewards = []
        self.episode_lengths = []
        self.episode_successes = []
        self.epsilons = []

        for ep in range(n_episodes):
            reward, length, success = self.train_episode(env)
            self.episode_rewards.append(reward)
            self.episode_lengths.append(length)
            self.episode_successes.append(success)
            self.epsilons.append(self.epsilon)
            self.decay_epsilon()

            if verbose_every and (ep + 1) % verbose_every == 0:
                recent = self.episode_rewards[-100:]
                succ_rate = np.mean(self.episode_successes[-100:])
                print(
                    f"Épisode {ep+1:5d}/{n_episodes} | "
                    f"Mode {self.mode:8s} | "
                    f"Récompense moy. : {np.mean(recent):7.1f} | "
                    f"Succès : {succ_rate:.0%} | "
                    f"ε : {self.epsilon:.4f}"
                )

        return {
            "rewards": self.episode_rewards,
            "lengths": self.episode_lengths,
            "successes": self.episode_successes,
            "epsilons": self.epsilons,
        }

    def evaluate(self, env, n_episodes: int = 100) -> Dict:
        """Évalue l'agent en mode greedy (ε=0)."""
        rewards, lengths, successes = [], [], []
        for _ in range(n_episodes):
            obs, _ = env.reset()
            s = discretize_obs(obs)
            total_r = 0.0
            steps = 0
            while True:
                a = self.select_action(s, greedy=True)
                obs, r, term, trunc, info = env.step(DISCRETE_ACTIONS[a])
                s = discretize_obs(obs)
                total_r += r
                steps += 1
                if term or trunc:
                    break
            rewards.append(total_r)
            lengths.append(steps)
            successes.append(bool(info.get("is_success", False)))
        return {
            "mean_reward": float(np.mean(rewards)),
            "std_reward": float(np.std(rewards)),
            "success_rate": float(np.mean(successes)),
            "mean_length": float(np.mean(lengths)),
        }

    def save(self, path: str) -> None:
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump({"Q": self.Q, "N": self.N, "epsilon": self.epsilon, "mode": self.mode}, f)
        print(f"Q-table SARSA sauvegardée → {path}")

    def load(self, path: str) -> None:
        with open(path, "rb") as f:
            data = pickle.load(f)
        self.Q = data["Q"]
        self.N = data["N"]
        self.epsilon = data.get("epsilon", self.epsilon_end)
        self.mode = data.get("mode", self.mode)
        print(f"Q-table SARSA chargée ← {path}")
