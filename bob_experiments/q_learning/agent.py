"""
bob_experiments/q_learning/agent.py
Q-Learning tabulaire optimisé avec :
- Epsilon-greedy avec décroissance exponentielle
- Initialisation optimiste de la Q-table
- Learning rate adaptatif par état (compteur de visites)
- Reward clipping pour la stabilité

Algorithme Q-Learning (Watkins, 1989) :
    Q(s,a) ← Q(s,a) + α(s,a) · [r + γ·max_a' Q(s',a') - Q(s,a)]
où α(s,a) = α₀ / (1 + n(s,a)^0.6)  (Robbins-Monro avec compteur de visites)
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


class QLearningAgent:
    """
    Agent Q-Learning tabulaire pour le stationnement automatique.

    Paramètres
    ----------
    n_states       : taille de l'espace d'états discret (1029)
    n_actions      : nombre d'actions discrètes (9)
    alpha          : learning rate initial
    gamma          : facteur de discount
    epsilon_start  : epsilon initial (exploration)
    epsilon_end    : epsilon minimal
    epsilon_decay  : coefficient de décroissance exponentielle par épisode
    optimistic_init: valeur initiale de la Q-table (exploration optimiste)
    """

    def __init__(
        self,
        n_states: int = N_STATES,
        n_actions: int = N_ACTIONS,
        alpha: float = 0.15,
        gamma: float = config.GAMMA,
        epsilon_start: float = 1.0,
        epsilon_end: float = 0.05,
        epsilon_decay: float = 0.995,
        optimistic_init: float = 2.0,
        lr_decay_exp: float = 0.6,
    ) -> None:
        self.n_states = n_states
        self.n_actions = n_actions
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon = epsilon_start
        self.epsilon_end = epsilon_end
        self.epsilon_decay = epsilon_decay
        self.lr_decay_exp = lr_decay_exp

        # Q-table initialisée de façon optimiste pour encourager l'exploration
        self.Q = np.full((n_states, n_actions), optimistic_init, dtype=np.float64)
        # Compteur de visites (s, a) pour learning rate adaptatif
        self.N = np.zeros((n_states, n_actions), dtype=np.int32)

        # Historiques
        self.episode_rewards: List[float] = []
        self.episode_lengths: List[int] = []
        self.episode_successes: List[bool] = []
        self.epsilons: List[float] = []

    def _alpha(self, s: int, a: int) -> float:
        """Learning rate adaptatif décroissant selon les visites de (s,a)."""
        n = self.N[s, a]
        return self.alpha / (1.0 + n ** self.lr_decay_exp)

    def select_action(self, state: int, greedy: bool = False) -> int:
        """Sélection epsilon-greedy (ou greedy en évaluation)."""
        if not greedy and np.random.random() < self.epsilon:
            return np.random.randint(self.n_actions)
        return int(np.argmax(self.Q[state]))

    def update(self, s: int, a: int, r: float, s_next: int, done: bool) -> float:
        """
        Mise à jour Q-Learning (hors-politique) :
            Q(s,a) ← Q(s,a) + α·[r + γ·max Q(s',·) - Q(s,a)]
        Retourne le TD-error.
        """
        r = float(np.clip(r, -20.0, 20.0))   # clip pour stabilité
        self.N[s, a] += 1
        alpha = self._alpha(s, a)

        td_target = r if done else r + self.gamma * np.max(self.Q[s_next])
        td_error = td_target - self.Q[s, a]
        self.Q[s, a] += alpha * td_error
        return td_error

    def decay_epsilon(self) -> None:
        """Décroissance exponentielle de l'epsilon après chaque épisode."""
        self.epsilon = max(self.epsilon_end, self.epsilon * self.epsilon_decay)

    def train_episode(self, env) -> Tuple[float, int, bool]:
        """
        Exécute un épisode complet et effectue les mises à jour Q-Learning.
        Retourne (récompense_totale, longueur, succès).
        """
        obs, _ = env.reset()
        s = discretize_obs(obs)
        total_reward = 0.0
        steps = 0

        while True:
            a = self.select_action(s)
            action = DISCRETE_ACTIONS[a]
            obs_next, r, terminated, truncated, info = env.step(action)
            s_next = discretize_obs(obs_next)
            done = terminated or truncated

            self.update(s, a, r, s_next, done)
            s = s_next
            total_reward += r
            steps += 1

            if done:
                break

        success = bool(info.get("is_success", False))
        return total_reward, steps, success

    def train(self, env, n_episodes: int = 5000, verbose_every: int = 500) -> Dict:
        """
        Entraîne l'agent sur `n_episodes` épisodes.
        Retourne un dict de métriques.
        """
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
                    f"Récompense moy. (100 ep) : {np.mean(recent):7.1f} | "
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
        """Sauvegarde la Q-table et les hyperparamètres."""
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump({"Q": self.Q, "N": self.N, "epsilon": self.epsilon}, f)
        print(f"Q-table sauvegardée → {path}")

    def load(self, path: str) -> None:
        """Charge une Q-table sauvegardée."""
        with open(path, "rb") as f:
            data = pickle.load(f)
        self.Q = data["Q"]
        self.N = data["N"]
        self.epsilon = data.get("epsilon", self.epsilon_end)
        print(f"Q-table chargée ← {path}")
