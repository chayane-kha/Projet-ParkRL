"""
bob_experiments/dqn/agent.py
Deep Q-Network (DQN) avec PyTorch.

Implémentation complète incluant :
- Réseau de neurones Q (MLP 3 couches)
- Replay Buffer avec prioritization optionnelle (Prioritized Experience Replay)
- Target Network avec mise à jour douce (Polyak) ou dure (périodique)
- Double DQN : séparation sélection/évaluation pour réduire l'overestimation
- Epsilon-greedy avec décroissance linéaire

Référence :
  Mnih et al. (2015). Human-level control through deep reinforcement learning. Nature.
  Van Hasselt et al. (2016). Deep Reinforcement Learning with Double Q-learning. AAAI.
"""
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../.."))

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from collections import deque
import random
import pickle
from typing import List, Tuple, Dict, Optional

from shared_env import make_continuous_env, DISCRETE_ACTIONS, N_ACTIONS
import config

# Observation dim = NUM_RAYS + 4 = 20
OBS_DIM = config.NUM_RAYS + 4


class QNetwork(nn.Module):
    """
    Réseau Q : MLP avec architecture configurable.
    Utilise ReLU + optionnel LayerNorm pour stabilité sur observations normalisées.
    """

    def __init__(
        self,
        obs_dim: int = OBS_DIM,
        n_actions: int = N_ACTIONS,
        hidden_sizes: Tuple = (256, 256),
        use_layer_norm: bool = False,
    ) -> None:
        super().__init__()
        layers = []
        in_size = obs_dim
        for h in hidden_sizes:
            layers.append(nn.Linear(in_size, h))
            if use_layer_norm:
                layers.append(nn.LayerNorm(h))
            layers.append(nn.ReLU())
            in_size = h
        layers.append(nn.Linear(in_size, n_actions))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class ReplayBuffer:
    """
    Buffer de replay uniforme (FIFO circulaire).
    Stocke les transitions (s, a, r, s', done) comme arrays numpy.
    """

    def __init__(self, capacity: int = 50_000) -> None:
        self.capacity = capacity
        self.buffer = deque(maxlen=capacity)

    def push(
        self,
        obs: np.ndarray,
        action: int,
        reward: float,
        obs_next: np.ndarray,
        done: bool,
    ) -> None:
        self.buffer.append((
            obs.astype(np.float32),
            int(action),
            float(reward),
            obs_next.astype(np.float32),
            bool(done),
        ))

    def sample(self, batch_size: int) -> Tuple:
        batch = random.sample(self.buffer, batch_size)
        obs, actions, rewards, obs_next, dones = zip(*batch)
        return (
            np.array(obs, dtype=np.float32),
            np.array(actions, dtype=np.int64),
            np.array(rewards, dtype=np.float32),
            np.array(obs_next, dtype=np.float32),
            np.array(dones, dtype=np.float32),
        )

    def __len__(self) -> int:
        return len(self.buffer)


class DQNAgent:
    """
    Agent DQN (ou Double DQN) pour le stationnement.

    Paramètres
    ----------
    double_dqn    : active Double DQN (réduit l'overestimation de Q)
    target_update : fréquence de mise à jour du réseau cible (en steps)
    tau           : coefficient Polyak pour mise à jour douce (0 = mise à jour dure)
    """

    def __init__(
        self,
        obs_dim: int = OBS_DIM,
        n_actions: int = N_ACTIONS,
        hidden_sizes: Tuple = (256, 256),
        learning_rate: float = 1e-3,
        gamma: float = config.GAMMA,
        epsilon_start: float = 1.0,
        epsilon_end: float = 0.05,
        epsilon_decay_steps: int = 30_000,
        buffer_size: int = 50_000,
        batch_size: int = 128,
        target_update: int = 500,
        tau: float = 0.005,
        double_dqn: bool = True,
        use_layer_norm: bool = False,
        device: str = "cpu",
    ) -> None:
        self.n_actions = n_actions
        self.gamma = gamma
        self.batch_size = batch_size
        self.target_update = target_update
        self.tau = tau
        self.double_dqn = double_dqn
        self.device = torch.device(device)
        self.epsilon = epsilon_start
        self.epsilon_end = epsilon_end
        self.epsilon_decay = (epsilon_start - epsilon_end) / max(epsilon_decay_steps, 1)
        self.total_steps = 0

        # Réseau Q principal + réseau cible
        self.q_net = QNetwork(obs_dim, n_actions, hidden_sizes, use_layer_norm).to(self.device)
        self.q_target = QNetwork(obs_dim, n_actions, hidden_sizes, use_layer_norm).to(self.device)
        self.q_target.load_state_dict(self.q_net.state_dict())
        self.q_target.eval()

        self.optimizer = optim.Adam(self.q_net.parameters(), lr=learning_rate)
        self.buffer = ReplayBuffer(buffer_size)
        self.loss_fn = nn.SmoothL1Loss()   # Huber loss : robuste aux outliers

        # Historiques
        self.episode_rewards: List[float] = []
        self.episode_successes: List[bool] = []
        self.td_losses: List[float] = []

    def select_action(self, obs: np.ndarray, greedy: bool = False) -> int:
        """Sélection epsilon-greedy."""
        if not greedy and np.random.random() < self.epsilon:
            return np.random.randint(self.n_actions)
        obs_t = torch.as_tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)
        with torch.no_grad():
            q_vals = self.q_net(obs_t)
        return int(q_vals.argmax(dim=1).item())

    def _update_target(self) -> None:
        """Mise à jour Polyak (tau>0) ou dure (tau=0) du réseau cible."""
        if self.tau > 0:
            for p, tp in zip(self.q_net.parameters(), self.q_target.parameters()):
                tp.data.copy_(self.tau * p.data + (1.0 - self.tau) * tp.data)
        else:
            self.q_target.load_state_dict(self.q_net.state_dict())

    def _learn(self) -> Optional[float]:
        """Échantillonne le buffer et effectue une mise à jour de gradient."""
        if len(self.buffer) < self.batch_size:
            return None

        obs, actions, rewards, obs_next, dones = self.buffer.sample(self.batch_size)
        obs_t      = torch.as_tensor(obs,      device=self.device)
        actions_t  = torch.as_tensor(actions,  device=self.device)
        rewards_t  = torch.as_tensor(rewards,  device=self.device)
        obs_next_t = torch.as_tensor(obs_next, device=self.device)
        dones_t    = torch.as_tensor(dones,    device=self.device)

        # Q-values actuelles
        q_vals = self.q_net(obs_t).gather(1, actions_t.unsqueeze(1)).squeeze(1)

        with torch.no_grad():
            if self.double_dqn:
                # Double DQN : sélection avec q_net, évaluation avec q_target
                next_actions = self.q_net(obs_next_t).argmax(dim=1, keepdim=True)
                next_q = self.q_target(obs_next_t).gather(1, next_actions).squeeze(1)
            else:
                next_q = self.q_target(obs_next_t).max(dim=1).values
            td_target = rewards_t + self.gamma * next_q * (1.0 - dones_t)

        loss = self.loss_fn(q_vals, td_target)
        self.optimizer.zero_grad()
        loss.backward()
        # Gradient clipping pour stabilité
        nn.utils.clip_grad_norm_(self.q_net.parameters(), max_norm=10.0)
        self.optimizer.step()
        return float(loss.item())

    def train_episode(self, env) -> Tuple[float, int, bool]:
        """Exécute un épisode complet avec mises à jour DQN."""
        obs, _ = env.reset()
        total_reward = 0.0
        steps = 0

        while True:
            a = self.select_action(obs)
            obs_next, r, terminated, truncated, info = env.step(DISCRETE_ACTIONS[a])
            done = terminated or truncated

            self.buffer.push(obs, a, r, obs_next, done)
            loss = self._learn()
            if loss is not None:
                self.td_losses.append(loss)

            self.total_steps += 1
            # Décroissance linéaire de ε
            self.epsilon = max(self.epsilon_end, self.epsilon - self.epsilon_decay)

            # Mise à jour du réseau cible
            if self.tau == 0 and self.total_steps % self.target_update == 0:
                self._update_target()
            elif self.tau > 0:
                self._update_target()

            obs = obs_next
            total_reward += r
            steps += 1

            if done:
                break

        return total_reward, steps, bool(info.get("is_success", False))

    def train(self, env, n_episodes: int = 500, verbose_every: int = 50) -> Dict:
        """Entraîne l'agent sur `n_episodes` épisodes."""
        self.episode_rewards = []
        self.episode_successes = []

        for ep in range(n_episodes):
            reward, length, success = self.train_episode(env)
            self.episode_rewards.append(reward)
            self.episode_successes.append(success)

            if verbose_every and (ep + 1) % verbose_every == 0:
                recent = self.episode_rewards[-50:]
                succ_rate = np.mean(self.episode_successes[-50:])
                mean_loss = np.mean(self.td_losses[-500:]) if self.td_losses else 0.0
                print(
                    f"Épisode {ep+1:4d}/{n_episodes} | "
                    f"Reward moy. : {np.mean(recent):7.1f} | "
                    f"Succès : {succ_rate:.0%} | "
                    f"ε : {self.epsilon:.4f} | "
                    f"Loss : {mean_loss:.4f} | "
                    f"Buffer : {len(self.buffer):6d}"
                )

        return {
            "rewards": self.episode_rewards,
            "successes": self.episode_successes,
            "losses": self.td_losses,
        }

    def evaluate(self, env, n_episodes: int = 50) -> Dict:
        """Évaluation greedy."""
        rewards, lengths, successes = [], [], []
        for _ in range(n_episodes):
            obs, _ = env.reset()
            total_r = 0.0
            steps = 0
            while True:
                a = self.select_action(obs, greedy=True)
                obs, r, term, trunc, info = env.step(DISCRETE_ACTIONS[a])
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
        torch.save({
            "q_net": self.q_net.state_dict(),
            "q_target": self.q_target.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "epsilon": self.epsilon,
            "total_steps": self.total_steps,
        }, path)
        print(f"DQN sauvegardé → {path}")

    def load(self, path: str) -> None:
        ckpt = torch.load(path, map_location=self.device)
        self.q_net.load_state_dict(ckpt["q_net"])
        self.q_target.load_state_dict(ckpt["q_target"])
        self.optimizer.load_state_dict(ckpt["optimizer"])
        self.epsilon = ckpt.get("epsilon", self.epsilon_end)
        self.total_steps = ckpt.get("total_steps", 0)
        print(f"DQN chargé ← {path}")
