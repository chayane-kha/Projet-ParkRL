"""
bob_experiments/ppo/agent.py
Proximal Policy Optimization (PPO) implémenté from scratch avec PyTorch.

Architecture Actor-Critic :
- Actor (politique) : MLP → distribution Gaussienne sur les actions continues
- Critic (valeur) : MLP → scalaire V(s)

Algorithme PPO-Clip (Schulman et al. 2017) :
  L_CLIP(θ) = E[min(r_t(θ)·Â_t, clip(r_t(θ), 1-ε, 1+ε)·Â_t)]
  r_t(θ) = π_θ(a|s) / π_θ_old(a|s)

Avantages estimés avec GAE (Generalized Advantage Estimation) :
  Â_t = δ_t + (γλ)·δ_{t+1} + ... où δ_t = r_t + γ·V(s_{t+1}) - V(s_t)
"""
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../.."))

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Normal
from typing import List, Tuple, Dict, Optional

from shared_env import make_continuous_env
import config

OBS_DIM = config.NUM_RAYS + 4   # 20
ACT_DIM = 2                      # (vitesse, braquage) ∈ [-1, 1]²


def _init_weights(module: nn.Module, std: float = np.sqrt(2), bias: float = 0.0) -> None:
    """Initialisation orthogonale (meilleure que Xavier pour les politiques)."""
    if isinstance(module, nn.Linear):
        nn.init.orthogonal_(module.weight, std)
        nn.init.constant_(module.bias, bias)


class ActorCritic(nn.Module):
    """
    Réseau Actor-Critic partagé.
    - Actor : µ(s) et log_σ(s) → Gaussienne diagonale
    - Critic : V(s) scalaire
    Poids partiellement partagés (tronc commun optionnel).
    """

    def __init__(
        self,
        obs_dim: int = OBS_DIM,
        act_dim: int = ACT_DIM,
        hidden: Tuple = (128, 128),
        log_std_init: float = -0.4,
        shared_backbone: bool = False,
    ) -> None:
        super().__init__()
        self.shared_backbone = shared_backbone

        def mlp(sizes, activation=nn.Tanh):
            layers = []
            for i in range(len(sizes) - 1):
                layers.append(nn.Linear(sizes[i], sizes[i+1]))
                if i < len(sizes) - 2:
                    layers.append(activation())
            return nn.Sequential(*layers)

        in_sizes = [obs_dim] + list(hidden)

        if shared_backbone:
            # Tronc partagé → tête actor + tête critic
            self.backbone = mlp(in_sizes, nn.Tanh)
            self.actor_head = nn.Linear(hidden[-1], act_dim)
            self.critic_head = nn.Linear(hidden[-1], 1)
        else:
            # Réseaux séparés actor / critic
            self.actor_net  = mlp(in_sizes + [act_dim], nn.Tanh)
            self.critic_net = mlp(in_sizes + [1], nn.Tanh)

        # log_std appris séparément (non dépendant de l'état)
        self.log_std = nn.Parameter(torch.ones(act_dim) * log_std_init)

        # Initialisation orthogonale
        self.apply(_init_weights)
        # Dernière couche de l'actor avec std réduit pour actions initiales modérées
        if shared_backbone:
            _init_weights(self.actor_head, std=0.01)
            _init_weights(self.critic_head, std=1.0)
        else:
            _init_weights(list(self.actor_net.children())[-1], std=0.01)
            _init_weights(list(self.critic_net.children())[-1], std=1.0)

    def forward_actor(self, obs: torch.Tensor) -> Normal:
        """Retourne la distribution Gaussienne π(·|s)."""
        if self.shared_backbone:
            features = self.backbone(obs)
            mean = self.actor_head(features)
        else:
            mean = self.actor_net(obs)
        std = torch.exp(self.log_std.clamp(-4, 1)).expand_as(mean)
        return Normal(mean, std)

    def forward_critic(self, obs: torch.Tensor) -> torch.Tensor:
        """Retourne V(s)."""
        if self.shared_backbone:
            features = self.backbone(obs)
            return self.critic_head(features).squeeze(-1)
        else:
            return self.critic_net(obs).squeeze(-1)

    def forward(self, obs: torch.Tensor) -> Tuple[Normal, torch.Tensor]:
        """Retourne (distribution, valeur)."""
        dist = self.forward_actor(obs)
        value = self.forward_critic(obs)
        return dist, value


class RolloutBuffer:
    """Buffer pour stocker les rollouts d'un épisode (avant mise à jour PPO)."""

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.obs: List[np.ndarray] = []
        self.actions: List[np.ndarray] = []
        self.rewards: List[float] = []
        self.values: List[float] = []
        self.log_probs: List[float] = []
        self.dones: List[bool] = []

    def push(
        self,
        obs: np.ndarray,
        action: np.ndarray,
        reward: float,
        value: float,
        log_prob: float,
        done: bool,
    ) -> None:
        self.obs.append(obs.astype(np.float32))
        self.actions.append(action.astype(np.float32))
        self.rewards.append(float(reward))
        self.values.append(float(value))
        self.log_probs.append(float(log_prob))
        self.dones.append(bool(done))

    def compute_returns_advantages(
        self, last_value: float, gamma: float, gae_lambda: float
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Calcule les returns et avantages GAE.
        GAE : Â_t = Σ_{l=0}^{T-t} (γλ)^l · δ_{t+l}
              δ_t = r_t + γ·V(s_{t+1}) - V(s_t)
        """
        n = len(self.rewards)
        advantages = np.zeros(n, dtype=np.float32)
        returns = np.zeros(n, dtype=np.float32)

        gae = 0.0
        next_value = last_value
        for t in reversed(range(n)):
            mask = 1.0 - float(self.dones[t])
            delta = self.rewards[t] + gamma * next_value * mask - self.values[t]
            gae = delta + gamma * gae_lambda * mask * gae
            advantages[t] = gae
            next_value = self.values[t]

        returns = advantages + np.array(self.values, dtype=np.float32)
        return returns, advantages

    def to_tensors(self, device: torch.device) -> Dict[str, torch.Tensor]:
        return {
            "obs":       torch.as_tensor(np.array(self.obs),       dtype=torch.float32, device=device),
            "actions":   torch.as_tensor(np.array(self.actions),   dtype=torch.float32, device=device),
            "log_probs": torch.as_tensor(np.array(self.log_probs), dtype=torch.float32, device=device),
        }


class PPOAgent:
    """
    Agent PPO from scratch pour le stationnement continu.

    Paramètres
    ----------
    clip_eps     : coefficient de clipping PPO (ε dans L_CLIP)
    ent_coef     : coefficient d'entropie pour encourager l'exploration
    vf_coef      : coefficient de la loss de la valeur
    n_steps      : nombre de steps par rollout avant mise à jour
    n_epochs     : nombre d'époques de mise à jour sur chaque rollout
    max_grad_norm: norme maximale du gradient (clipping)
    """

    def __init__(
        self,
        obs_dim: int = OBS_DIM,
        act_dim: int = ACT_DIM,
        hidden: Tuple = (128, 128),
        learning_rate: float = 3e-4,
        gamma: float = config.GAMMA,
        gae_lambda: float = 0.95,
        clip_eps: float = 0.2,
        ent_coef: float = 0.01,
        vf_coef: float = 0.5,
        n_steps: int = 2048,
        n_epochs: int = 10,
        batch_size: int = 128,
        max_grad_norm: float = 0.5,
        log_std_init: float = -0.4,
        shared_backbone: bool = False,
        device: str = "cpu",
    ) -> None:
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.clip_eps = clip_eps
        self.ent_coef = ent_coef
        self.vf_coef = vf_coef
        self.n_steps = n_steps
        self.n_epochs = n_epochs
        self.batch_size = batch_size
        self.max_grad_norm = max_grad_norm
        self.device = torch.device(device)

        self.policy = ActorCritic(obs_dim, act_dim, hidden, log_std_init, shared_backbone).to(self.device)
        self.optimizer = optim.Adam(self.policy.parameters(), lr=learning_rate, eps=1e-5)

        self.buffer = RolloutBuffer()
        self.episode_rewards: List[float] = []
        self.episode_successes: List[bool] = []
        self.policy_losses: List[float] = []
        self.value_losses: List[float] = []
        self.entropy_losses: List[float] = []
        self.total_steps = 0

    def select_action(self, obs: np.ndarray, deterministic: bool = False) -> Tuple[np.ndarray, float, float]:
        """
        Retourne (action clippée dans [-1,1], log_prob, valeur).
        """
        obs_t = torch.as_tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)
        with torch.no_grad():
            dist, value = self.policy(obs_t)
            if deterministic:
                action = dist.mean
            else:
                action = dist.sample()
            log_prob = dist.log_prob(action).sum(-1)

        action_np = action.squeeze(0).cpu().numpy()
        action_np = np.clip(action_np, -1.0, 1.0)
        return action_np, float(log_prob.item()), float(value.item())

    def _update(self, returns: np.ndarray, advantages: np.ndarray, tensors: Dict) -> Dict:
        """
        Effectue `n_epochs` passes de mise à jour PPO sur le rollout collecté.
        Retourne les métriques de loss.
        """
        returns_t    = torch.as_tensor(returns,    dtype=torch.float32, device=self.device)
        advantages_t = torch.as_tensor(advantages, dtype=torch.float32, device=self.device)

        # Normalisation des avantages (réduction de variance)
        advantages_t = (advantages_t - advantages_t.mean()) / (advantages_t.std() + 1e-8)

        obs_t      = tensors["obs"]
        actions_t  = tensors["actions"]
        old_lp_t   = tensors["log_probs"]

        n = len(returns_t)
        indices = np.arange(n)
        p_losses, v_losses, ent_losses = [], [], []

        for _ in range(self.n_epochs):
            np.random.shuffle(indices)
            for start in range(0, n, self.batch_size):
                idx = indices[start:start + self.batch_size]
                idx_t = torch.as_tensor(idx, dtype=torch.long, device=self.device)

                obs_b    = obs_t[idx_t]
                acts_b   = actions_t[idx_t]
                old_lp_b = old_lp_t[idx_t]
                ret_b    = returns_t[idx_t]
                adv_b    = advantages_t[idx_t]

                dist, values_b = self.policy(obs_b)
                new_log_prob = dist.log_prob(acts_b).sum(-1)
                entropy = dist.entropy().sum(-1).mean()

                # Ratio r_t(θ) = exp(log π_new - log π_old)
                ratio = torch.exp(new_log_prob - old_lp_b)
                # L_CLIP
                p_loss1 = ratio * adv_b
                p_loss2 = torch.clamp(ratio, 1 - self.clip_eps, 1 + self.clip_eps) * adv_b
                policy_loss = -torch.min(p_loss1, p_loss2).mean()

                # Loss critique (MSE sur les returns)
                value_loss = nn.functional.mse_loss(values_b, ret_b)

                # Loss totale
                loss = policy_loss + self.vf_coef * value_loss - self.ent_coef * entropy

                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.policy.parameters(), self.max_grad_norm)
                self.optimizer.step()

                p_losses.append(policy_loss.item())
                v_losses.append(value_loss.item())
                ent_losses.append(entropy.item())

        return {
            "policy_loss": float(np.mean(p_losses)),
            "value_loss": float(np.mean(v_losses)),
            "entropy": float(np.mean(ent_losses)),
        }

    def collect_rollout(self, env) -> Tuple[float, bool]:
        """
        Collecte `n_steps` interactions dans le buffer.
        Retourne (récompense épisode en cours, si épisode terminé ce rollout).
        """
        obs, _ = env.reset()
        ep_reward = 0.0
        ep_success = False
        steps_since_last_ep = 0

        self.buffer.reset()
        ep_rewards_this_rollout = []
        ep_successes_this_rollout = []
        current_ep_reward = 0.0

        for _ in range(self.n_steps):
            action, log_prob, value = self.select_action(obs)
            obs_next, r, terminated, truncated, info = env.step(action)
            done = terminated or truncated

            self.buffer.push(obs, action, r, value, log_prob, done)
            obs = obs_next
            current_ep_reward += r
            self.total_steps += 1

            if done:
                ep_rewards_this_rollout.append(current_ep_reward)
                ep_successes_this_rollout.append(bool(info.get("is_success", False)))
                self.episode_rewards.extend(ep_rewards_this_rollout[-1:])
                self.episode_successes.extend(ep_successes_this_rollout[-1:])
                current_ep_reward = 0.0
                obs, _ = env.reset()

        # Valeur du dernier état pour bootstrap
        _, _, last_value = self.select_action(obs)
        return last_value, ep_rewards_this_rollout, ep_successes_this_rollout

    def train(self, env, total_steps: int = 200_000, verbose_every: int = 10_000) -> Dict:
        """
        Entraîne l'agent sur `total_steps` interactions.
        """
        self.episode_rewards = []
        self.episode_successes = []
        last_print = 0

        obs, _ = env.reset()

        while self.total_steps < total_steps:
            last_value, ep_rewards, ep_successes = self.collect_rollout(env)

            returns, advantages = self.buffer.compute_returns_advantages(
                last_value, self.gamma, self.gae_lambda
            )
            tensors = self.buffer.to_tensors(self.device)
            loss_metrics = self._update(returns, advantages, tensors)

            self.policy_losses.append(loss_metrics["policy_loss"])
            self.value_losses.append(loss_metrics["value_loss"])
            self.entropy_losses.append(loss_metrics["entropy"])

            if verbose_every and self.total_steps - last_print >= verbose_every:
                last_print = self.total_steps
                recent = self.episode_rewards[-50:] if self.episode_rewards else [0]
                succ_rate = np.mean(self.episode_successes[-50:]) if self.episode_successes else 0
                print(
                    f"Steps {self.total_steps:7d}/{total_steps} | "
                    f"Reward moy. : {np.mean(recent):7.1f} | "
                    f"Succès : {succ_rate:.0%} | "
                    f"π-loss : {loss_metrics['policy_loss']:7.4f} | "
                    f"V-loss : {loss_metrics['value_loss']:7.4f} | "
                    f"Entropie : {loss_metrics['entropy']:.4f}"
                )

        return {
            "rewards": self.episode_rewards,
            "successes": self.episode_successes,
            "policy_losses": self.policy_losses,
            "value_losses": self.value_losses,
            "entropy_losses": self.entropy_losses,
        }

    def evaluate(self, env, n_episodes: int = 50) -> Dict:
        """Évaluation déterministe."""
        rewards, lengths, successes = [], [], []
        for _ in range(n_episodes):
            obs, _ = env.reset()
            total_r = 0.0
            steps = 0
            while True:
                action, _, _ = self.select_action(obs, deterministic=True)
                obs, r, term, trunc, info = env.step(action)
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
            "policy": self.policy.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "total_steps": self.total_steps,
        }, path)
        print(f"PPO sauvegardé → {path}")

    def load(self, path: str) -> None:
        ckpt = torch.load(path, map_location=self.device)
        self.policy.load_state_dict(ckpt["policy"])
        self.optimizer.load_state_dict(ckpt["optimizer"])
        self.total_steps = ckpt.get("total_steps", 0)
        print(f"PPO chargé ← {path}")
