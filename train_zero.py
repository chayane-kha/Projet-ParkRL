"""
Entraînement complet depuis zéro avec la récompense finale (B), à lancer sur un PC avec plusieurs coeurs.

Usage (depuis la racine du projet) :
    .venv\\Scripts\\python train_zero.py                 -> 3 millions de pas, modèle models/ppo_zero_dlp.zip
    .venv\\Scripts\\python train_zero.py 1000000 essai   -> autre nombre de pas, models/ppo_zero_essai.zip

La récompense est celle de l'environnement par défaut : config.py + data/penalties.json
(multiplicateurs STATS19 et réglages Dragon Lake Parking). Le modèle de référence n'est pas écrasé,
et les sauvegardes intermédiaires vont dans models/zero_<nom>/.
"""
import os, sys, time, warnings
from collections import deque
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import SubprocVecEnv, VecNormalize

import config
from env.parking_env import ContinuousParkingEnv

P_DEPART_DOS = 0.25   # part des départs dos à la place


def make_env(rank, seed=0):
    def _init():
        env = ContinuousParkingEnv(p_depart_dos=P_DEPART_DOS)
        env = Monitor(env, info_keywords=("is_success",))
        env.reset(seed=seed + rank)
        return env
    return _init


class Suivi(BaseCallback):
    """Fait avancer le curriculum, affiche la progression et sauvegarde régulièrement."""

    def __init__(self, total, dossier):
        super().__init__()
        self.total, self.dossier = total, dossier
        self.succes, self.recomp = deque(maxlen=300), deque(maxlen=300)
        self.historique, self.t0, self.dernier_affichage, self.derniere_sauvegarde = [], time.time(), 0, 0

    def _on_step(self):
        prog = min(1.0, self.num_timesteps / (0.5 * self.total))
        if self.n_calls % 50 == 0:
            self.training_env.env_method("set_curriculum_progress", prog)
        for info in self.locals["infos"]:
            if "episode" in info:
                ok = bool(info.get("is_success", False))
                self.succes.append(ok); self.recomp.append(info["episode"]["r"])
                self.historique.append((self.num_timesteps, info["episode"]["r"], ok))
        if self.num_timesteps - self.dernier_affichage >= 50_000:
            self.dernier_affichage = self.num_timesteps
            vit = self.num_timesteps / (time.time() - self.t0)
            reste = (self.total - self.num_timesteps) / max(vit, 1) / 60
            print(f"{self.num_timesteps:>9,} pas | curriculum {prog:.2f} | réussite {np.mean(self.succes) if self.succes else 0:.0%} "
                  f"| récompense {np.mean(self.recomp) if self.recomp else 0:7.1f} | {vit:,.0f} pas/s | reste ~{reste:.0f} min", flush=True)
        if self.num_timesteps - self.derniere_sauvegarde >= 500_000:
            self.derniere_sauvegarde = self.num_timesteps
            self.model.save(os.path.join(self.dossier, f"ppo_{self.num_timesteps // 1000}k.zip"))
        return True


if __name__ == "__main__":
    total = int(sys.argv[1]) if len(sys.argv) > 1 else 3_000_000
    nom = sys.argv[2] if len(sys.argv) > 2 else "dlp"
    n_envs = max(2, min(12, (os.cpu_count() or 4) - 2))
    torch.set_num_threads(1)
    dossier = os.path.join("models", f"zero_{nom}"); os.makedirs(dossier, exist_ok=True)
    e = ContinuousParkingEnv()
    print(f"{n_envs} environnements en parallèle, {total:,} pas -> models/ppo_zero_{nom}.zip", flush=True)
    print(f"récompense : volant {e.penalty_steer_change}, marge {e.penalty_safety_margin}, vitesse près des voitures {e.penalty_speed_near}", flush=True)

    venv = VecNormalize(SubprocVecEnv([make_env(i) for i in range(n_envs)]),
                        norm_obs=False, norm_reward=True, clip_reward=10.0, gamma=config.GAMMA)
    model = PPO("MlpPolicy", venv, learning_rate=3e-4, n_steps=1024, batch_size=256, n_epochs=10,
                gamma=config.GAMMA, gae_lambda=0.95, ent_coef=0.0, seed=0, device="cpu", verbose=0,
                policy_kwargs=dict(net_arch=dict(pi=[128, 128], vf=[128, 128]), log_std_init=-0.4))
    cb = Suivi(total, dossier)
    model.learn(total_timesteps=total, callback=cb)
    model.save(os.path.join("models", f"ppo_zero_{nom}.zip"))
    pd.DataFrame(cb.historique, columns=["pas", "recompense", "succes"]).to_csv(
        os.path.join("models", f"historique_zero_{nom}.csv"), index=False)
    venv.close()
    print(f"Terminé : models/ppo_zero_{nom}.zip", flush=True)
