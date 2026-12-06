"""
Entraînement complet depuis zéro avec la récompense finale (B), à lancer sur un PC avec plusieurs coeurs.

Usage (depuis la racine du projet) :
    .venv\\Scripts\\python train_zero.py                 -> 3 millions de pas, modèle models/ppo_zero_dlp.zip
    .venv\\Scripts\\python train_zero.py 1000000 essai   -> autre nombre de pas, models/ppo_zero_essai.zip
    .venv\\Scripts\\python train_zero.py 1000000 essai reglages.json -> récompense et places lues dans un fichier
      (c'est ce que fait le bouton de réentraînement de l'interface Streamlit)

La récompense est celle de l'environnement par défaut : config.py + data/penalties.json
(multiplicateurs STATS19 et réglages Dragon Lake Parking). Le modèle de référence n'est pas écrasé,
et les sauvegardes intermédiaires vont dans models/zero_<nom>/.
"""
import json, os, sys, time, warnings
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


def make_env(rank, seed=0, reglages=None):
    def _init():
        r = dict(reglages or {})
        r.setdefault("p_depart_dos", P_DEPART_DOS)
        env = ContinuousParkingEnv(**r)
        env = Monitor(env, info_keywords=("is_success",))
        env.reset(seed=seed + rank)
        return env
    return _init


def ecrire_progression(dossier, pas, total, curriculum, reussite, reste_min, termine):
    """Petit fichier lu par l'interface Streamlit pour afficher l'avancement."""
    with open(os.path.join(dossier, "progression.json"), "w", encoding="utf-8") as f:
        json.dump({"pas": int(pas), "total": int(total), "curriculum": round(curriculum, 3),
                   "reussite": round(reussite, 3), "reste_min": round(reste_min, 1),
                   "termine": termine}, f)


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
            ecrire_progression(self.dossier, self.num_timesteps, self.total, prog,
                               float(np.mean(self.succes)) if self.succes else 0.0, reste, False)
            print(f"{self.num_timesteps:>9,} pas | curriculum {prog:.2f} | réussite {np.mean(self.succes) if self.succes else 0:.0%} "
                  f"| récompense {np.mean(self.recomp) if self.recomp else 0:7.1f} | {vit:,.0f} pas/s | reste ~{reste:.0f} min", flush=True)
        if self.num_timesteps - self.derniere_sauvegarde >= 500_000:
            self.derniere_sauvegarde = self.num_timesteps
            self.model.save(os.path.join(self.dossier, f"ppo_{self.num_timesteps // 1000}k.zip"))
        return True


if __name__ == "__main__":
    total = int(sys.argv[1]) if len(sys.argv) > 1 else 3_000_000
    nom = sys.argv[2] if len(sys.argv) > 2 else "dlp"
    # poids optionnels : marge de sécurité puis vitesse près des voitures (ex : -2 -2)
    reglages = {}
    if len(sys.argv) > 3 and sys.argv[3].endswith(".json"):
        with open(sys.argv[3], encoding="utf-8") as f:
            reglages = json.load(f)
    else:
        if len(sys.argv) > 3: reglages["penalty_safety_margin"] = float(sys.argv[3])
        if len(sys.argv) > 4: reglages["penalty_speed_near"] = float(sys.argv[4])
    n_envs = max(2, min(16, (os.cpu_count() or 4) - 2))
    torch.set_num_threads(1)
    dossier = os.path.join("models", f"zero_{nom}"); os.makedirs(dossier, exist_ok=True)
    # Paramètres PPO optionnels (non passés à ContinuousParkingEnv)
    net_width = int(reglages.pop("net_width", 128))
    ent_coef = float(reglages.pop("ent_coef", 0.0))
    lr_start = float(reglages.pop("learning_rate", 3e-4))
    e = ContinuousParkingEnv(**{k: v for k, v in reglages.items() if k != "p_depart_dos"})
    ecrire_progression(dossier, 0, total, 0.0, 0.0, 0.0, False)
    print(f"{n_envs} environnements en parallèle, {total:,} pas -> models/ppo_zero_{nom}.zip", flush=True)
    print(f"récompense : volant {e.penalty_steer_change}, marge {e.penalty_safety_margin}, vitesse près des voitures {e.penalty_speed_near}", flush=True)

    venv = VecNormalize(SubprocVecEnv([make_env(i, reglages=reglages) for i in range(n_envs)]),
                        norm_obs=False, norm_reward=True, clip_reward=10.0, gamma=config.GAMMA)
    lr_schedule = (lambda frac: lr_start * max(0.15, frac)) if net_width > 128 else lr_start
    model = PPO("MlpPolicy", venv, learning_rate=lr_schedule, n_steps=1024, batch_size=256, n_epochs=10,
                gamma=config.GAMMA, gae_lambda=0.95, ent_coef=ent_coef, seed=0, device="cpu", verbose=0,
                policy_kwargs=dict(net_arch=dict(pi=[net_width, net_width], vf=[net_width, net_width]), log_std_init=-0.4))
    cb = Suivi(total, dossier)
    model.learn(total_timesteps=total, callback=cb)
    model.save(os.path.join("models", f"ppo_zero_{nom}.zip"))
    pd.DataFrame(cb.historique, columns=["pas", "recompense", "succes"]).to_csv(
        os.path.join("models", f"historique_zero_{nom}.csv"), index=False)
    venv.close()
    ecrire_progression(dossier, total, total, 1.0, float(np.mean(cb.succes)) if cb.succes else 0.0, 0.0, True)
    print(f"Terminé : models/ppo_zero_{nom}.zip", flush=True)
