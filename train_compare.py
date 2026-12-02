"""Entraîne un agent PPO avec la récompense initiale (A) ou finale (B). Usage : python train_compare.py A|B [pas]"""
import sys, json, random, warnings
import numpy as np, torch, pandas as pd
warnings.filterwarnings("ignore")
from env.parking_env import ContinuousParkingEnv
from agent.deep_rl_agent import DeepParkingAgent

RECOMPENSES = {
    # A : récompense de départ du projet (marche arrière pénalisée, pas de marge, collisions toutes à -100)
    "A": dict(penalty_reverse=-0.25, penalty_safety_margin=0.0,
              collision_multipliers={"forward": 1.0, "turn": 1.0, "reverse": 1.0},
              penalty_steer_change=-0.10, penalty_speed_near=0.0),
    # B : récompense finale (marche arrière libre, marge de sécurité, multiplicateurs STATS19)
    "B": dict(penalty_steer_change=-0.10, penalty_speed_near=0.0, penalty_safety_margin=-0.5),   # sans les réglages Dragon Lake (notebook 03)
}

def entrainer(nom, pas=400_000, seed=0):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.set_num_threads(1)
    env = ContinuousParkingEnv(**RECOMPENSES[nom]); env.reset(seed=seed)
    agent = DeepParkingAgent(env); agent.model.verbose = 0; agent.model.set_random_seed(seed)
    hist = agent.train(pas)
    agent.save(f"models/ppo_recompense_{nom}.zip")
    pd.DataFrame({"recompense": hist, "succes": agent.success_history}).to_csv(f"models/historique_{nom}.csv", index=False)
    return agent



def affiner(nom, pas=300_000, seed=0, depart="models/ppo_parking_default_ORIGINAL.zip", p_depart_dos=0.0, suffixe=""):
    """Repart du modèle initial de l'équipe et le réentraîne avec la récompense `nom`, en difficulté maximale."""
    from stable_baselines3 import PPO
    from agent.deep_rl_agent import _TrainingProgressCallback
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.set_num_threads(1)
    env = ContinuousParkingEnv(**RECOMPENSES[nom], p_depart_dos=p_depart_dos); env.reset(seed=seed); env.set_curriculum_progress(1.0)
    agent = DeepParkingAgent(env)
    agent.model = PPO.load(depart, env=agent.vec_env, device="cpu")
    agent.model.verbose = 0; agent.model.set_random_seed(seed)
    cb = _TrainingProgressCallback(total_timesteps=pas, raw_env=None)
    agent.model.learn(total_timesteps=pas, callback=cb, reset_num_timesteps=True)
    agent.save(f"models/ppo_affine_{nom}{suffixe}.zip")
    pd.DataFrame({"recompense": cb.episode_rewards, "succes": cb.episode_successes}).to_csv(
        f"models/historique_affine_{nom}{suffixe}.csv", index=False)


if __name__ == "__main__":
    # python train_compare.py scratch|affine A|B [pas]
    mode, nom = sys.argv[1], sys.argv[2]
    pas = int(sys.argv[3]) if len(sys.argv) > 3 else (400_000 if mode == "scratch" else 300_000)
    if mode == "scratch":
        entrainer(nom, pas)
    elif mode == "affine":
        affiner(nom, pas)
    else:
        # mode "dos" : on repart de l'agent affiné et on ajoute 30 % de départs dos à la place
        affiner(nom, pas, depart=f"models/ppo_affine_{nom}.zip", p_depart_dos=0.3, suffixe="_dos")
    print("fini", mode, nom)
