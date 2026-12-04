"""
bob_experiments/shared_env.py
Wrapper léger autour de ContinuousParkingEnv pour les algorithmes tabulaires
(Q-learning, SARSA) qui nécessitent un espace d'état discret.

Stratégie de discrétisation :
- Position (dx, dy) vers la cible → 7×7 = 49 bins
- Orientation relative → 7 bins
- Vitesse → 3 bins (arrière, arrêt, avant)
=> espace d'état : 49 × 7 × 3 = 1029 états discrets

Espace d'action discret : 9 actions combinant 3 vitesses × 3 braquages.
"""
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import gymnasium as gym
from env.parking_env import ContinuousParkingEnv
import config

# --- Discrétisation de l'espace d'état ---
N_POS   = 7   # bins par axe (dx, dy) vers la cible
N_ANGLE = 7   # bins pour l'orientation relative
N_SPEED = 3   # bins vitesse : {arrière, arrêt, avant}

# --- Discrétisation de l'espace d'action ---
DISCRETE_ACTIONS = [
    np.array([v_a, s_a], dtype=np.float32)
    for v_a in [-1.0, 0.0, 1.0]
    for s_a in [-1.0, 0.0, 1.0]
]
N_ACTIONS = len(DISCRETE_ACTIONS)   # 9


def discretize_obs(obs: np.ndarray) -> int:
    """
    Transforme un vecteur d'observation continu (20 dims) en un entier d'état.
    On utilise uniquement les 4 dernières dimensions : dx_rel, dy_rel, angle_diff, v_norm.
    Les distances LiDAR sont ignorées pour garder l'espace tabulaire tractable.

    Retourne un entier dans [0, N_POS*N_POS*N_ANGLE*N_SPEED[.
    """
    dx   = obs[16]  # [-1, 1]
    dy   = obs[17]  # [-1, 1]
    ang  = obs[18]  # [-1, 1]
    spd  = obs[19]  # [-1, 1]

    # Découpage linéaire
    idx_dx  = int(np.clip((dx  + 1.0) / 2.0 * N_POS,   0, N_POS   - 1))
    idx_dy  = int(np.clip((dy  + 1.0) / 2.0 * N_POS,   0, N_POS   - 1))
    idx_ang = int(np.clip((ang + 1.0) / 2.0 * N_ANGLE, 0, N_ANGLE - 1))

    if spd < -0.1:
        idx_spd = 0
    elif spd > 0.1:
        idx_spd = 2
    else:
        idx_spd = 1

    return idx_dx + N_POS * (idx_dy + N_POS * (idx_ang + N_ANGLE * idx_spd))


N_STATES = N_POS * N_POS * N_ANGLE * N_SPEED  # 1029

# Dimension de l'espace d'observation (NUM_RAYS + 4)
OBS_DIM = config.NUM_RAYS + 4   # 20


def make_continuous_env(**kwargs) -> ContinuousParkingEnv:
    """Crée l'environnement continu standard."""
    return ContinuousParkingEnv(**kwargs)
